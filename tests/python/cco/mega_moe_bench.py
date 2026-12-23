# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""MegaMoE benchmark: ``MegaMoeOp`` arms, and with ``--aiter`` aiter's ``MegaMoEV2``, timed on one node (torchrun).

Arms: ``--arms "name:kw=value,...;name2:..."`` is one ``MegaMoeOp`` an arm and ``--m-max``, built with those constructor
keywords (Python literals); ``m_max=N`` builds the arm once at N, and ``sd=1`` passes ATOM's dense shared expert as the
call's ``shared_dense``. ``--aiter`` adds aiter's layer at each ``--aiter-m-max`` (it picks its kernel per call), on the
op arms' weights and row type (``--comb``); with ``--shared`` also aiter + ATOM's dense shared expert (``+sh``) and,
where aiter takes it, its own fused shared expert (``+shin``, ``forward(shared_in=)``).

``--shared``: the net's shared expert (MiniMax M3: MXFP8, or ``--shared-fmt mxfp4``; DeepSeek V4.1 Flash and V4 Pro:
their block-scaled FP8; Kimi K3: BF16 on the full hidden states, a second output). An arm with ``shared_inter=`` fuses
it; ``sd=1`` adds ATOM's dense chain through the op (a routed op adds it; a fused op runs it where its tiles do not
reproduce the dense kernels).

Timing: a CUDA graph per (arm, T) of ``--chain`` layer calls, each layer on its own weight copy (the time is the graph's
divided by the layers, so the launch skew between ranks lands on the first call only); a replay copies the next of 8
input sets in, synchronizes, flushes ``--flush-mb`` MiB with ``--flush-mb``, and times the graph. A round takes every
rank's median of ``--replays`` and keeps the slowest rank's; the arms alternate in order over ``--rounds`` and a result
is the median round (``RESULT {json}``), then a table.

``--check``: every arm at every T, eager and in a graph replayed with new inputs, and one uneven call, against the
reference of ``mega_moe_op_worker`` (MX fp8 input, activation and expert rows; BF16 rows where the call has them; the
shared expert added as the framework adds it), at this file's tolerances (big path, BF16 rows: 2 % a row and relL2
2 %; the op worker's are 3 % and 1 %); the closest reference that passes
decides (``CHECK {json}``).
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time

import torch
import torch.distributed as dist

from mega_moe_op_worker import (
    L2_TOL,
    NETS,
    ROW_TOL,
    SMALL_ROW_TOL,
    act_ref,
    check,
    fp8_blocks,
    fp8_senders,
    merge_marks,
    mx_fp4,
    mx_fp4_act,
    mx_fp8,
    op_args,
    setup,
    with_merges,
)
from mori.cco import Communicator
from mori.ops.mega_moe.tuning import MERGE_ROWS
from mori.ops.mega_moe import (
    MegaMoeOp,
    MegaMoeSharedWeights,
    preshuffle_shared_weights,
    preshuffle_weights,
)

#: input sets the timed replays rotate through
N_SETS = 8
#: the uneven call of ``--check`` (rank r: the entry r, the last rank 0)
CHECK_UNEVEN = (1, 3, 17, 64, 255, 777, 4096)


def log(*a):
    if dist.get_rank() == 0:
        print(*a, flush=True)


# --- the layer -----------------------------------------------------------------------------


class SecondOutput:
    """Kimi K3's shared expert, an output of its own on inputs of its own: ``x`` (bf16 ``[T, shared_hidden]``) and
    ``y``, the rows the last call left."""

    x = y = None

    @staticmethod
    def inputs(net, T, rank, salt, n=1):
        return [
            torch.randn(
                (T, net["shared_hidden"]), device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(15485863 * (salt + i) + rank),
            ).bfloat16()
            for i in range(n)
        ]  # fmt: skip


class Model:
    """Random MX fp4 experts (rank ``src``'s from seed ``1000 + src``) and the net's shared expert, the same on every
    rank. ``check``: every rank keeps every rank's dequantised experts, so the reference is local.
    """

    def __init__(self, net, rank, world, check=False):
        H, inter, E = net["hidden"], net["inter"], net["experts"]
        self.net, self.rank, self.world, self.epr = net, rank, world, E // world
        self.w1d, self.w2d = {}, {}
        q1, s1, q2, s2 = [], [], [], []
        for src in range(world):
            if src != rank and not check:
                continue
            g = torch.Generator(device="cuda").manual_seed(1000 + src)
            for le in range(self.epr):
                w1 = torch.randn((2 * inter, H), device="cuda", generator=g) * H**-0.25
                w2 = torch.randn((H, inter), device="cuda", generator=g) * inter**-0.25
                a1, b1, c1 = mx_fp4(w1)
                a2, b2, c2 = mx_fp4(w2)
                if src == rank:
                    q1.append(a1), s1.append(b1), q2.append(a2), s2.append(b2)
                if check:
                    e = src * self.epr + le
                    self.w1d[e], self.w2d[e] = c1.bfloat16(), c2.bfloat16()
        #: unshuffled MX fp4, aiter's construction weights
        self.raw = (torch.stack(q1), torch.stack(s1), torch.stack(q2), torch.stack(s2))
        self.packed = preshuffle_weights(
            torch.stack(q1), torch.cat(s1), torch.stack(q2), torch.cat(s2)
        )
        self.shared = self.sh_obj = self.two = self.dense = None
        self.packed_shared = None
        if net.get("shared_fmt"):
            self.packed_shared = self.packed._replace(
                shared=self._shared_weights(net, H)
            )
        torch.cuda.synchronize()

    def _shared_weights(self, net, H):
        """The shared expert in ``net["shared_fmt"]``; ``self.shared`` holds what its reference needs."""
        fmt, si = net["shared_fmt"], net["shared_inter"]
        g = torch.Generator(device="cuda").manual_seed(77)
        if fmt in ("v41", "pro"):
            # the weights of aiter's shared expert arms, also the op's and ATOM's dense chain's
            import mega_moe_aiter_arm as aiter_arm

            cls = aiter_arm.ProShared if fmt == "pro" else aiter_arm.SharedIn
            self.sh_obj = cls(
                torch.device("cuda", torch.cuda.current_device()),
                H,
                si,
                net["swiglu_limit"],
            )
            blk = 128 if fmt == "pro" else 32
            (r1, rs1), (r2, rs2) = self.sh_obj.raw

            def deq(w, sc):
                e = (
                    (sc.view(torch.uint8).float() - 127.0)
                    .repeat_interleave(blk, 0)
                    .repeat_interleave(blk, 1)
                )
                return w.float() * torch.exp2(e)

            self.shared = dict(fmt=fmt, d1=deq(r1, rs1), d2=deq(r2, rs2), group=blk)
            return MegaMoeSharedWeights.from_preshuffled(*self.sh_obj.sets[0])
        if fmt == "bf16":
            # Kimi K3: a second output
            sh = net["shared_hidden"]
            r1 = (
                torch.randn((2 * si, sh), device="cuda", generator=g) * 0.024
            ).bfloat16()
            r2 = (torch.randn((sh, si), device="cuda", generator=g) * 0.024).bfloat16()
            self.shared, self.two = dict(fmt=fmt, d1=r1, d2=r2), SecondOutput()
            return preshuffle_shared_weights(r1, None, r2, None)
        if fmt == "mxfp4":
            # MiniMax M3's MXFP4 checkpoint: a power of two in 2^-6 .. 2^6 per 32-group (sums whose K order rounds
            # differently)
            def wide(n, k):
                e = torch.randint(
                    -6, 7, (n, k // 32), device="cuda", generator=g
                ).float()
                w = torch.randn((n, k), device="cuda", generator=g) * k**-0.5 / 8
                return w * torch.exp2(e).repeat_interleave(32, 1)

            quant = mx_fp4
            w1, w2 = wide(2 * si, H), wide(H, si)
        else:
            quant = lambda w: fp8_blocks(w, 1)  # noqa: E731
            w1 = torch.randn((2 * si, H), device="cuda", generator=g) * H**-0.25
            w2 = torch.randn((H, si), device="cuda", generator=g) * si**-0.25
        (a1, b1, c1), (a2, b2, c2) = quant(w1), quant(w2)
        self.shared = dict(fmt=fmt, ws=(a1, b1, a2, b2), d1=c1, d2=c2)
        return preshuffle_shared_weights(a1, b1, a2, b2)

    def shared_ref(self, x):
        """The dense shared expert's bf16 rows (fp32): the format's x quant, GEMM1 -> bf16, the activation -> bf16,
        its quant, GEMM2 -> bf16."""
        sh, net = self.shared, self.net
        si = net["shared_inter"]
        if sh["fmt"] == "bf16":
            out = []
            for part in x.split(512):
                h = (part.float() @ sh["d1"].float().T).bfloat16().float()
                a = act_ref(h[:, :si], h[:, si:], net).bfloat16().float()
                out.append((a @ sh["d2"].float().T).bfloat16().float())
            return torch.cat(out) if out else torch.zeros_like(x).float()
        if sh["fmt"] == "mxfp4":
            quant = mx_fp4_act
        else:
            quant = lambda t: mx_fp8(t, sh.get("group", 32))  # noqa: E731
        h = (quant(x.float()) @ sh["d1"].T).bfloat16().float()
        a = act_ref(h[:, :si], h[:, si:], net).bfloat16().float()
        return (quant(a) @ sh["d2"].T).bfloat16().float()

    def reference(self, x, ids, wts, fp8_from=None, most=0):
        """This rank's output for its (x, ids, wts) (fp32), by the expert rows' rounding: ``fp8y`` MX fp8 (the big
        path's FP8 rows), ``y32`` none, ``bf16y`` BF16; with ``fp8_from`` ({rank: its bf16_head_tokens}) also
        ``mixy``, a small-path call's own mix (those ranks' rows to tokens from the head on in MX fp8). ``most`` (the
        rows a merged FP8 row takes at most): also ``moves``, what each rank's merges change of fp8y.
        """
        inter, T = self.net["inter"], x.shape[0]
        out = torch.zeros((T, self.net["hidden"]), device="cuda")
        refs = dict(fp8y=out, y32=torch.zeros_like(out), bf16y=torch.zeros_like(out))
        if fp8_from:
            refs["mixy"] = torch.zeros_like(out)
        if T == 0:
            return refs
        if most:
            alone, above = merge_marks(ids, self.epr, self.rank)
            joins = ~alone & (above <= most)
            total = torch.zeros((self.world, *out.shape), device="cuda")
            each = torch.zeros_like(total)
        xq = mx_fp8(x.float())
        for e in torch.unique(ids[ids >= 0]).tolist():
            t, k = (ids == e).nonzero(as_tuple=True)
            h = xq[t] @ self.w1d[e].float().T
            a = mx_fp8(act_ref(h[:, :inter], h[:, inter:], self.net))
            y = (a @ self.w2d[e].float().T) * wts[t, k, None]
            if most:
                j, d = joins[t, k], e // self.epr
                total[d].index_add_(0, t[j], y[j].bfloat16().float())
                each[d].index_add_(0, t[j], mx_fp8(y[j]))
            refs["fp8y"].index_add_(0, t, mx_fp8(y))
            refs["y32"].index_add_(0, t, y)
            refs["bf16y"].index_add_(0, t, y.bfloat16().float())
            if fp8_from:
                head, ym = fp8_from.get(e // self.epr), y.bfloat16().float()
                if head is not None:
                    ym = torch.where((t >= head)[:, None], mx_fp8(y), ym)
                refs["mixy"].index_add_(0, t, ym)
        if most:
            # a token with one row of a rank has nothing to merge there
            d = torch.arange(self.world, device="cuda")[:, None, None]
            n = (joins & (ids // self.epr == d)).sum(-1, keepdim=True)
            refs["moves"] = torch.where(n > 1, mx_fp8(total) - each, 0.0)
        return refs


def make_inputs(net, T, routing, rank, salt, n=1):
    """``n`` input sets (x bf16, topk_weights fp32, topk_ids int32) of ``T`` tokens for this rank. ``uniform``: topk
    distinct experts per token; ``zipf``: zipf(1.0) over the experts, the hot order a permutation shared by the ranks
    and different per set; ``hot``: every route on rank 0's experts."""
    H, E, K = net["hidden"], net["experts"], net["topk"]
    sets = []
    for i in range(n):
        g = torch.Generator(device="cuda").manual_seed(7919 * (salt + i) + rank)
        x = torch.randn((T, H), device="cuda", generator=g)
        if net.get("x_exp"):
            # a power of two per 1x32 group (f32 sums whose K order rounds differently)
            lo, hi = net["x_exp"]
            e = torch.randint(lo, hi + 1, (T, H // 32), device="cuda", generator=g)
            x = x * torch.exp2(e.float()).repeat_interleave(32, 1)
        x = x.to(torch.bfloat16)
        if routing == "zipf":
            gs = torch.Generator().manual_seed(104729 * (salt + i) + 17)
            perm = torch.randperm(E, generator=gs).cuda()
            p = 1.0 / torch.arange(1, E + 1, device="cuda", dtype=torch.float32)
            probs = torch.empty(E, device="cuda").scatter_(0, perm, p)
            ids = (
                torch.multinomial(probs.expand(T, E), K, replacement=False, generator=g)
                if T
                else torch.zeros((0, K), dtype=torch.long, device="cuda")
            )
        else:
            # stable: topk's order on ties is not deterministic
            n_e = E // dist.get_world_size() if routing == "hot" else E
            ids = torch.rand((T, n_e), device="cuda", generator=g).argsort(
                dim=-1, descending=True, stable=True
            )
            ids = ids[:, :K]
        w = torch.randn((T, K), device="cuda", generator=g).softmax(-1)
        sets.append((x.contiguous(), w.contiguous(), ids.to(torch.int32).contiguous()))
    return sets


# --- checks ------------------------------------------------------------------------------


def small_fp8_ranks(arm, mt, ids, tokens):
    """:func:`fp8_senders` of an arm's call, None off the small path. Collective."""
    if arm.op is None or not arm.small(mt):
        return None
    ts = [None] * dist.get_world_size()
    dist.all_gather_object(ts, int(tokens))
    cnt = torch.bincount(ids[ids >= 0].long().flatten(), minlength=arm.op.experts).cpu()
    dist.all_reduce(cnt)
    return fp8_senders(arm.op, cnt, ts)


def check_refs(arm, fp8_ranks):
    """{reference: per-row tolerance} of an arm's call. aiter: the closest of FP8, f32 and BF16 rows. The op's small
    path: BF16 rows, and the call's own mix where a rank sends FP8 rows; its big path: its ``comb_rows``.
    """
    if arm.op is None:
        return {"fp8y": ROW_TOL, "y32": ROW_TOL, "bf16y": SMALL_ROW_TOL}
    if fp8_ranks is not None:
        return {
            "bf16y": SMALL_ROW_TOL,
            **({"mixy": SMALL_ROW_TOL} if fp8_ranks else {}),
        }
    return {"bf16y": SMALL_ROW_TOL} if arm.op.comb_rows == "bf16" else {"fp8y": ROW_TOL}


def verdict(arm, model, label, T, x, ids, wts, out, mt):
    """``CHECK`` record of one call's ``out`` (collective)."""
    fp8r = small_fp8_ranks(arm, mt, ids, x.shape[0])
    op = arm.op
    merges = (
        op is not None
        and fp8r is None
        and op.comb_rows == "fp8"
        and op._choose.merges(mt)
    )
    refs = model.reference(x, ids, wts, fp8r, MERGE_ROWS if merges else 0)
    if arm.shared and x.shape[0]:
        # the framework's add: bf16(f32(bf16(routed)) + f32(shared))
        sr = model.shared_ref(x)
        refs = {
            k: v if k == "moves" else (v.bfloat16().float() + sr).bfloat16().float()
            for k, v in refs.items()
        }
    tols = check_refs(arm, fp8r)
    if "fp8y" in tols and "moves" in refs:
        refs["fp8y"] = with_merges(out, refs["fp8y"], refs["moves"])
    rs = {
        n: check(out, refs[n], t, refs["bf16y"] if n == "mixy" else None, l2=L2_TOL)
        for n, t in tols.items()
    }
    gat = [None] * dist.get_world_size()
    dist.all_gather_object(gat, [x.shape[0], rs])
    ok_names = [n for n in tols if all(v[1][n][0] for v in gat)]
    best = min(ok_names or list(tols), key=lambda n: max(v[1][n][3] for v in gat))
    rec = dict(
        arm=arm.name, check=label, T=[v[0] for v in gat] if label == "uneven" else T, ok=bool(ok_names), ref=best,
        bad_rows=sum(max(v[1][best][1], 0) for v in gat), max_row_err=max(v[1][best][2] for v in gat),
        relL2=max(v[1][best][3] for v in gat),
    )  # fmt: skip
    if fp8r:
        rec["fp8_ranks"] = sorted(fp8r)
    if arm.two:
        rec["shared"] = check_two(arm, model)
        rec["ok"] = rec["ok"] and rec["shared"]["ok"]
    return rec


def check_two(arm, model):
    """Kimi K3's shared rows of the last call against ``shared_ref`` (collective): the op's to within relL2 1e-3 (3e-3
    below 16 rows) and 4e-3 a row; aiter's dense chain, whose split-K GEMMs add BF16 partial sums in any order, 1e-2
    and 2e-2."""
    own = arm.op is not None and arm.op.shared_hidden
    two = arm.two
    lim = (1e-3 if two.x.shape[0] >= 16 else 3e-3) if own else 1e-2
    ok, bad, row, rel, _ = check(
        two.y, model.shared_ref(two.x), 4e-3 if own else 2e-2, l2=lim
    )
    gat = [None] * dist.get_world_size()
    dist.all_gather_object(gat, (ok, bad, row, rel))
    return dict(ok=all(v[0] for v in gat), bad_rows=sum(max(v[1], 0) for v in gat),
                max_row_err=max(v[2] for v in gat), relL2=max(v[3] for v in gat))  # fmt: skip


# --- arms --------------------------------------------------------------------------------


class Arm:
    """``fn(x, w, ids, mt, layer)``: one layer call (``mt``: the ``max_tokens`` hint or None; ``layer``: the chain
    position). ``op``: the arm's ``MegaMoeOp`` (None: aiter). ``shared``: the output holds the shared expert; ``two``:
    Kimi K3's shared rows (a second output); ``prep``: untimed per-replay input prep (the DeepSeek V4.1 Flash dense
    chain's x pair)."""

    def __init__(self, name, fn, m_max, op=None, shared=False):
        self.name, self.fn, self.m_max, self.op, self.shared = (
            name,
            fn,
            m_max,
            op,
            shared,
        )
        self.two = self.prep = None
        self.check = True

    def small(self, mt):
        """Whether its op's call takes the small path at the EP-wide hint ``mt``."""
        top = self.op._small_top
        return top > 0 and (self.op.m_max if mt is None else mt) <= top


def parse_arms(spec):
    """``name:k=v,...;...`` -> [(name, {k: literal})]."""
    arms = []
    for part in (p for p in spec.split(";") if p.strip()):
        name, _, rest = part.partition(":")
        kw = {}
        for item in (i.strip() for i in rest.split(",") if i.strip()):
            k, _, v = item.partition("=")
            try:
                kw[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                kw[k] = v
        arms.append((name.strip(), kw))
    return arms


def clone_weights(w):
    """A device copy of a weights NamedTuple."""
    return type(w)(
        *(
            (
                clone_weights(t)
                if isinstance(t, tuple)
                else t.clone() if torch.is_tensor(t) else t
            )
            for t in w
        )
    )


def dense_chain(model, copies):
    """ATOM's dense shared expert ``z(x, layer)``, bf16 ``[T, hidden]``, on the shared weights' copy ``layer %
    copies`` (made once a model). DeepSeek V4.1 Flash takes x's pair from ``model.sh_obj.prep``.
    """
    import mega_moe_atom_ref as atom

    if model.dense is not None:
        return model.dense
    sh = model.shared
    if sh["fmt"] in ("v41", "pro"):
        obj, pro = model.sh_obj, sh["fmt"] == "pro"

        def z(x, layer):
            obj.select_layer(layer)
            return obj(x) if pro else obj(x, pre=True, act="fused").dense()

    else:
        if sh["fmt"] == "mxfp4":
            w, fn = atom.atom_fp4_weights(*sh["ws"]), atom.shared_expert_fp4
        else:
            from aiter.ops.shuffle import shuffle_weight

            q1, s1, q2, s2 = sh["ws"]
            w, fn = (
                shuffle_weight(q1, (16, 16)),
                s1,
                shuffle_weight(q2, (16, 16)),
                s2,
            ), atom.shared_expert
        sets = [w] + [tuple(t.clone() for t in w) for _ in range(copies - 1)]

        def z(x, layer):
            return fn(x, *sets[layer % copies])

    model.dense = z
    return z


def with_k3_dense(model, inner, wsets):
    """``inner`` (a routed call), then Kimi K3's dense shared expert (ATOM's BF16 chain) on the layer's weights into
    the second output."""
    import mega_moe_atom_ref as atom

    b, lb = model.net["situ_betas"]

    def fn(x, w, i, mt=None, layer=0):
        y = inner(x, w, i, mt, layer)
        sw = wsets[layer % len(wsets)].shared
        model.two.y = model.two.x
        if x.shape[0]:
            model.two.y = atom.shared_expert_bf16(
                model.two.x, sw.w1, sw.w2, beta=b, linear_beta=lb
            )
        return y

    return fn


def with_dense(inner, z, first):
    """``inner`` (a routed call) + ``z(x, layer)``, one BF16 rounding of the f32 sum (the framework's add); ``first``:
    the shared expert runs before the routed call (ATOM's order on DeepSeek V4)."""

    def fn(x, w, i, mt=None, layer=0):
        if x.shape[0] == 0:
            return inner(x, w, i, mt, layer)
        s = z(x, layer) if first else None
        y = inner(x, w, i, mt, layer)
        return torch.add(y, z(x, layer) if s is None else s)

    return fn


def op_fn(op, hint, wsets, shared_dense=None, two=None):
    """An op arm's call: ``max_tokens=`` with ``hint``, layer l's ``wsets[l % len]`` as ``expert_weights=``,
    ``shared_dense(x, layer)`` as ``shared_dense``; ``two``: the op's second output, from ``two.x`` into ``two.y``.
    """

    def f(x, w, i, mt=None, layer=0):
        kw = dict(expert_weights=wsets[layer % len(wsets)])
        if hint and mt is not None:
            kw["max_tokens"] = mt
        if shared_dense is not None:
            kw["shared_dense"] = lambda xx: shared_dense(xx, layer)
        if two is None:
            return op(x, w, i, **kw)
        y, two.y = op(x, w, i, shared_x=two.x, **kw)
        return y

    return f


def aiter_fn(layer_fn, copies):
    """An aiter arm's call on layer l's weight copy (bound before the call, as ATOM binds a layer's)."""

    def f(x, w, i, mt=None, layer=0):
        layer_fn.moe.bind_weights(*copies[layer % len(copies)])
        if hasattr(layer_fn, "select_layer"):
            layer_fn.select_layer(layer)
        return layer_fn(x, w, i)

    return f


# --- main --------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--net", choices=sorted(NETS), default="m3")
    p.add_argument(
        "--m-max",
        default="256",
        help="the op arms' m_max, comma separated (an instance each)",
    )
    p.add_argument("--tokens", default="1,2,4,8,16,32,64,128,256")
    p.add_argument(
        "--uneven",
        default="",
        help="';'-separated per-rank token counts (one a rank), timed after --tokens",
    )
    p.add_argument("--routing", choices=("uniform", "zipf", "hot"), default="uniform")
    p.add_argument("--arms", default="op:")
    p.add_argument(
        "--comb",
        choices=("bf16", "fp8"),
        default="bf16",
        help="the rows the experts return, both sides",
    )
    p.add_argument(
        "--hint",
        action="store_true",
        help="pass max_tokens = the largest T over the ranks",
    )
    p.add_argument(
        "--chain",
        type=int,
        default=1,
        help="layer calls a graph, each layer on its own weights",
    )
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--replays", type=int, default=30)
    p.add_argument(
        "--warmup", type=int, default=5, help="untimed replays an arm before the rounds"
    )
    p.add_argument(
        "--flush-mb",
        type=int,
        default=0,
        help="MiB written before every timed replay (cold weights)",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="check every arm against the reference; --rounds 0: only",
    )
    p.add_argument(
        "--aiter",
        action="store_true",
        help="add aiter's MegaMoEV2 (aiter 408a2ebfd1 or later)",
    )
    p.add_argument(
        "--aiter-m-max",
        default="",
        help="aiter's instances, comma separated (default: --m-max)",
    )
    p.add_argument(
        "--aiter-first",
        action="store_true",
        help="build and time aiter's arms before the op arms",
    )
    p.add_argument(
        "--shared",
        action="store_true",
        help="the net's shared expert (see the description)",
    )
    p.add_argument(
        "--shared-fmt",
        choices=("mxfp4",),
        help="MiniMax M3's MXFP4 checkpoint instead of MXFP8",
    )
    args = p.parse_args()

    rank, world, uid = setup()

    net = dict(NETS[args.net])
    if args.shared:
        fmt = dict(flash="v41", v4_pro="pro", k3="bf16").get(
            args.net, args.shared_fmt or "1x32"
        )
        net["shared_fmt"] = fmt
    m_maxes = [int(v) for v in args.m_max.split(",")]
    a_maxes = [int(v) for v in (args.aiter_m_max or args.m_max).split(",")]
    tokens = [int(v) for v in args.tokens.split(",")]
    spec = parse_arms(args.arms)
    log(f"BENCH {json.dumps(vars(args))} net={json.dumps(net)}")

    base = dict(op_args(net), comb_rows=args.comb)
    sizes = [
        (dict(base, **{k: v for k, v in kw.items() if k != "sd"}), kw.get("m_max", mm))
        for mm in m_maxes for _, kw in spec if "m_max" not in kw or mm == m_maxes[0]
    ]  # fmt: skip
    win = ("inter", "small", "comb_rows", "send_slack")
    vmm = sum(
        MegaMoeOp.vmm_bytes_for(world, experts=net["experts"], topk=net["topk"], hidden=net["hidden"], m_max=mm,
                                **{k: v for k, v in kw.items() if k in win})
        for kw, mm in sizes
    ) + (256 << 20) * len(sizes) + (512 << 20)  # fmt: skip
    t0 = time.time()
    model = Model(net, rank, world, check=args.check)
    log(f"model built in {time.time() - t0:.1f}s; per_rank_vmm={vmm >> 20} MiB")
    copies = max(1, args.chain)
    if model.sh_obj is not None:
        s0 = model.sh_obj.sets[0]
        model.sh_obj.sets = [s0] + [
            tuple(t.clone() for t in s0) for _ in range(copies - 1)
        ]
    wcopies = {}

    def layer_weights(w):
        """The chain's copies of ``w`` (copy 0 is ``w``), one set a base shared by the arms."""
        if id(w) not in wcopies:
            wcopies[id(w)] = [w] + [clone_weights(w) for _ in range(copies - 1)]
        return wcopies[id(w)]

    arms, results, checks = [], [], []
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:

        def build_ops():
            for mi, mm in enumerate(m_maxes):
                for name, kw in spec:
                    kw = dict(kw)
                    sd = bool(kw.pop("sd", 0))
                    own = "m_max" in kw  # the arm's own m_max: built once, at it
                    if own and mi:
                        continue
                    m_max = kw.pop("m_max", mm)
                    fused = bool(kw.get("shared_inter"))
                    if (fused or sd) and not args.shared:
                        raise SystemExit(
                            f"arm {name}: shared_inter= and sd=1 need --shared"
                        )
                    w = model.packed_shared if fused else model.packed
                    op = MegaMoeOp(
                        comm, m_max=m_max, expert_weights=w, **{**base, **kw}
                    )
                    wsets = layer_weights(w)
                    two = model.two if fused and model.two is not None else None
                    z = dense_chain(model, copies) if sd and model.two is None else None
                    fn = op_fn(op, args.hint, wsets, z, two)
                    if sd and model.two is not None:
                        fn = with_k3_dense(
                            model, fn, layer_weights(model.packed_shared)
                        )
                        two = model.two
                    tag = f"{name}@{mm}" if len(m_maxes) > 1 and not own else name
                    arm = Arm(
                        tag, fn, m_max, op, shared=(fused or sd) and model.two is None
                    )
                    arm.two = two
                    if z is not None and net.get("shared_fmt") == "v41":
                        arm.prep = model.sh_obj.prep
                    arms.append(arm)

        def build_aiter():
            import mega_moe_aiter_arm as aiter_arm

            for mm in a_maxes:
                t0 = time.time()
                f = aiter_arm.make_aiter_layer(
                    rank=rank, world=world, net=net, m_max=mm, weights=model.raw, combine_wire=args.comb,
                    device=torch.device("cuda", torch.cuda.current_device()),
                )  # fmt: skip
                # the op arms' weight copies, as aiter's construction tensors (the same bytes)
                cons = tuple(f.moe._construction_weights)
                cw = [
                    tuple(t.view(torch.uint8).view(b.shape) for t, b in zip((w.w1, w.w1_scale, w.w2, w.w2_scale), cons))
                    for w in layer_weights(model.packed)
                ]  # fmt: skip
                if not all(
                    torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    for a, b in zip(cw[0], cons)
                ):
                    raise RuntimeError("aiter's weights differ from the op's")
                tag = f"@{mm}" if len(a_maxes) > 1 else ""
                arms.append(Arm(f"aiter{tag}", aiter_fn(f, cw), mm))
                if args.shared:
                    fa = arms[-1].fn
                    if model.two is not None:
                        fd = with_k3_dense(
                            model, fa, layer_weights(model.packed_shared)
                        )
                    else:
                        fd = with_dense(
                            fa,
                            dense_chain(model, copies),
                            net["shared_fmt"] in ("v41", "pro"),
                        )
                    arms.append(Arm(f"aiter+sh{tag}", fd, mm, shared=model.two is None))
                    arms[-1].two = model.two
                    if net["shared_fmt"] == "v41":
                        arms[-1].prep = model.sh_obj.prep
                    if net["shared_fmt"] in ("1x32", "v41", "pro"):
                        # forward(shared_in=): checks itself against aiter + the dense run bit for bit
                        fs = aiter_arm.shared_layer(
                            f, rank, copies, shared=model.sh_obj
                        )
                        arms.append(Arm(f"aiter+shin{tag}", aiter_fn(fs, cw), mm))
                        arms[-1].check = False
                log(f"built aiter@{mm} in {time.time() - t0:.1f}s")

        for build in (
            (build_aiter, build_ops) if args.aiter_first else (build_ops, build_aiter)
        ):
            if build is build_ops or args.aiter:
                build()
        log(f"ARMS {[a.name for a in arms]}")
        torch.cuda.synchronize()
        dist.barrier()
        if args.check:
            run_checks(args, net, model, arms, tokens, checks)
        if args.rounds > 0:
            run_timing(args, net, model, arms, tokens, copies, results, checks)
        torch.cuda.synchronize()
        dist.barrier()
        for arm in arms:
            if arm.op is not None:
                arm.op.close()
        comm.barrier()
    report(args, results, checks)
    dist.barrier()
    # a failed check fails the run (the checks are collective: every rank has the same verdicts)
    return int(any(not c["ok"] for c in checks))


def run_checks(args, net, model, arms, tokens, checks):
    rank, world = dist.get_rank(), dist.get_world_size()

    def one(arm, label, T, salt, graph=False, mt=None):
        ((x, w, ids),) = make_inputs(net, T, args.routing, rank, salt)
        mt = mt if args.hint else None
        if arm.two:
            (arm.two.x,) = arm.two.inputs(net, T, rank, salt)
        if graph and T:
            # captured after an eager call, replayed with the next inputs
            sx, sw, sids = x.clone(), w.clone(), ids.clone()
            arm.fn(sx, sw, sids, mt)
            torch.cuda.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y = arm.fn(sx, sw, sids, mt)
            ((x, w, ids),) = make_inputs(net, T, args.routing, rank, salt + 1)
            sx.copy_(x), sw.copy_(w), sids.copy_(ids)
            if arm.two:
                arm.two.x.copy_(arm.two.inputs(net, T, rank, salt + 1)[0])
                arm.two.y.fill_(float("nan"))
            if arm.prep is not None:
                arm.prep(sx)
            y.fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            out = y.clone()
            del g
        else:
            out = arm.fn(x, w, ids, mt).clone()
        torch.cuda.synchronize()
        rec = verdict(arm, model, label, T, x, ids, w, out, mt)
        checks.append(rec)
        log("CHECK " + json.dumps(rec))

    for arm in (a for a in arms if a.check):
        for ti, T in enumerate(t for t in tokens if t <= arm.m_max):
            one(arm, "eager", T, 1000 + 10 * ti, mt=T)
            one(arm, "graph", T, 5000 + 10 * ti, graph=True, mt=T)
        uts = [
            0 if r == world - 1 else min(arm.m_max, CHECK_UNEVEN[r % len(CHECK_UNEVEN)])
            for r in range(world)
        ]
        one(arm, "uneven", uts[rank], 9000, mt=max(uts))
    torch.cuda.synchronize()
    dist.barrier()


def run_timing(args, net, model, arms, tokens, copies, results, checks):
    rank, world = dist.get_rank(), dist.get_world_size()
    cases = [(T, [T] * world) for T in tokens]
    cases += [
        ("u" + "/".join(u.split(",")), [int(v) for v in u.split(",")])
        for u in args.uneven.split(";")
        if u
    ]
    flush = (
        torch.empty(args.flush_mb << 20, dtype=torch.uint8, device="cuda")
        if args.flush_mb
        else None
    )
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    for ci, (T, ts) in enumerate(cases):
        assert len(ts) == world, f"{T}: one token count a rank"
        live = [a for a in arms if max(ts) <= a.m_max]
        sets = make_inputs(
            net, ts[rank], args.routing, rank, salt=20000 + 100 * ci, n=N_SETS
        )
        sx, sw, sids = (t.clone() for t in sets[0])
        sets2 = None
        if model.two is not None:
            sets2 = model.two.inputs(net, ts[rank], rank, 20000 + 100 * ci, N_SETS)
            model.two.x = sets2[0].clone()
        mt = max(ts) if args.hint else None
        graphs = {}
        for arm in live:
            if arm.prep is not None:
                arm.prep(sx)
            # each layer once eagerly before the capture; the last one's output is the chain's check
            for layer in range(copies):
                y_ref = arm.fn(sx, sw, sids, mt, layer).clone()
            z_ref = arm.two.y.clone() if arm.two else None
            torch.cuda.synchronize()
            dist.barrier()
            g = graphs[arm.name] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for layer in range(copies):
                    y = arm.fn(sx, sw, sids, mt, layer)
            if copies > 1:
                torch.cuda.synchronize()
                dist.barrier()
                g.replay()
                torch.cuda.synchronize()
                same = torch.equal(y, y_ref)
                if arm.two:
                    own = arm.op is not None and arm.op.shared_hidden
                    zy = arm.two.y.float()
                    same &= torch.equal(arm.two.y, z_ref) if own or not zy.numel() else bool(
                        (zy - z_ref.float()).norm() <= 1e-2 * z_ref.float().norm()
                    )  # fmt: skip
                gat = [None] * world
                dist.all_gather_object(gat, bool(same))
                rec = dict(arm=arm.name, check=f"chain{copies}", T=T, ok=all(gat))
                checks.append(rec)
                log("CHECK " + json.dumps(rec))
            torch.cuda.synchronize()
            dist.barrier()

        def replay(arm, n):
            out = []
            for k in range(n):
                s = sets[k % N_SETS]
                sx.copy_(s[0]), sw.copy_(s[1]), sids.copy_(s[2])
                if sets2 is not None:
                    model.two.x.copy_(sets2[k % N_SETS])
                if arm.prep is not None:
                    arm.prep(sx)
                if flush is not None:
                    flush.fill_(k & 255)
                torch.cuda.synchronize()
                dist.barrier()
                ev0.record()
                graphs[arm.name].replay()
                ev1.record()
                torch.cuda.synchronize()
                out.append(ev0.elapsed_time(ev1) * 1000.0 / copies)
            return out

        for arm in live:
            replay(arm, args.warmup)
        rounds = {a.name: [] for a in live}
        for ri in range(args.rounds):
            meds = {}
            for arm in live[::-1] if ri % 2 else live:
                ts_ = sorted(replay(arm, args.replays))
                meds[arm.name] = ts_[len(ts_) // 2]
            gat = [None] * world
            dist.all_gather_object(gat, meds)
            for a in live:
                rounds[a.name].append(max(m[a.name] for m in gat))
        for a in live:
            rs = sorted(rounds[a.name])
            rec = dict(
                what=a.name, net=args.net, T=T, m_max=a.m_max, routing=args.routing,
                path=("small" if a.small(mt) else "big") if a.op is not None else "aiter",
                med_us=round(rs[len(rs) // 2], 1), min_us=round(rs[0], 1), max_us=round(rs[-1], 1),
                rounds=[round(v, 1) for v in rounds[a.name]], chain=copies, flush_mb=args.flush_mb,
                **({"t_ranks": ts} if isinstance(T, str) else {}),
            )  # fmt: skip
            results.append(rec)
            log("RESULT " + json.dumps(rec))
        graphs.clear()
        torch.cuda.synchronize()
        dist.barrier()


def report(args, results, checks):
    if dist.get_rank():
        return
    if results:
        names = list(dict.fromkeys(r["what"] for r in results))
        print(f"\nTABLE net={args.net} routing={args.routing} flush_mb={args.flush_mb} "
              f"(us a layer, {args.chain} a graph: median round [min-max], x the first arm's time)")  # fmt: skip
        print(f"{'T':>12} " + " ".join(f"{n:>24}" for n in names))
        for T in dict.fromkeys(r["T"] for r in results):
            row = {r["what"]: r for r in results if r["T"] == T}
            first, cells = row.get(names[0]), []
            for n in names:
                r = row.get(n)
                ratio = (
                    f" x{r['med_us'] / first['med_us']:.2f}"
                    if r and first and n != names[0]
                    else ""
                )
                cell = (
                    f"{r['med_us']:.1f} [{r['min_us']:.0f}-{r['max_us']:.0f}]{ratio}"
                    if r
                    else "-"
                )
                cells.append(f"{cell:>24}")
            print(f"{T!s:>12} " + " ".join(cells))
    if checks:
        nf = sum(not c["ok"] for c in checks)
        print(f"\nCHECKS: {len(checks)} run, {nf} FAIL" + (" <-- FAIL" if nf else ""))


if __name__ == "__main__":
    sys.exit(main())
