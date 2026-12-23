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
"""fp8 wire of the rail legs (1x32 MX fp8, E8M0 scales) and the small steps around an exchange.

One thread per 8 values; a 32-group's amax over its 4 lanes by lane shuffles; f32 math, RNE into bf16.
"""

# ruff: noqa: E741

import functools
import inspect

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import T, const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import ReductionOp

from .._vendor.small import comm_ops
from .._vendor.small.tensor_shim import (
    _run_compiled,
    buf_copy_atom,
    buf_copy_load,
    ptr_buf_tensor,
)

BLOCK = 256
UNIT = 8  # values a thread: 16 B of bf16, 8 B of fp8; a 32-group = 4 adjacent lanes
_FP8_INV_MAX_BITS = 0x3B124925  # fp32 1/448, RoundUp E8M0 (aiter's per_1x32_mx_quant)
SYS_CM = 17  # sc0 sc1: a system-coherent load


def go(launch, *args):
    """``launch(*args)`` through its compiled function: a direct call of a flyc.jit launcher traces its kernel anew."""
    kinds = getattr(launch, "kinds", None)
    if kinds is None:
        kinds = launch.kinds = [
            p.annotation for p in inspect.signature(launch.func).parameters.values()
        ]
    _run_compiled(
        launch, *(a if isinstance(a, k) else k(a) for a, k in zip(args, kinds))
    )


def _ld(buf, idx, nbytes):
    frag = fx.make_rmem_tensor(nbytes // 4, fx.Int32)
    fx.copy(buf_copy_atom(nbytes), fx.slice(buf, (idx, None)), frag)
    return frag.load()


def _st(buf, idx, value, nbytes):
    frag = fx.make_rmem_tensor(nbytes // 4, fx.Int32)
    frag.store(fx.Vector(value))
    fx.copy(buf_copy_atom(nbytes), frag, fx.slice(buf, (idx, None)))


def _landed_unit(q, s, u):
    """Unit ``u``'s two fp8 words and its group's E8M0 byte in the landed wire, read past the caches."""
    raw = buf_copy_load(
        ptr_buf_tensor(q, fx.Int32, unit_elems=2),
        u,
        fx.Int32,
        unit_elems=2,
        cache_modifier=SYS_CM,
    )
    g = u // fx.Int32(4)
    word = fx.Int32(
        buf_copy_load(
            ptr_buf_tensor(s, fx.Int32), g // fx.Int32(4), cache_modifier=SYS_CM
        )
    )
    e = (word >> ((g % fx.Int32(4)) * fx.Int32(8))) & fx.Int32(255)
    return fx.Int32(raw[0]), fx.Int32(raw[1]), e


def _unset(w0, w1, e):
    """1 while a landed unit holds the sentinel (all ones: no finite row's), else 0."""
    bad = (w0 == fx.Int32(-1)) | (w1 == fx.Int32(-1)) | (e == fx.Int32(255))
    return bad.select(fx.Int32(1), fx.Int32(0))


@flyc.jit
def _land_unit(q, s, u, late, spin):
    """_landed_unit once it landed (at most ``spin`` more reads); a late one counts at ``late``."""
    w0, w1, e = _landed_unit(q, s, u)
    go = _unset(w0, w1, e)
    if go != fx.Int32(0):
        polls = fx.Int32(0)
        while go != fx.Int32(0):
            rocdl.s_sleep(1)
            w0, w1, e = _landed_unit(q, s, u)
            polls = polls + fx.Int32(1)
            go = (polls < fx.Int32(spin)).select(_unset(w0, w1, e), fx.Int32(0))
        comm_ops.atomic_add_agent(late, fx.Int32(1))
    return w0, w1, e


@flyc.jit
def _land_word(p, u, unset, late, spin):
    """The landed 32-bit entry ``u`` of ``p`` once it is not ``unset`` (at most ``spin`` more reads)."""
    b = ptr_buf_tensor(p, fx.Int32)
    v = fx.Int32(buf_copy_load(b, u, cache_modifier=SYS_CM))
    if v == fx.Int32(unset):
        polls = fx.Int32(0)
        while (v == fx.Int32(unset)) & (polls < fx.Int32(spin)):
            rocdl.s_sleep(1)
            v = fx.Int32(buf_copy_load(b, u, cache_modifier=SYS_CM))
            polls = polls + fx.Int32(1)
        comm_ops.atomic_add_agent(late, fx.Int32(1))
    return v


def _deq_unit(w0, w1, e, o, u):
    """Unit ``u`` (8 fp8 values, their group's E8M0 ``e``) -> bf16 ``o``."""
    v2 = T.vec(2, T.f32)
    scale = (e << fx.Int32(23)).bitcast(fx.Float32)
    vals = []
    for w in (w0, w1):
        lo = cvt_pk_f32_fp8(res=v2, src=w, word_sel=False)
        hi = cvt_pk_f32_fp8(res=v2, src=w, word_sel=True)
        v4 = lo.shuffle(hi, [0, 1, 2, 3])
        vals += [fx.Float32(v4[i]) * scale for i in range_constexpr(4)]
    out = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
    _st(ptr_buf_tensor(o, fx.Int32, unit_elems=4), u, out, 16)


def _add_bf_unit(l, b, o, u):
    """Unit ``u``: bf16 ``o`` = bf16(f32(``b``) + f32(``l``)), ``l`` (landed rows) read system-coherent."""
    raw = (
        fx.Vector(
            buf_copy_load(
                ptr_buf_tensor(l, fx.Int32, unit_elems=4),
                u,
                fx.Int32,
                unit_elems=4,
                cache_modifier=SYS_CM,
            )
        )
        .bitcast(fx.BFloat16)
        .to(fx.Float32)
    )
    base = (
        fx.Vector(_ld(ptr_buf_tensor(b, fx.Int32, unit_elems=4), u, 16))
        .bitcast(fx.BFloat16)
        .to(fx.Float32)
    )
    vals = [fx.Float32(base[k]) + fx.Float32(raw[k]) for k in range_constexpr(UNIT)]
    out = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
    _st(ptr_buf_tensor(o, fx.Int32, unit_elems=4), u, out, 16)


def _quant_unit(x, q, s, u, xo, copy_x):
    """Unit ``u`` (8 bf16) -> fp8 at ``q`` and its group's E8M0 byte; a group's 4 lanes must be active."""
    raw = _ld(ptr_buf_tensor(x, fx.Int32, unit_elems=4), u, 16)
    if const_expr(copy_x):
        _st(ptr_buf_tensor(xo, fx.Int32, unit_elems=4), u, raw, 16)
    vals = fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
    amax = fx.Float32(1e-10).maximumf(fmath.absf(vals).reduce(ReductionOp.MAX))
    amax = amax.maximumf(amax.shuffle_xor(1, 64))
    amax = amax.maximumf(amax.shuffle_xor(2, 64))
    working = (amax * fx.Int32(_FP8_INV_MAX_BITS).bitcast(fx.Float32)).bitcast(fx.Int32)
    mant = working & fx.Int32(0x7FFFFF)
    bexp = (working >> fx.Int32(23)) & fx.Int32(0xFF)
    e8m0 = (mant != fx.Int32(0)).select(bexp + fx.Int32(1), bexp)
    e8m0 = (e8m0 > fx.Int32(255)).select(fx.Int32(255), e8m0)
    sb = ptr_buf_tensor(s, fx.Uint8)
    sb[u // fx.Int32(4)] = e8m0.to(fx.Uint8)  # the group's 4 lanes store the same byte
    qs = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    sc = [vals[k] * qs for k in range_constexpr(UNIT)]
    words = []
    for w in range_constexpr(2):
        p = rocdl.cvt_pk_fp8_f32(T.i32, sc[4 * w], sc[4 * w + 1], fx.Int32(0), 0)
        words.append(rocdl.cvt_pk_fp8_f32(T.i32, sc[4 * w + 2], sc[4 * w + 3], p, 1))
    _st(
        ptr_buf_tensor(q, fx.Int32, unit_elems=2),
        u,
        fx.Vector.from_elements(words, fx.Int32),
        8,
    )


def _node_id(g, lo, ne):
    """Global expert ``g`` -> its id on the node of experts [lo, lo + ne), -1 if it is not there."""
    ln = g - lo
    neg = fx.Int32(-1)
    return (ln < ne).select((ln >= fx.Int32(0)).select(ln, neg), neg)


def _grid(m, n, k=0):
    return (max(m * n // UNIT, m * k) + BLOCK - 1) // BLOCK


def _st_(stream):
    import torch

    return fx.Stream(
        stream if stream is not None else torch.cuda.current_stream().cuda_stream
    )


@functools.cache
def build_add_bf(n, land=False, shared=False):
    """``o = bf16(f32(b) + f32(l))`` over bf16 rows (``l`` landed, read system-coherent); ``land``: landing check;
    ``shared`` (with ``land``): then ``o = bf16(f32(o) + f32(s))``."""
    nu = n // UNIT
    if land:
        from . import post  # post imports this module

        SH = bool(shared)

        @flyc.kernel(
            name=f"mmi_addbf_n{n}_ls{'_sh' if SH else ''}",
            known_block_size=[BLOCK, 1, 1],
        )
        def addl(
            l: fx.Int64,
            b: fx.Int64,
            o: fx.Int64,
            m: fx.Int32,
            cnt: fx.Int64,
            s: fx.Int64,
        ):
            u = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK) + fx.Int32(fx.thread_idx.x)
            if u < m * fx.Int32(nu):
                post._addbf_span(
                    l,
                    b,
                    o,
                    u,
                    u + fx.Int32(1),
                    1,
                    fx.Int32(0),
                    None,
                    cnt,
                    s if SH else None,
                )

        @flyc.jit
        def launch_l(
            l: fx.Int64,
            b: fx.Int64,
            o: fx.Int64,
            m: fx.Int32,
            cnt: fx.Int64,
            s: fx.Int64,
            grid: fx.Int32,
            stream: fx.Stream,
        ):
            addl(l, b, o, m, cnt, s).launch(
                grid=(fx.Int64(grid), 1, 1), block=(BLOCK, 1, 1), stream=stream
            )

        return launch_l

    @flyc.kernel(name=f"mmi_addbf_n{n}", known_block_size=[BLOCK, 1, 1])
    def addk(l: fx.Int64, b: fx.Int64, o: fx.Int64, m: fx.Int32):
        u = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK) + fx.Int32(fx.thread_idx.x)
        if u < m * fx.Int32(nu):
            _add_bf_unit(l, b, o, u)

    @flyc.jit
    def launch(
        l: fx.Int64,
        b: fx.Int64,
        o: fx.Int64,
        m: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        addk(l, b, o, m).launch(
            grid=(fx.Int64(grid), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


def add_bf(landed, out, base, stream=None, land=0, shared=None):
    """``out[m, n]`` (bf16) = bf16(f32(base) + f32(landed)); ``land``: the late-unit counter's address (0: no check);
    ``shared`` bf16 rows: ``out.add_(shared)`` in the same pass (needs ``land``)."""
    m, n = out.shape
    if shared is not None and not land:
        raise ValueError("add_bf: shared rows need the landing check's kernel")
    if m and land:
        go(
            build_add_bf(n, True, shared is not None),
            landed.data_ptr(),
            base.data_ptr(),
            out.data_ptr(),
            m,
            land,
            0 if shared is None else shared.data_ptr(),
            _grid(m, n),
            _st_(stream),
        )
    elif m:
        go(
            build_add_bf(n),
            landed.data_ptr(),
            base.data_ptr(),
            out.data_ptr(),
            m,
            _grid(m, n),
            _st_(stream),
        )
    return out


@functools.cache
def build_pre(n, k, copy_x, relay=False):
    """Before an exchange: own rows' fp8 wire, ids / wts into the window, node masks (``copy_x``: bf16 rows too)."""
    nu = n // UNIT

    @flyc.kernel(
        name=f"mmi_pre8_n{n}_k{k}_c{int(copy_x)}_r{int(relay)}",
        known_block_size=[BLOCK, 1, 1],
    )
    def pre(
        x: fx.Int64,
        ids: fx.Int64,
        wts: fx.Int64,
        q: fx.Int64,
        s: fx.Int64,
        xo: fx.Int64,
        idsw: fx.Int64,
        wtsw: fx.Int64,
        idsn: fx.Int64,
        idsx: fx.Int64,
        m: fx.Int32,
        lo: fx.Int32,
        lx: fx.Int32,
        ne: fx.Int32,
    ):
        u = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK) + fx.Int32(fx.thread_idx.x)
        if u < m * fx.Int32(nu):
            _quant_unit(x, q, s, u, xo, copy_x)
        if u < m * fx.Int32(k):
            ib = ptr_buf_tensor(ids, fx.Int32)
            wb = ptr_buf_tensor(wts, fx.Int32)
            iw = ptr_buf_tensor(idsw, fx.Int32)
            ww = ptr_buf_tensor(wtsw, fx.Int32)
            inn = ptr_buf_tensor(idsn, fx.Int32)
            g = fx.Int32(ib[u])
            iw[u] = g
            ww[u] = fx.Int32(wb[u])
            inn[u] = _node_id(g, lo, ne)
            if const_expr(relay):
                ixx = ptr_buf_tensor(idsx, fx.Int32)
                ixx[u] = _node_id(g, lx, ne)

    @flyc.jit
    def launch(
        x: fx.Int64,
        ids: fx.Int64,
        wts: fx.Int64,
        q: fx.Int64,
        s: fx.Int64,
        xo: fx.Int64,
        idsw: fx.Int64,
        wtsw: fx.Int64,
        idsn: fx.Int64,
        idsx: fx.Int64,
        m: fx.Int32,
        lo: fx.Int32,
        lx: fx.Int32,
        ne: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        pre(x, ids, wts, q, s, xo, idsw, wtsw, idsn, idsx, m, lo, lx, ne).launch(
            grid=(fx.Int64(grid), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


@functools.cache
def build_mid(n, k):
    """After an exchange landed: the relayed rows' fp8 wire back to bf16, their node mask and weights. Each landed word
    is waited for (its generation word can be seen first) and is the sentinel again behind the read.
    """
    from . import post  # post imports this module

    nu, spin = n // UNIT, post.LAND_SPIN

    @flyc.kernel(name=f"mmi_mid8_ls_n{n}_k{k}", known_block_size=[BLOCK, 1, 1])
    def mid(
        q: fx.Int64,
        s: fx.Int64,
        o: fx.Int64,
        idsw: fx.Int64,
        idsn: fx.Int64,
        wtl: fx.Int64,
        wts: fx.Int64,
        late: fx.Int64,
        m: fx.Int32,
        lo: fx.Int32,
        ne: fx.Int32,
    ):
        u = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK) + fx.Int32(fx.thread_idx.x)
        if u < m * fx.Int32(nu):
            w0, w1, e = _land_unit(q, s, u, late, spin)
            _deq_unit(w0, w1, e, o, u)
        if u < m * fx.Int32(k):
            g = _land_word(idsw, u, -2, late, spin)
            ptr_buf_tensor(idsn, fx.Int32)[u] = _node_id(g, lo, ne)
            ptr_buf_tensor(wts, fx.Int32)[u] = _land_word(wtl, u, -1, late, spin)
            ptr_buf_tensor(idsw, fx.Int32)[u] = fx.Int32(-2)
            ptr_buf_tensor(wtl, fx.Int32)[u] = fx.Int32(-1)
        fx.barrier()  # a group's four lanes have read its scale
        if u < m * fx.Int32(nu):
            _st(
                ptr_buf_tensor(q, fx.Int32, unit_elems=2),
                u,
                fx.Vector.from_elements([fx.Int32(-1)] * 2, fx.Int32),
                8,
            )
            ptr_buf_tensor(s, fx.Uint8)[u // fx.Int32(4)] = fx.Int32(255).to(fx.Uint8)

    @flyc.jit
    def launch(
        q: fx.Int64,
        s: fx.Int64,
        o: fx.Int64,
        idsw: fx.Int64,
        idsn: fx.Int64,
        wtl: fx.Int64,
        wts: fx.Int64,
        late: fx.Int64,
        m: fx.Int32,
        lo: fx.Int32,
        ne: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        mid(q, s, o, idsw, idsn, wtl, wts, late, m, lo, ne).launch(
            grid=(fx.Int64(grid), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


def pre(x, ids, wts, q, s, idsw, idsn, wtsw, lo, ne, xo=None, idsx=None, lx=0):
    """Launch :func:`build_pre` on the current stream (``xo``: copy the bf16 rows; ``idsx``: the peer node's mask)."""
    m, n = x.shape
    k = ids.shape[1]
    go(
        build_pre(n, k, xo is not None, idsx is not None),
        x.data_ptr(),
        ids.data_ptr(),
        wts.data_ptr(),
        q.data_ptr(),
        s.data_ptr(),
        (xo if xo is not None else x).data_ptr(),
        idsw.data_ptr(),
        wtsw.data_ptr(),
        idsn.data_ptr(),
        (idsx if idsx is not None else idsn).data_ptr(),
        m,
        lo,
        lx,
        ne,
        _grid(m, n, k),
        _st_(None),
    )


def mid(q, s, out, idsw, idsn, lo, ne, wtl, wts, late):
    """Launch :func:`build_mid` on the current stream (``late``: the counter of late words)."""
    m, n = out.shape
    k = idsw.shape[1]
    go(
        build_mid(n, k),
        *(t.data_ptr() for t in (q, s, out, idsw, idsn, wtl, wts, late)),
        m,
        lo,
        ne,
        _grid(m, n, k),
        _st_(None),
    )
