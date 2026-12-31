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
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""OO handles + enums for the cco device API (FlyDSL).

``DevComm`` / ``Window`` / ``Gda`` are method-carrying FlyDSL structs (see
:func:`._internal.cco_struct`) — first-class DSL values that flow through scf
control flow. Build once at kernel entry and reuse::

    dc  = cco.DevComm(dev_comm)   # ccoDevComm device pointer (uint64 handle)
    win = cco.Window(win_handle)  # ccoWindow_t (uint64 handle)
    gda = dc.gda(0)
    if tid == 0:
        gda.put(1, recv, 0, send, 0, n, signal_op=cco.SignalOp.INC, coop=cco.CoopScope.THREAD)
    gda.flush(coop=cco.CoopScope.BLOCK)          # same gda, across the dynamic if

``coop`` / ``signal_op`` / ``thread_mode`` / ``team`` must be compile-time
constants (``CoopScope`` / ``SignalOp`` / ``ThreadMode`` / ``Team`` values), as is the handle's
doorbell mode (``dc.gda(ctx, doorbell=GdaDoorbell.DEFERRED)``): each method
selects a fully-specialized wrapper symbol by name, so the kernel emits one
direct call to one ``ccoGda<P, Mode>`` instantiation — no runtime dispatch.
``ThreadMode.AGGREGATE`` is only valid with ``CoopScope.THREAD`` (cco gives the
warp's lanes one reservation and one doorbell).
"""

try:
    import flydsl.expr as fx
except ImportError as e:  # optional dependency
    raise ImportError(
        "cco FlyDSL bindings require FlyDSL. Install it with: pip install flydsl"
    ) from e

from mori.cco.device.ops import (
    COOP_TAG as _COOP_TAG,
    DATA_PATH_TAG as _TC_TAG,
    SIGNAL_TAG as _SIG_TAG,
    CoopScope,
    GdaDoorbell,
    SdmaCmp,
    SignalOp,
    Team,
    ThreadMode,
    gda_doorbell_tag,
    gda_flags,
    sdma_flags,
    sdma_signals,
    wait_tag,
)

from . import _bindings as raw
from ._internal import cco_struct


def _const(value, name):
    """Require a compile-time constant (the axis selects a wrapper symbol)."""
    if not isinstance(value, int):
        raise TypeError(
            f"cco: {name} must be a compile-time constant (e.g. a CoopScope / SignalOp / "
            f"ThreadMode / GdaDoorbell value), not a runtime DSL value — got "
            f"{type(value).__name__}. "
            "The axis picks a specialized wrapper symbol at trace time."
        )
    return value


def _tc(coop, thread_mode):
    """(ThreadMode, Coop) -> data-path tag; rejects the invalid aggregate combos."""
    _const(coop, "coop")
    _const(thread_mode, "thread_mode")
    try:
        return _TC_TAG[(thread_mode, coop)]
    except KeyError:
        raise ValueError(
            "cco: ThreadMode.AGGREGATE requires coop=CoopScope.THREAD "
            "(cco coalesces the warp's lanes itself)."
        )


def _gda_flags(team, value_bytes=8):
    """GdaFlags for one op; team (and put_value's width) pick the
    instantiation, so they are constant."""
    return gda_flags(
        team=_const(team, "team"), value_bytes=_const(value_bytes, "value_bytes")
    )


def _signal_args(signal_op, signal_id, signal_val, signal_win, signal_off):
    """The signal arguments of the wrapper ``signal_op`` selects: a slot id and
    a value, or for WINDOW_ADD a window, an offset in it and a value."""
    if signal_op == SignalOp.WINDOW_ADD:
        if signal_win is None:
            raise ValueError("cco: SignalOp.WINDOW_ADD requires signal_win")
        if isinstance(signal_off, int) and signal_off % 8:
            raise ValueError(
                "cco: SignalOp.WINDOW_ADD signal_off must be 8-byte aligned"
            )
        return _win(signal_win), signal_off, signal_val
    if signal_win is not None:
        raise ValueError(
            "cco: signal_win / signal_off go with SignalOp.WINDOW_ADD only"
        )
    return signal_id, signal_val


def _flush_tag(coop):
    """flush needs >= warp; THREAD/WARP -> warp, BLOCK -> block."""
    return "block" if _const(coop, "coop") == CoopScope.BLOCK else "warp"


def _win(x):
    """Accept a Window handle or a raw uint64 handle."""
    return x.handle if hasattr(x, "handle") else x


@cco_struct
class Window:
    """Handle for a ``ccoWindow_t`` (already a device pointer).

    LSA model: get a peer's load/store-accessible VA with :meth:`lsa_ptr`, then
    operate on it directly in the kernel (buffer_load/store).
    """

    handle: fx.Int64

    def lsa_ptr(self, peer_lsa_rank, offset=0):
        """Peer's LSA-accessible VA inside this window (uint64), for direct load/store."""
        return raw.cco_lsa_ptr(self.handle, peer_lsa_rank, offset)

    # Bounded waits (C++ ccoWaitUntil) on a 4- or 8-byte word at ``addr``. Each returns the
    # last value it read; one that does not satisfy the condition means the wait gave up, and
    # the kernel must then finish without writing to a peer. ``where`` names the wait (at most
    # 8 characters), ``peer`` the rank waited for; both reach ``Communicator.fault``.

    def wait_eq_i32(self, addr, value, where, peer=-1):
        """Until the int32 equals ``value``."""
        return raw.cco_wait_i32(self.handle, addr, 0, value, wait_tag(where), peer)

    def wait_gt_i32(self, addr, value, where, peer=-1):
        """Until the int32 is above ``value``."""
        return raw.cco_wait_i32(self.handle, addr, 1, value, wait_tag(where), peer)

    def wait_eq_i64(self, addr, value, where, peer=-1):
        """Until the int64 equals ``value``."""
        return raw.cco_wait_i64(self.handle, addr, 0, value, wait_tag(where), peer)

    def wait_ge_i64(self, addr, value, where, peer=-1):
        """Until the int64 is at least ``value``."""
        return raw.cco_wait_i64(self.handle, addr, 1, value, wait_tag(where), peer)

    def tripped(self):
        """int32, 1 once a wait of this rank has given up: do not write to a peer."""
        return raw.cco_comm_tripped(self.handle)

    def skipped(self):
        """int64, bit r set: neither write to rank r nor wait for it (C++ ccoCommSkipped). All
        bits are set once a wait of this rank has given up."""
        return raw.cco_comm_skipped(self.handle)


class CachedWindow:
    """A :class:`Window` that reads its geometry once, at construction.

    Drop-in for ``Window`` at the top of a kernel::

        w = cco.CachedWindow(win)       # instead of cco.Window(win)

    and every ``w.lsa_ptr(...)`` after it becomes arithmetic instead of an
    extern call. Nothing else about the kernel changes.

    ``cco_lsa_ptr`` is ``winBase + peer*stride + offset`` and loads *both*
    fields out of the window descriptor on every call. It is opaque to FlyDSL's
    tracer, and although it is ``always_inline`` -- so LLVM does see the loads --
    a kernel that stores through addresses derived from that same base gives
    LLVM no way to prove they are not clobbered, so it reloads them.

    The two reads here go through ``cco_lsa_win_base`` / ``cco_lsa_stride``,
    which take an ``address_space(1)`` pointer so each is a single
    ``global_load``. ``cco_lsa_ptr`` casts to a *generic* pointer, and a generic
    access has to be a ``flat_load`` -- the compiler cannot rule out LDS -- so it
    counts against ``lgkmcnt`` as well as ``vmcnt``, giving any following
    ``s_waitcnt`` one more counter to wait on.

    **What it is worth depends on how often the kernel builds an address, not on
    how many call sites it has.** A/B at ``m=16384 n=7168 k=2048`` on 8x MI355X,
    max_rank_time_us, three alternating repeats::

        mode                Window                    CachedWindow
        split-lsa    1264.69 1264.23 1264.85    1250.25 1256.85 1254.53   -10.7us
        fused-sdma   1110.45 1109.77 1112.85    1110.53 1113.69 1112.61     null

    ``split-lsa`` wins 0.85%, against a Window spread of 0.6us across its three
    runs. Its ``ar_1stage``/``ar_2stage`` build nine peer addresses in *every
    block* of a short kernel, so the extern calls are a real fraction of it.
    ``fused-sdma`` gains nothing: its ``lsa_ptr`` calls are per kernel launch,
    once, against a body that runs for a millisecond -- and the same was true of
    ``kernels_sdma``, where converting all 21 sites moved nothing.

    So: count address constructions per launch, not ``grep -c lsa_ptr``.

    Measure A/B in one session if you revisit this, and pin ``--quant``. The
    benchmark defaults to ``ptpc``, which is ~3% faster than the ``blockscale``
    the model actually uses and that the headline numbers are quoted in; reading
    one against the other looks exactly like a machine that drifts overnight.

    Unlike :class:`Window` this is a plain Python object, not a ``cco_struct``,
    so it cannot cross an ``scf.if``/``scf.for`` boundary -- and neither would a
    ``cco_struct`` version, because FlyDSL captures every variable a dynamic
    ``if`` body reads as state and requires each to be a *single* MLIR value.
    ``Window`` qualifies only by having one field; a three-field struct fails the
    same check ("state variable 'w' is list, not an MLIR Value").

    Usually the way out is neither: compute the addresses *before* the branch and
    let the ``if`` capture plain ``Int64``. That works whenever the offsets do
    not depend on the branch, which in practice they rarely do.
    """

    __slots__ = ("handle", "base", "stride")

    def __init__(self, win):
        self.handle = fx.Int64(win)
        self.base = fx.Int64(raw.cco_lsa_win_base(self.handle))
        self.stride = fx.Int64(raw.cco_lsa_stride(self.handle))

    def lsa_ptr(self, peer_lsa_rank, offset=0):
        """Same contract as :meth:`Window.lsa_ptr`, with no extern call."""
        return self.base + fx.Int64(peer_lsa_rank) * self.stride + fx.Int64(offset)


@cco_struct
class Gda:
    """GDA handle bound to a ccoDevComm device pointer + context index.

    ``ctx`` is a compile-time (Constexpr) field, so the handle carries a single
    IR value (dev_comm) and flows cleanly through scf.if / scf.for.

    Each op's ``team`` keyword says how ``peer`` is numbered: ``Team.WORLD`` (a
    world rank, the default) or ``Team.GDA`` (an index in the GDA team -- the
    node index on a RAIL connection).

    ``doorbell`` (Constexpr, a :class:`GdaDoorbell`) is the handle's mode, C++'s
    ``ccoGda<P, Mode>``: ``IMMEDIATE`` posts ring for themselves; ``DEFERRED``
    put / put_value / get ring nothing and the next ring that reaches them
    releases them; ``CALLER_ORDERED`` ones also skip the ready mark and only this mode's
    flush / flush_peer / flush_async / counter release them, under the contract on
    :class:`GdaDoorbell`. A CALLER_ORDERED handle has no signal(): put with a
    ``signal_op`` instead. Handles on one context share its QPs whatever their
    mode: while CALLER_ORDERED posts are pending on a QP, only CALLER_ORDERED
    handles may post to or flush it (see :class:`GdaDoorbell`).

    Every op that posts to or flushes a QP also takes ``ctx``, the context for
    that one call, which may be a runtime ``Int32`` (e.g. to spread chunks over
    contexts). It
    defaults to the handle's own, which stays compile-time so the handle remains
    a single IR value across scf.if / scf.for.
    """

    dev_comm: fx.Int64
    ctx: fx.Constexpr
    doorbell: fx.Constexpr

    def _ctx(self, ctx):
        return self.ctx if ctx is None else ctx

    def _db(self, *, flush=False):
        """Symbol suffix of the handle's doorbell mode."""
        return gda_doorbell_tag(self.doorbell, flush=flush)

    # ── data path ──
    def put(
        self,
        peer,
        dst_win,
        dst_off,
        src_win,
        src_off,
        nbytes,
        *,
        signal_op=SignalOp.NONE,
        signal_id=0,
        signal_val=0,
        signal_win=None,
        signal_off=0,
        coop=CoopScope.THREAD,
        thread_mode=ThreadMode.INDEPENDENT,
        team=Team.WORLD,
        ctx=None,
    ):
        sig = _SIG_TAG[_const(signal_op, "signal_op")]
        sym = raw.PUT[f"{_tc(coop, thread_mode)}__{sig}{self._db()}"]
        sym(
            self.dev_comm,
            self._ctx(ctx),
            peer,
            _win(dst_win),
            dst_off,
            _win(src_win),
            src_off,
            nbytes,
            *_signal_args(signal_op, signal_id, signal_val, signal_win, signal_off),
            _gda_flags(team),
        )

    def put_value(
        self,
        peer,
        dst_win,
        dst_off,
        value,
        *,
        value_bytes=8,
        signal_op=SignalOp.NONE,
        signal_id=0,
        signal_val=0,
        signal_win=None,
        signal_off=0,
        coop=CoopScope.THREAD,
        thread_mode=ThreadMode.INDEPENDENT,
        team=Team.WORLD,
        ctx=None,
    ):
        """Write the low ``value_bytes`` (1 to 8, a compile-time constant) bytes
        of ``value`` at ``dst_off`` in the peer's ``dst_win``."""
        sig = _SIG_TAG[_const(signal_op, "signal_op")]
        sym = raw.PUT_VALUE[f"{_tc(coop, thread_mode)}__{sig}{self._db()}"]
        sym(
            self.dev_comm,
            self._ctx(ctx),
            peer,
            _win(dst_win),
            dst_off,
            value,
            *_signal_args(signal_op, signal_id, signal_val, signal_win, signal_off),
            _gda_flags(team, value_bytes),
        )

    def get(
        self,
        peer,
        remote_win,
        remote_off,
        local_win,
        local_off,
        nbytes,
        *,
        coop=CoopScope.THREAD,
        thread_mode=ThreadMode.INDEPENDENT,
        team=Team.WORLD,
        ctx=None,
    ):
        raw.GET[f"{_tc(coop, thread_mode)}{self._db()}"](
            self.dev_comm,
            self._ctx(ctx),
            peer,
            _win(remote_win),
            remote_off,
            _win(local_win),
            local_off,
            nbytes,
            _gda_flags(team),
        )

    # ── signal ──
    def signal(
        self,
        peer,
        *,
        signal_op=SignalOp.INC,
        signal_id=0,
        signal_val=0,
        signal_win=None,
        signal_off=0,
        coop=CoopScope.THREAD,
        team=Team.WORLD,
        ctx=None,
    ):
        _const(signal_op, "signal_op")
        _const(coop, "coop")
        if signal_op == SignalOp.NONE:
            raise ValueError("cco: signal() requires signal_op INC, ADD or WINDOW_ADD")
        if self.doorbell == GdaDoorbell.CALLER_ORDERED:
            raise ValueError(
                "cco: a CALLER_ORDERED Gda has no signal(); put / put_value with a "
                "signal_op, or flush this handle first and then signal through an "
                "IMMEDIATE one"
            )
        raw.SIGNAL[f"{_COOP_TAG[coop]}__{_SIG_TAG[signal_op]}"](
            self.dev_comm,
            self._ctx(ctx),
            peer,
            *_signal_args(signal_op, signal_id, signal_val, signal_win, signal_off),
            _gda_flags(team),
        )

    def read_signal(self, signal_id, bits=64):
        return raw.cco_gda_read_signal(self.dev_comm, self.ctx, signal_id, bits)

    def reset_signal(self, signal_id):
        raw.cco_gda_reset_signal(self.dev_comm, self.ctx, signal_id)

    def wait_signal(self, signal_id, least, *, bits=64, coop=CoopScope.THREAD):
        raw.WAIT_SIGNAL[_COOP_TAG[_const(coop, "coop")]](
            self.dev_comm, self.ctx, signal_id, least, bits
        )

    # ── counter: local slots, DevCommRequirements.gda_counter_count of them ──
    def counter(self, counter_id, *, coop=CoopScope.WARP, ctx=None):
        """Ring and drain every GDA-team peer's QP on the context, as
        :meth:`flush` does, then add one to local counter ``counter_id``. Needs
        >= warp, and the whole group calls it together."""
        if _const(coop, "coop") == CoopScope.THREAD:
            raise ValueError("cco: counter() needs coop WARP or BLOCK")
        raw.COUNTER[_flush_tag(coop) + self._db(flush=True)](
            self.dev_comm, self._ctx(ctx), counter_id
        )

    def read_counter(self, counter_id, bits=56):
        return raw.cco_gda_read_counter(self.dev_comm, self.ctx, counter_id, bits)

    def reset_counter(self, counter_id):
        raw.cco_gda_reset_counter(self.dev_comm, self.ctx, counter_id)

    def wait_counter(self, counter_id, least, *, bits=56, coop=CoopScope.THREAD):
        """Block until local counter ``counter_id`` is at least ``least``: an
        absolute value, which the wait does not consume (unlike wait_signal)."""
        raw.WAIT_COUNTER[_COOP_TAG[_const(coop, "coop")]](
            self.dev_comm, self.ctx, counter_id, least, bits
        )

    # ── GDA team ──
    @property
    def rank(self):
        """This rank's index in the DevComm's GDA team."""
        return raw.cco_gda_rank(self.dev_comm)

    @property
    def n_ranks(self):
        """Size of the DevComm's GDA team: the world on a FULL connection, the
        nodes on RAIL, worldSize - lsaSize + 1 on CROSSNODE; 0 without GDA."""
        return raw.cco_gda_n_ranks(self.dev_comm)

    def world_peer(self, peer, *, team=Team.GDA):
        """``peer``, numbered in ``team``, as a world rank."""
        return raw.cco_gda_world_peer(self.dev_comm, peer, _gda_flags(team))

    # ── completion: flush / flush_peer need >= warp (THREAD maps to warp);
    # flush_async / wait take any coop ──
    def flush(self, *, coop=CoopScope.WARP, ctx=None):
        raw.FLUSH[_flush_tag(coop) + self._db(flush=True)](
            self.dev_comm, self._ctx(ctx)
        )

    def flush_peer(
        self,
        peer,
        *,
        coop=CoopScope.WARP,
        team=Team.WORLD,
        ctx=None,
    ):
        raw.FLUSH_PEER[_flush_tag(coop) + self._db(flush=True)](
            self.dev_comm, self._ctx(ctx), peer, _gda_flags(team)
        )

    def flush_async(
        self,
        peer,
        *,
        coop=CoopScope.THREAD,
        team=Team.WORLD,
        ctx=None,
    ):
        """Ring ``peer``'s QP up to its current reservation, deferred posts
        included, and return a request (a uint64) for :meth:`wait`. Work can go
        between the two. Wait with the same coop: every lane gets the request
        for THREAD (one per lane) and WARP, only thread 0 for BLOCK."""
        coop = _COOP_TAG[_const(coop, "coop")]
        return raw.FLUSH_ASYNC[coop + self._db(flush=True)](
            self.dev_comm, self._ctx(ctx), peer, _gda_flags(team)
        )

    def wait(self, request, *, coop=CoopScope.THREAD):
        """Poll the CQ until the request :meth:`flush_async` returned has
        completed; use flush_async's coop. THREAD: each lane passes its own
        request. No ``ctx``: the request names the QP."""
        raw.WAIT[_COOP_TAG[_const(coop, "coop")]](self.dev_comm, self.ctx, request)


@cco_struct
class Sdma:
    dev_comm: fx.Int64

    # put / get / put_ptr / get_ptr mirror ccoSdma's, and their keywords its
    # template arguments: coop, local_signal, remote_signal, aggregate,
    # signal_per_copy, same_queue -- all compile-time constants. A signal is a
    # trailing ATOMIC bumping signal_slot(<sender lsa rank>, qid): ours for
    # local_signal, the peer's for remote_signal. Completion is quiet() /
    # quiet_queue() either way; aggregate skips the doorbell (call commit()).
    # put / get also take `signal`, the older name of local_signal; a call that
    # names no signal keeps their old default, a local one.

    def put(
        self,
        peer,
        dst_win,
        dst_off,
        src_win,
        src_off,
        nbytes,
        qid,
        *,
        coop=CoopScope.THREAD,
        signal=None,
        local_signal=None,
        remote_signal=None,
        aggregate=False,
        signal_per_copy=False,
        same_queue=False,
    ):
        """Local ``src_win[src_off:]`` -> ``peer``'s ``dst_win[dst_off:]``."""
        local_signal, remote_signal = sdma_signals(signal, local_signal, remote_signal)
        self.put_ptr(
            peer,
            raw.cco_lsa_ptr(_win(dst_win), peer, dst_off),
            raw.cco_local_ptr(_win(src_win), src_off),
            nbytes,
            qid,
            coop=coop,
            local_signal=local_signal,
            remote_signal=remote_signal,
            aggregate=aggregate,
            signal_per_copy=signal_per_copy,
            same_queue=same_queue,
        )

    def get(
        self,
        peer,
        dst_win,
        dst_off,
        src_win,
        src_off,
        nbytes,
        qid,
        *,
        coop=CoopScope.THREAD,
        signal=None,
        local_signal=None,
        remote_signal=None,
        aggregate=False,
        signal_per_copy=False,
        same_queue=False,
    ):
        """``peer``'s ``src_win[src_off:]`` -> local ``dst_win[dst_off:]``."""
        local_signal, remote_signal = sdma_signals(signal, local_signal, remote_signal)
        self.get_ptr(
            peer,
            raw.cco_local_ptr(_win(dst_win), dst_off),
            raw.cco_lsa_ptr(_win(src_win), peer, src_off),
            nbytes,
            qid,
            coop=coop,
            local_signal=local_signal,
            remote_signal=remote_signal,
            aggregate=aggregate,
            signal_per_copy=signal_per_copy,
            same_queue=same_queue,
        )

    def put_ptr(
        self,
        peer,
        dst_ptr,
        src_ptr,
        nbytes,
        qid,
        *,
        coop=CoopScope.THREAD,
        local_signal=False,
        remote_signal=False,
        aggregate=False,
        signal_per_copy=False,
        same_queue=False,
    ):
        """put() on resolved addresses: ``dst_ptr`` is ``peer``'s memory as mapped
        here (``Window.lsa_ptr``), ``src_ptr`` ours. Neither is checked."""
        self._ptr(
            raw.SDMA_PUT_PTR,
            peer,
            dst_ptr,
            src_ptr,
            nbytes,
            qid,
            coop,
            local_signal,
            remote_signal,
            aggregate,
            signal_per_copy,
            same_queue,
        )

    def get_ptr(
        self,
        peer,
        dst_ptr,
        src_ptr,
        nbytes,
        qid,
        *,
        coop=CoopScope.THREAD,
        local_signal=False,
        remote_signal=False,
        aggregate=False,
        signal_per_copy=False,
        same_queue=False,
    ):
        """get() on resolved addresses: ``dst_ptr`` ours, ``src_ptr`` ``peer``'s
        memory as mapped here. Neither is checked."""
        self._ptr(
            raw.SDMA_GET_PTR,
            peer,
            dst_ptr,
            src_ptr,
            nbytes,
            qid,
            coop,
            local_signal,
            remote_signal,
            aggregate,
            signal_per_copy,
            same_queue,
        )

    def _ptr(
        self,
        table,
        peer,
        dst_ptr,
        src_ptr,
        nbytes,
        qid,
        coop,
        local_signal,
        remote_signal,
        aggregate,
        signal_per_copy,
        same_queue,
    ):
        coop = _const(coop, "coop")
        flags = sdma_flags(
            coop,
            local_signal=_const(local_signal, "local_signal"),
            remote_signal=_const(remote_signal, "remote_signal"),
            aggregate=_const(aggregate, "aggregate"),
            signal_per_copy=_const(signal_per_copy, "signal_per_copy"),
            same_queue=_const(same_queue, "same_queue"),
        )
        table[_COOP_TAG[coop]](
            self.dev_comm, peer, dst_ptr, src_ptr, nbytes, qid, flags
        )

    def _xfer2d(
        self,
        op,
        peer,
        dst_win,
        dst_off,
        dst_pitch,
        src_win,
        src_off,
        src_pitch,
        width_bytes,
        height,
        qid,
        coop,
        signal,
        aggregate,
    ):
        tag = _COOP_TAG[_const(coop, "coop")]
        if not signal:
            tag += "_ns"
        flags = 1 if aggregate else 0
        raw.SDMA_XFER2D[f"{op}2d__{tag}"](
            self.dev_comm,
            peer,
            _win(dst_win),
            dst_off,
            dst_pitch,
            _win(src_win),
            src_off,
            src_pitch,
            width_bytes,
            height,
            qid,
            flags,
        )

    def put2d(
        self,
        peer,
        dst_win,
        dst_off,
        dst_pitch,
        src_win,
        src_off,
        src_pitch,
        width_bytes,
        height,
        qid,
        *,
        coop=CoopScope.THREAD,
        signal=True,
        aggregate=False,
    ):
        """One rectangle, ``height`` rows of ``width_bytes``, in a single packet.

        Offsets locate the rectangle's first byte, pitches are the two buffers'
        row strides in bytes. At THREAD coop, lanes targeting the same
        (peer, qid) go out as one batch with one signal.
        """
        self._xfer2d(
            "put",
            peer,
            dst_win,
            dst_off,
            dst_pitch,
            src_win,
            src_off,
            src_pitch,
            width_bytes,
            height,
            qid,
            coop,
            signal,
            aggregate,
        )

    def get2d(
        self,
        peer,
        dst_win,
        dst_off,
        dst_pitch,
        src_win,
        src_off,
        src_pitch,
        width_bytes,
        height,
        qid,
        *,
        coop=CoopScope.THREAD,
        signal=True,
        aggregate=False,
    ):
        """Peer -> local counterpart of :meth:`put2d`."""
        self._xfer2d(
            "get",
            peer,
            dst_win,
            dst_off,
            dst_pitch,
            src_win,
            src_off,
            src_pitch,
            width_bytes,
            height,
            qid,
            coop,
            signal,
            aggregate,
        )

    def put2d_ptr(
        self,
        peer,
        dst_ptr,
        dst_pitch,
        src_ptr,
        src_pitch,
        width_bytes,
        height,
        qid,
        *,
        coop=CoopScope.THREAD,
        local_signal=False,
        remote_signal=False,
        aggregate=False,
    ):
        """put2d() on resolved addresses, as put_ptr() is to put(): ``dst_ptr`` is
        ``peer``'s memory as mapped here (``Window.lsa_ptr``), ``src_ptr`` ours.
        Neither is checked. ``remote_signal`` bumps ``peer``'s signal slot for
        (our lsa rank, ``qid``) once the rectangle has landed."""
        self._ptr2d(
            raw.SDMA_PUT2D_PTR,
            peer,
            dst_ptr,
            dst_pitch,
            src_ptr,
            src_pitch,
            width_bytes,
            height,
            qid,
            coop,
            local_signal,
            remote_signal,
            aggregate,
        )

    def get2d_ptr(
        self,
        peer,
        dst_ptr,
        dst_pitch,
        src_ptr,
        src_pitch,
        width_bytes,
        height,
        qid,
        *,
        coop=CoopScope.THREAD,
        local_signal=False,
        remote_signal=False,
        aggregate=False,
    ):
        """get2d() on resolved addresses: ``dst_ptr`` ours, ``src_ptr`` ``peer``'s
        memory as mapped here. Neither is checked."""
        self._ptr2d(
            raw.SDMA_GET2D_PTR,
            peer,
            dst_ptr,
            dst_pitch,
            src_ptr,
            src_pitch,
            width_bytes,
            height,
            qid,
            coop,
            local_signal,
            remote_signal,
            aggregate,
        )

    def _ptr2d(
        self,
        table,
        peer,
        dst_ptr,
        dst_pitch,
        src_ptr,
        src_pitch,
        width_bytes,
        height,
        qid,
        coop,
        local_signal,
        remote_signal,
        aggregate,
    ):
        coop = _const(coop, "coop")
        flags = sdma_flags(
            coop,
            local_signal=_const(local_signal, "local_signal"),
            remote_signal=_const(remote_signal, "remote_signal"),
            aggregate=_const(aggregate, "aggregate"),
        )
        table[_COOP_TAG[coop]](
            self.dev_comm,
            peer,
            dst_ptr,
            dst_pitch,
            src_ptr,
            src_pitch,
            width_bytes,
            height,
            qid,
            flags,
        )

    # post_wait_mem / post_wait_signal / put_broadcast mirror ccoSdma's, with its
    # template arguments as compile-time keywords (coop, aggregate, and for the
    # broadcast local_signal / remote_signal). They post from ONE issuer: thread
    # scope serializes the active lanes, warp/block scope lets the leader post.

    def post_wait_mem(
        self,
        peer,
        qid,
        win,
        offset,
        value,
        *,
        cmp=SdmaCmp.EQ,
        mask=0xFFFFFFFF,
        coop=CoopScope.THREAD,
        aggregate=False,
    ):
        """Park queue ``(peer, qid)`` until ``(*flag & mask) <cmp> value`` holds,
        with ``flag`` at ``win[offset:]`` on THIS GPU. The copy engine does the
        polling, so no CU spins and none has to be there when the flag flips;
        everything posted to the queue afterwards (puts, signals) runs once it
        holds. Only the low 32 bits of ``value`` and ``mask`` are compared.

        The queue stays blocked until the condition holds (no timeout), and a full
        ring spins the poster, so give a waiting queue its own ``qid``.
        ``aggregate=True`` skips the doorbell: ``post_wait_mem`` + ``put`` (both
        aggregate) + ``commit`` is one doorbell for the pair."""
        coop = _const(coop, "coop")
        raw.SDMA_POST_WAIT_MEM[_COOP_TAG[coop]](
            self.dev_comm,
            peer,
            qid,
            _win(win),
            offset,
            value,
            _const(cmp, "cmp"),
            mask,
            sdma_flags(coop, aggregate=_const(aggregate, "aggregate")),
        )

    def post_wait_mem_put_ptr(
        self,
        peer,
        qid,
        win,
        offset,
        value,
        dst_ptr,
        src_ptr,
        nbytes,
        *,
        cmp=SdmaCmp.EQ,
        mask=0xFFFFFFFF,
        local_signal=False,
        remote_signal=False,
        aggregate=False,
    ):
        """``post_wait_mem`` + ``put_ptr`` on queue ``(peer, qid)`` in one
        reservation and one doorbell. The copy of ``nbytes`` from ``src_ptr``
        (ours) to ``dst_ptr`` (``peer``'s memory as mapped here, e.g.
        ``Window.lsa_ptr``) and its signals run once ``(*flag & mask) <cmp>
        value`` holds, ``flag`` being ``win[offset:]`` on THIS GPU; the kernel
        may exit right after posting. Thread scope; ``nbytes == 0`` posts the
        wait and signals only, and nothing at all without a signal;
        ``aggregate=True`` leaves the doorbell to ``commit``. The queue is
        blocked until the condition holds: give it its own ``qid``. Lanes on
        distinct queues post in parallel, lanes on one queue in turn. A copy
        over ``CCO_SDMA_MAX_COPY_BYTES`` (~1 GiB) is posted as wait + chunked
        put + commit, one lane at a time. An engine wait that already holds
        still costs more than a CU read: if the flag is often set, read it once
        and ``put_ptr`` when it holds (example 12)."""
        raw.cco_sdma_post_wait_mem_put_ptr_thread(
            self.dev_comm,
            peer,
            qid,
            _win(win),
            offset,
            value,
            _const(cmp, "cmp"),
            mask,
            dst_ptr,
            src_ptr,
            nbytes,
            sdma_flags(
                CoopScope.THREAD,
                local_signal=_const(local_signal, "local_signal"),
                remote_signal=_const(remote_signal, "remote_signal"),
                aggregate=_const(aggregate, "aggregate"),
            ),
        )

    def post_wait_signal(
        self,
        peer,
        qid,
        src_lsa_rank,
        sig_qid,
        expected,
        *,
        coop=CoopScope.THREAD,
        aggregate=False,
    ):
        """``post_wait_mem`` on our own ``signal_slot(src_lsa_rank, sig_qid)``:
        run what follows on ``(peer, qid)`` once that counter reaches ``expected``
        (a running total, as for ``wait_signal``), with the engine waiting. The
        engine compares 32 bits, so ``expected`` must stay below 2**32; a larger
        value releases early."""
        coop = _const(coop, "coop")
        raw.SDMA_POST_WAIT_SIGNAL[_COOP_TAG[coop]](
            self.dev_comm,
            peer,
            qid,
            src_lsa_rank,
            sig_qid,
            expected,
            sdma_flags(coop, aggregate=_const(aggregate, "aggregate")),
        )

    def put_broadcast(
        self,
        peer,
        dst_win,
        dst_off,
        peer2,
        dst_win2,
        dst_off2,
        src_win,
        src_off,
        nbytes,
        qid,
        *,
        coop=CoopScope.THREAD,
        local_signal=False,
        remote_signal=False,
        aggregate=False,
    ):
        """Local ``src_win[src_off:]`` -> ``peer``'s ``dst_win[dst_off:]`` AND
        ``peer2``'s ``dst_win2[dst_off2:]`` in one COPY packet (``peer2`` may be
        our own LSA rank). ``peer`` also selects the queue, ``(peer, qid)``.

        Unlike ``put``, no signal is the default. ``local_signal`` is one trailing
        ATOMIC into our own ``signal_slot(<our rank>, qid)``; ``remote_signal``
        one into each distinct destination peer other than ourselves. A signal
        slot counts per (source rank, ``qid``), not per physical queue, so a
        per-queue waiter can be released by a broadcast's signal early: use a
        ``qid`` of its own if you wait on one queue's completion.

        Not a speedup for fan-out: with a remote destination one engine does not
        overlap the two writes, and two ``put``s are faster. It only wins when
        both destinations are local."""
        coop = _const(coop, "coop")
        raw.SDMA_PUT_BROADCAST[_COOP_TAG[coop]](
            self.dev_comm,
            peer,
            _win(dst_win),
            dst_off,
            peer2,
            _win(dst_win2),
            dst_off2,
            _win(src_win),
            src_off,
            nbytes,
            qid,
            sdma_flags(
                coop,
                local_signal=_const(local_signal, "local_signal"),
                remote_signal=_const(remote_signal, "remote_signal"),
                aggregate=_const(aggregate, "aggregate"),
            ),
        )

    def commit(self, peer, qid=0, *, coop=CoopScope.THREAD):
        """Ring the doorbell for aggregate=True ops (thread: queue `qid`; warp/block: all)."""
        raw.SDMA_COMMIT[_COOP_TAG[_const(coop, "coop")]](self.dev_comm, peer, qid)

    def quiet(self, peer, *, coop=CoopScope.THREAD):
        """Wait for all outstanding SDMA ops to `peer` across every queue."""
        raw.SDMA_QUIET[_COOP_TAG[_const(coop, "coop")]](self.dev_comm, peer)

    def quiet_queue(self, peer, qid):
        """Wait on a single (peer, queueId) queue only."""
        raw.cco_sdma_quiet_queue(self.dev_comm, peer, qid)

    def kick_queue(self, peer, qid):
        """Ring the (peer, queueId) queue's last doorbell again, in case it was
        lost, as ``quiet_queue`` does for a queue that stops draining. Posts
        nothing and does not wait; safe while other waves post to the queue."""
        raw.cco_sdma_kick_queue(self.dev_comm, peer, qid)

    def wait_signal(self, src_lsa_rank, qid, expected):
        """Spin until signal_slot(src_lsa_rank, qid) reaches ``expected`` (a
        running total the caller keeps; the counter is never reset)."""
        raw.cco_sdma_wait_signal(self.dev_comm, src_lsa_rank, qid, expected)

    def signal_slot(self, src_lsa_rank, qid):
        """Address of our uint64 counter that ``src_lsa_rank``'s signalling
        puts/gets on ``qid`` increment; 0 when out of range. The SDMA engine
        writes it: poll it with a system-scope atomic load, acquire if you then
        read the data it covers."""
        return raw.cco_sdma_signal_slot(self.dev_comm, src_lsa_rank, qid)


@cco_struct
class DevComm:
    """Handle for a device-resident ``ccoDevComm``."""

    ptr: fx.Int64

    @property
    def rank(self):
        return raw.cco_devcomm_rank(self.ptr)

    @property
    def world_size(self):
        return raw.cco_devcomm_world_size(self.ptr)

    @property
    def lsa_rank(self):
        return raw.cco_devcomm_lsa_rank(self.ptr)

    @property
    def lsa_size(self):
        return raw.cco_devcomm_lsa_size(self.ptr)

    def gda(self, ctx=0, doorbell=GdaDoorbell.IMMEDIATE) -> Gda:
        """Build a GDA handle on this devComm for the given (compile-time)
        context index and :class:`GdaDoorbell` mode. Handles on one context
        share its QPs, whatever their mode (see :class:`GdaDoorbell`)."""
        gda_doorbell_tag(_const(doorbell, "doorbell"))  # rejects an unknown mode
        return Gda(dev_comm=self.ptr, ctx=ctx, doorbell=doorbell)

    def sdma(self) -> Sdma:
        """Build an SDMA handle on this devComm (LSA copy-engine put/get)."""
        return Sdma(dev_comm=self.ptr)
