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
"""Framework-independent ABI metadata for the CCO device bitcode.

The entries in :data:`CCO_DEVICE_FUNCTIONS` map friendly Python names to the
monomorphized ``extern "C"`` symbols emitted by
``src/cco/device/cco_device_wrapper.cpp``.  FlyDSL and Triton both consume this
table so the scalar ABI has one source of truth.

All side-effect-only wrappers return ``int32`` status 0.  Triton's
``extern_elementwise`` requires a concrete return element type, including when
an argument is a block value.
"""

from __future__ import annotations


class CoopScope:
    """Cooperative-group scope used by monomorphized CCO wrappers."""

    THREAD = 0
    WARP = 1
    BLOCK = 2


class SignalOp:
    """Remote action attached to a GDA operation.

    ``INC`` / ``ADD`` add to signal slot ``signal_id`` of the peer's DevComm,
    which the peer reads with wait_signal / read_signal. ``WINDOW_ADD`` (C++
    ``ccoGda_WindowSignalAdd``) adds ``signal_val`` to the 8 bytes at
    ``signal_off`` (8-byte aligned) in the peer's copy of the caller's window
    ``signal_win``; the peer polls that memory itself, wait_signal /
    read_signal do not see it.
    """

    NONE = 0
    INC = 1
    ADD = 2
    WINDOW_ADD = 3


class ThreadMode:
    """How participating lanes contribute to a GDA data-path operation.

    ``INDEPENDENT`` makes each participating thread issue its own transfer.
    ``AGGREGATE`` gives the warp's lanes one reservation and one doorbell (each
    lane still posts its own WQE; a signal fires once, with the last active
    lane's signal arguments) and is valid only with ``CoopScope.THREAD``;
    every lane in the warp must enter the operation, with the same peer and ctx.
    """

    INDEPENDENT = 0
    AGGREGATE = 1


class Team:
    """C++ ``ccoTeamMode``: how a GDA op numbers ``peer``. ``WORLD`` is a world
    rank; ``GDA`` an index in the DevComm's GDA team, i.e. the node index on a
    ``GDA_CONNECTION_RAIL`` connection."""

    WORLD = 0
    GDA = 2


class GdaDoorbell:
    """C++ ``ccoGdaDoorbellMode``, a GDA handle's compile-time mode
    (``ccoGda<P, Mode>``); each mode has its own wrapper symbols.

    The mode belongs to the handle, the doorbell state to the QP: one per (peer,
    ctx % gda_context_count). Handles on one context, and per-call ``ctx=``
    values that land on it, share its QPs whatever their mode."""

    # A post rings its own doorbell (coalesced with posts behind it).
    IMMEDIATE = 0
    # A post writes its WQEs and a ready mark but does not ring; the next ring
    # that reaches it (an IMMEDIATE post or signal after it, flush, flush_peer,
    # flush_async, counter, a full SQ) releases it. Mixes freely with IMMEDIATE
    # on a QP.
    DEFERRED = 1
    # A post writes its WQEs only; only a CALLER_ORDERED flush or counter
    # releases it. Contract, unchecked: every post on the QP has returned when
    # that flush starts (e.g. posters bump a counter after the post returns, the
    # flusher waits for it); while any is pending, only CALLER_ORDERED handles
    # post to or flush the QP, so give such traffic its own contexts; fewer than
    # the SQ depth in WQEs (one per posting lane, plus one per signal) between
    # two flushes. flush() and counter() ring every peer's QP on the context, so
    # the contract then covers all of them. No signal(): put with a signal_op
    # instead.
    CALLER_ORDERED = 2


# Symbol suffix per mode: put / put_value / get have all three; a flush only
# CALLER_ORDERED's, since any other flush releases deferred posts.
GDA_DOORBELL_TAG = {
    GdaDoorbell.IMMEDIATE: "",
    GdaDoorbell.DEFERRED: "__deferred",
    GdaDoorbell.CALLER_ORDERED: "__caller_ordered",
}
GDA_FLUSH_DOORBELL_TAG = {**GDA_DOORBELL_TAG, GdaDoorbell.DEFERRED: ""}


def gda_doorbell_tag(doorbell, *, flush=False):
    """Symbol suffix of ``doorbell`` for a data-path op, or a flush op."""
    table = GDA_FLUSH_DOORBELL_TAG if flush else GDA_DOORBELL_TAG
    # A bool is an int: True would read as DEFERRED.
    if isinstance(doorbell, bool) or doorbell not in table:
        raise ValueError(
            "cco: GDA doorbell must be GdaDoorbell.IMMEDIATE, DEFERRED or "
            f"CALLER_ORDERED, not {doorbell!r}"
        )
    return table[doorbell]


class GdaFlags:
    """The trailing ``flags`` word of the GDA wrappers that take a peer (put,
    put_value, get, signal, flush_peer, flush_async, world_peer). Pass a
    compile-time constant: the wrapper is inlined and its dispatch on ``flags``
    then folds to one instantiation. Any other bit traps."""

    # peer is numbered in Team.GDA rather than Team.WORLD.
    TEAM_GDA = 1 << 8
    # put_value only: how many low bytes of the value to write, 1 to 8; 0 is 8.
    VALUE_BYTES_SHIFT = 12


def gda_flags(*, team=Team.WORLD, value_bytes=8):
    """:class:`GdaFlags` for one GDA op; the arguments are C++'s template ones.
    ``value_bytes`` is put_value's width (C++ ``putValue<T>``)."""
    if team not in (Team.WORLD, Team.GDA):
        raise ValueError("cco: GDA team must be Team.WORLD or Team.GDA")
    # A bool is an int: True would read as 1 byte.
    if isinstance(value_bytes, bool) or value_bytes not in range(1, 9):
        raise ValueError(
            f"cco: put_value value_bytes must be 1 to 8, not {value_bytes!r}"
        )
    flags = GdaFlags.TEAM_GDA if team == Team.GDA else 0
    return flags | (value_bytes % 8) << GdaFlags.VALUE_BYTES_SHIFT


class SdmaOptFlags:
    """C++ ``ccoSdmaOptFlags``. The window put/get wrappers (``cco_sdma_put__<tag>``
    and friends) honour AGGREGATE only; :class:`SdmaFlags` carries both."""

    DEFAULT = 0
    AGGREGATE = 1
    SIGNAL_PER_COPY = 2


class SdmaFlags:
    """The ``flags`` word of ``cco_sdma_{put,get}_ptr__<coop>``: every template axis
    of ``ccoSdma::putPtr`` / ``getPtr`` besides Coop. Bits 0-1 are
    :class:`SdmaOptFlags`. Pass a compile-time constant: the wrapper is inlined
    and its dispatch on ``flags`` then folds to one instantiation."""

    AGGREGATE = SdmaOptFlags.AGGREGATE
    SIGNAL_PER_COPY = SdmaOptFlags.SIGNAL_PER_COPY
    LOCAL_SIGNAL = 1 << 2
    REMOTE_SIGNAL = 1 << 3
    SAME_QUEUE = 1 << 4


class SdmaCmp:
    """C++ ``ccoSdmaCmp``: the comparison of an engine-side wait
    (``Sdma.post_wait_mem``), applied to ``(*flag & mask)`` against ``value``."""

    ALWAYS = 0
    LT = 1
    LE = 2
    EQ = 3
    NE = 4
    GE = 5
    GT = 6


def sdma_flags(
    coop,
    *,
    local_signal=False,
    remote_signal=False,
    aggregate=False,
    signal_per_copy=False,
    same_queue=False,
):
    """:class:`SdmaFlags` for one put/get; the arguments are C++'s template ones."""
    if same_queue and coop != CoopScope.THREAD:
        raise ValueError("cco: same_queue requires CoopScope.THREAD")
    return (
        (SdmaFlags.LOCAL_SIGNAL if local_signal else 0)
        | (SdmaFlags.REMOTE_SIGNAL if remote_signal else 0)
        | (SdmaFlags.AGGREGATE if aggregate else 0)
        | (SdmaFlags.SIGNAL_PER_COPY if signal_per_copy else 0)
        | (SdmaFlags.SAME_QUEUE if same_queue else 0)
    )


def sdma_signals(signal, local_signal, remote_signal):
    """(local_signal, remote_signal) of a window put/get. ``signal`` is the old
    name of ``local_signal``; a call naming neither signal keeps the old
    default, a local one."""
    if signal is not None and local_signal is not None:
        raise TypeError("cco: pass signal or local_signal, not both")
    if local_signal is None:
        local_signal = signal if signal is not None else remote_signal is None
    return bool(local_signal), bool(remote_signal)


SIGNAL_TAG = {
    SignalOp.NONE: "none",
    SignalOp.INC: "inc",
    SignalOp.ADD: "add",
    SignalOp.WINDOW_ADD: "wadd",
}
COOP_TAG = {
    CoopScope.THREAD: "thread",
    CoopScope.WARP: "warp",
    CoopScope.BLOCK: "block",
}
DATA_PATH_TAG = {
    (ThreadMode.INDEPENDENT, CoopScope.THREAD): "it",
    (ThreadMode.INDEPENDENT, CoopScope.WARP): "iw",
    (ThreadMode.INDEPENDENT, CoopScope.BLOCK): "ib",
    (ThreadMode.AGGREGATE, CoopScope.THREAD): "at",
}

GDA_DATA_TAGS = tuple(DATA_PATH_TAG.values())
GDA_SIGNAL_TAGS = tuple(SIGNAL_TAG.values())
COOP_TAGS = tuple(COOP_TAG.values())
GDA_DOORBELL_TAGS = tuple(GDA_DOORBELL_TAG.values())
GDA_FLUSH_DOORBELL_TAGS = tuple(dict.fromkeys(GDA_FLUSH_DOORBELL_TAG.values()))

_U64 = "uint64"
_I32 = "int32"

CCO_DEVICE_FUNCTIONS: dict[str, dict] = {}


def _add(
    name: str,
    symbol: str,
    args: list[str],
    ret: str,
    *,
    pure: bool = False,
    family: str,
    tag: str | None = None,
    params: list[str] | None = None,
    defaults: dict | None = None,
) -> None:
    CCO_DEVICE_FUNCTIONS[name] = {
        "symbol": symbol,
        "args": args,
        "ret": ret,
        "pure": pure,
        "family": family,
        "tag": tag,
    }
    if params is not None:
        # Keyword-called functions (the fusion hooks): their parameter names,
        # in args' order, and the defaults of those a caller may leave out.
        CCO_DEVICE_FUNCTIONS[name]["params"] = params
        CCO_DEVICE_FUNCTIONS[name]["defaults"] = defaults or {}


# Axis-free LSA and DevComm queries.
_add(
    "lsa_ptr",
    "cco_lsa_ptr",
    [_U64, _I32, _U64],
    _U64,
    pure=True,
    family="lsa",
)
# Window geometry, for callers that need many addresses from one window.
# Both read through an address_space(1) pointer so the access is a global_load
# (vmcnt only) rather than the flat_load a generic pointer forces (vmcnt and
# lgkmcnt). See cco_lsa_win_base in the device wrapper.
_add("lsa_win_base", "cco_lsa_win_base", [_U64], _U64, pure=True, family="lsa")
_add("lsa_stride", "cco_lsa_stride", [_U64], _U64, pure=True, family="lsa")
_add("local_ptr", "cco_local_ptr", [_U64, _U64], _U64, pure=True, family="lsa")

# Bounded waits: (window, addr, greater / at_least, value, where, peer) -> last value read.
_add(
    "wait_i32",
    "cco_wait_i32",
    [_U64, _U64, _I32, _I32, _U64, _I32],
    _I32,
    family="wait",
)
_add(
    "wait_i64",
    "cco_wait_i64",
    [_U64, _U64, _I32, _U64, _U64, _I32],
    _U64,
    family="wait",
)
_add("comm_tripped", "cco_comm_tripped", [_U64], _I32, family="wait")
_add("comm_skipped", "cco_comm_skipped", [_U64], _U64, family="wait")


def wait_tag(name: str) -> int:
    """C++ ``ccoWaitTag``: up to 8 ASCII characters that name a wait in ``CommFault.where``."""
    raw = name.encode("ascii")
    if len(raw) > 8:
        raise ValueError(f"wait name {name!r} is longer than 8 characters")
    return int.from_bytes(raw, "little")


# Benchmark-only publication primitive. It is not a cooperative barrier:
# leaderOnly=1 fences thread 0 only, so producers must synchronize first and
# must not use it as a substitute for a per-lane release fence.
_add(
    "system_fence",
    "cco_system_fence",
    [_I32],
    _I32,
    family="sync",
)
# Compute-communication fusion hooks (SDMA builds only): each fused GEMM +
# collective op's protocol, which a GEMM in any kernel language attaches to.
# *_tile_m / *_tile_n are tile walks (pure); the tails, posters and gates are
# block-cooperative (every thread calls them, the tails after the C stores, the
# gates before the first A load), except the wave-level a2a_gemm_wait_band. A
# payload is up to two segments of seven uint64 each (SEGMENT_FIELDS below;
# mori.cco.device.fusion.Segment). See src/cco/device/cco_fusion_hooks.hpp for
# each contract.
#
# The bindings take a hook's arguments as keywords, so each hook's signature
# below names its parameters: the C++ names in snake_case, in the C++ order
# (tests/python/cco/test_fusion_hooks.py checks both against the source). A
# parameter has a default only where leaving it out turns a feature off: the
# second segment, the first one's 2D shape, gemm_ar's pipe and compact layout,
# gemm_a2a's timeline. A parameter added later gets the default that keeps the
# old behaviour, so existing calls stay valid. A change to a signature, or to
# what an argument means, bumps FUSION_ABI_VERSION and CCO_FUSION_ABI_VERSION
# in the C++; the bindings refuse a bitcode of another version.
FUSION_ABI_VERSION = 2

#: A segment's seven uint64, in the hooks' order: the fields of
#: CCO_FUSION_SEG_PARAMS, which the tests read from the C++
#: (mori.cco.device.fusion_abi.parse_hooks). Segment and the bindings take the
#: order from here.
SEGMENT_FIELDS = ("src", "src_peer", "dst", "chunk", "width", "height", "pitch")

_FUSION_TYPES = {"i32": _I32, "u64": _U64}


def _seg(n):
    """CCO_FUSION_SEG_PARAMS(n): segment n's seven uint64."""
    return " ".join(f"s{n}_{f}:u64" for f in SEGMENT_FIELDS)


# Segment 0 is a plain run unless the caller gives it a shape (Segment's
# defaults); segment 1 is absent (width 0) unless the caller passes one.
_SEG_DEFAULTS = {
    "s0_src_peer": 0,
    "s0_chunk": 0,
    "s0_height": 1,
    "s0_pitch": 0,
    **{f"s1_{f}": 1 if f == "height" else 0 for f in SEGMENT_FIELDS},
}

for _name, _sig, _pure, _defaults in (
    # GEMM + all-reduce / reduce-scatter (gemm_ar).
    (
        "gemm_ar_tile_m",
        "linear:i32 n_blocks:i32 ws:i32 rank:i32 m_tiles_per_peer:i32",
        True,
        {},
    ),
    ("gemm_ar_tile_n", "linear:i32 n_blocks:i32", True, {}),
    (
        "gemm_ar_tile_done",
        "dc:u64 win:u64 block_m:i32 rank:i32 m:i32 slice_rows:i32 block_rows:i32"
        " n_blocks:i32 m_tiles_per_chunk:i32 chunks:i32 counter_off:u64"
        " lock_off:u64 queues:i32 emit_put:i32 ctr_order:i32"
        " pipe_group_chunks:i32 posted_off:u64 compact_skip:u64 "
        + _seg(0)
        + " "
        + _seg(1),
        False,
        {
            "pipe_group_chunks": 0,
            "posted_off": 0,
            "compact_skip": 0,
            **_SEG_DEFAULTS,
        },
    ),
    # GEMM + all-gather (gemm_ag); credit_begin is gemm_a2a's too.
    ("rowmajor_tile_m", "linear:i32 n_blocks:i32", True, {}),
    ("rowmajor_tile_n", "linear:i32 n_blocks:i32", True, {}),
    (
        "credit_begin",
        "win:u64 rank:i32 ws:i32 credit_off:u64 flag_off:u64",
        False,
        {},
    ),
    (
        "gemm_ag_tile_done",
        "dc:u64 win:u64 block_m:i32 rank:i32 ws:i32 m_tiles_per_chunk:i32"
        " tiles_per_chunk:i32 chunk_bytes:u64 recv_off:u64 counter_off:u64"
        " credit_off:u64 queues:i32 epoch:i32 credit:i32 emit_put:i32 fence:i32"
        " serial:i32 chunks:i32 lock_off:u64",
        False,
        {},
    ),
    # GEMM + all-to-all (gemm_a2a): the rotated walk or a host-built order, and
    # the tail over a chunk plan (four words of u16 sizes; chunk_plan_args).
    ("gemm_a2a_tile_m", "linear:i32 nbp:i32 ws:i32 rank:i32 stripe:i32", True, {}),
    ("gemm_a2a_tile_n", "linear:i32 nbp:i32 ws:i32 rank:i32 stripe:i32", True, {}),
    ("sched_code", "win:u64 rank:i32 sched_off:u64 linear:i32", False, {}),
    (
        "gemm_a2a_tile_done",
        "dc:u64 win:u64 block_m:i32 block_n:i32 rank:i32 nbp:i32 chunks:i32"
        " plan0:u64 plan1:u64 plan2:u64 plan3:u64 row_tile_bytes:u64"
        " recv_off:u64 staging_off:u64 cap_slab_bytes:u64 counter_off:u64"
        " lock_off:u64 credit_off:u64 flag_off:u64 queues:i32 credit:i32"
        " emit_put:i32 ctr_acq_rel:i32 stamp_off:u64 stamp_grid:i32"
        " stamp_chunk0:i32 fence:i32",
        False,
        # fence: PRODUCER_FENCES; 1 (thread 0's system fence) is the tail
        # before the parameter existed.
        {"stamp_off": 0, "stamp_grid": 0, "stamp_chunk0": 0, "fence": 1},
    ),
    # All-gather + GEMM (ag_gemm).
    ("ag_gemm_epoch", "win:u64 rank:i32 epoch_off:u64", False, {}),
    (
        "ag_gemm_post",
        "dc:u64 win:u64 rank:i32 ws:i32 epoch:i32 chunks:i32 flag_off:u64"
        " max_chunks:i32 queues:i32 " + _seg(0) + " " + _seg(1),
        False,
        dict(_SEG_DEFAULTS),
    ),
    (
        "ag_gemm_tile_m",
        "t:i32 local_tiles:i32 nb:i32 mtpc:i32 ws:i32 rank:i32 mt_local:i32",
        True,
        {},
    ),
    ("ag_gemm_tile_n", "t:i32 local_tiles:i32 nb:i32", True, {}),
    (
        "ag_gemm_wait_tile",
        "win:u64 rank:i32 epoch:i32 block_m:i32 mt_local:i32 mtpc:i32"
        " flag_off:u64 max_chunks:i32",
        False,
        {},
    ),
    # All-to-all + GEMM (a2a_gemm).
    (
        "a2a_gemm_post",
        "dc:u64 win:u64 rank:i32 ws:i32 chunks:i32 queues:i32 "
        + _seg(0)
        + " "
        + _seg(1),
        False,
        dict(_SEG_DEFAULTS),
    ),
    ("a2a_gemm_tile_m", "t:i32 tiles:i32 nb:i32", True, {}),
    ("a2a_gemm_tile_n", "t:i32 tiles:i32 nb:i32", True, {}),
    (
        "a2a_gemm_wait_band",
        "dc:u64 win:u64 rank:i32 src:i32 chunk:i32 qid:i32 sig_base_off:u64"
        " acquire:i32",
        False,
        {},
    ),
    (
        "a2a_gemm_wait_tile",
        "dc:u64 win:u64 rank:i32 ws:i32 chunk:i32 qid:i32 sig_base_off:u64"
        " acquire:i32",
        False,
        {},
    ),
    ("a2a_gemm_drain", "dc:u64 rank:i32 ws:i32 queues:i32", False, {}),
):
    _params = [p.split(":") for p in _sig.split()]
    _add(
        f"fusion_{_name}",
        f"cco_fusion_{_name}",
        [_FUSION_TYPES[t] for _, t in _params],
        _I32,
        pure=_pure,
        family="sdma_fusion",
        params=[n for n, _ in _params],
        defaults=_defaults,
    )
for _field in ("rank", "world_size", "lsa_rank", "lsa_size"):
    _add(
        f"devcomm_{_field}",
        f"cco_devcomm_{_field}",
        [_U64],
        _I32,
        pure=True,
        family="devcomm",
    )

# SDMA put/get variants.
_sdma_xfer_args = [_U64, _I32, _U64, _U64, _U64, _U64, _U64, _I32, _I32]
for _op in ("put", "get"):
    for _tag in (
        "thread",
        "warp",
        "block",
        "thread_ns",
        "warp_ns",
        "block_ns",
    ):
        _add(
            f"sdma_{_op}_{_tag}",
            f"cco_sdma_{_op}__{_tag}",
            _sdma_xfer_args,
            _I32,
            family=f"sdma_{_op}",
            tag=_tag,
        )

# SDMA 2D put/get: (devComm, peer, dstWin, dstOff, dstPitch, srcWin, srcOff,
# srcPitch, widthBytes, height, qid, flags).
_sdma_xfer2d_args = [
    _U64,
    _I32,
    _U64,
    _U64,
    _I32,
    _U64,
    _U64,
    _I32,
    _I32,
    _I32,
    _I32,
    _I32,
]
for _op in ("put", "get"):
    for _tag in (
        "thread",
        "warp",
        "block",
        "thread_ns",
        "warp_ns",
        "block_ns",
    ):
        _add(
            f"sdma_{_op}2d_{_tag}",
            f"cco_sdma_{_op}2d__{_tag}",
            _sdma_xfer2d_args,
            _I32,
            family=f"sdma_{_op}2d",
            tag=_tag,
        )

for _tag in COOP_TAGS:
    _add(
        f"sdma_quiet_{_tag}",
        f"cco_sdma_quiet__{_tag}",
        [_U64, _I32],
        _I32,
        family="sdma_quiet",
        tag=_tag,
    )
    _add(
        f"sdma_commit_{_tag}",
        f"cco_sdma_commit__{_tag}",
        [_U64, _I32, _I32],
        _I32,
        family="sdma_commit",
        tag=_tag,
    )
_add(
    "sdma_quiet_queue",
    "cco_sdma_quiet_queue",
    [_U64, _I32, _I32],
    _I32,
    family="sdma_quiet_queue",
)
# ccoSdmaKickQueue on one (peer, queueId): ring its last doorbell again, no wait.
_add(
    "sdma_kick_queue",
    "cco_sdma_kick_queue",
    [_U64, _I32, _I32],
    _I32,
    family="sdma_kick_queue",
)
# ccoSdma::putPtr / getPtr; the last argument is SdmaFlags.
for _op in ("put", "get"):
    for _tag in COOP_TAGS:
        _add(
            f"sdma_{_op}_ptr_{_tag}",
            f"cco_sdma_{_op}_ptr__{_tag}",
            [_U64, _I32, _U64, _U64, _U64, _I32, _I32],
            _I32,
            family=f"sdma_{_op}_ptr",
            tag=_tag,
        )
# ccoSdma::put2dPtr / get2dPtr: (devComm, peer, dst, dstPitch, src, srcPitch,
# widthBytes, height, qid, flags). flags is SdmaFlags without SIGNAL_PER_COPY
# and SAME_QUEUE.
for _op in ("put", "get"):
    for _tag in COOP_TAGS:
        _add(
            f"sdma_{_op}2d_ptr_{_tag}",
            f"cco_sdma_{_op}2d_ptr__{_tag}",
            [_U64, _I32, _U64, _I32, _U64, _I32, _I32, _I32, _I32, _I32],
            _I32,
            family=f"sdma_{_op}2d_ptr",
            tag=_tag,
        )
_add(
    "sdma_wait_signal",
    "cco_sdma_wait_signal",
    [_U64, _I32, _I32, _U64],
    _I32,
    family="sdma_wait_signal",
)
# Older spelling of sdma_put_ptr_thread with SdmaFlags.REMOTE_SIGNAL.
_add(
    "sdma_put_ptr_rsig_thread",
    "cco_sdma_put_ptr_rsig__thread",
    [_U64, _I32, _U64, _U64, _U64, _I32],
    _I32,
    family="sdma_put_ptr_rsig",
    tag="thread",
)
_add(
    "sdma_signal_slot",
    "cco_sdma_signal_slot",
    [_U64, _I32, _I32],
    _U64,
    pure=True,
    family="sdma_signal_slot",
)

# Engine-side wait and broadcast. `flags` is the SdmaFlags subset the C++ call
# takes: AGGREGATE for the waits; AGGREGATE | LOCAL_SIGNAL | REMOTE_SIGNAL for
# the broadcast. value / mask / expected are 32-bit quantities in a uint64.
for _tag in COOP_TAGS:
    # (devComm, peer, qid, win, off, value, cmp, mask, flags)
    _add(
        f"sdma_post_wait_mem_{_tag}",
        f"cco_sdma_post_wait_mem__{_tag}",
        [_U64, _I32, _I32, _U64, _U64, _U64, _I32, _U64, _I32],
        _I32,
        family="sdma_post_wait_mem",
        tag=_tag,
    )
    # (devComm, peer, qid, srcLsaRank, sigQid, expected, flags)
    _add(
        f"sdma_post_wait_signal_{_tag}",
        f"cco_sdma_post_wait_signal__{_tag}",
        [_U64, _I32, _I32, _I32, _I32, _U64, _I32],
        _I32,
        family="sdma_post_wait_signal",
        tag=_tag,
    )
    # (devComm, peer, dstWin, dstOff, peer2, dstWin2, dstOff2, srcWin, srcOff,
    #  nbytes, qid, flags)
    _add(
        f"sdma_put_broadcast_{_tag}",
        f"cco_sdma_put_broadcast__{_tag}",
        [_U64, _I32, _U64, _U64, _I32, _U64, _U64, _U64, _U64, _U64, _I32, _I32],
        _I32,
        family="sdma_put_broadcast",
        tag=_tag,
    )
# ccoSdma::postWaitMemPutPtr: wait + copy + signals in one reservation, one
# doorbell. (devComm, peer, qid, win, off, value, cmp, mask, dst, src, nbytes, flags)
_add(
    "sdma_post_wait_mem_put_ptr_thread",
    "cco_sdma_post_wait_mem_put_ptr__thread",
    [_U64, _I32, _I32, _U64, _U64, _U64, _I32, _U64, _U64, _U64, _U64, _I32],
    _I32,
    family="sdma_post_wait_mem_put_ptr",
    tag="thread",
)

# GDA data path. Every op that takes a peer ends in a GdaFlags word.
# The signal arguments of put / put_value / signal, by signal tag: (sigId,
# sigVal), or for wadd (sigWin, sigOff, sigVal).
GDA_SIGNAL_ARGS = {
    "none": [_I32, _U64],
    "inc": [_I32, _U64],
    "add": [_I32, _U64],
    "wadd": [_U64, _U64, _U64],
}
# (devComm, ctx, peer, dstWin, dstOff, srcWin, srcOff, nbytes, <signal>, flags)
_gda_put_head = [_U64, _I32, _I32, _U64, _U64, _U64, _U64, _U64]
# (devComm, ctx, peer, dstWin, dstOff, value, <signal>, flags)
_gda_put_value_head = [_U64, _I32, _I32, _U64, _U64, _U64]
# (devComm, ctx, peer, remoteWin, remoteOff, localWin, localOff, nbytes, flags)
_gda_get_args = [_U64, _I32, _I32, _U64, _U64, _U64, _U64, _U64, _I32]

# One symbol per doorbell mode; the friendly name ends in _deferred /
# _caller_ordered like the symbol does in __deferred / __caller_ordered.
for _db in GDA_DOORBELL_TAGS:
    for _tc in GDA_DATA_TAGS:
        for _sig in GDA_SIGNAL_TAGS:
            _tag = f"{_tc}__{_sig}{_db}"
            _add(
                f"gda_put_{_tc}_{_sig}{_db[1:]}",
                f"cco_gda_put__{_tag}",
                _gda_put_head + GDA_SIGNAL_ARGS[_sig] + [_I32],
                _I32,
                family="gda_put",
                tag=_tag,
            )
            _add(
                f"gda_put_value_{_tc}_{_sig}{_db[1:]}",
                f"cco_gda_put_value__{_tag}",
                _gda_put_value_head + GDA_SIGNAL_ARGS[_sig] + [_I32],
                _I32,
                family="gda_put_value",
                tag=_tag,
            )
        _add(
            f"gda_get_{_tc}{_db[1:]}",
            f"cco_gda_get__{_tc}{_db}",
            _gda_get_args,
            _I32,
            family="gda_get",
            tag=f"{_tc}{_db}",
        )

for _coop in COOP_TAGS:
    # (devComm, ctx, peer, <signal>, flags); a signal has no "none".
    for _sig in GDA_SIGNAL_TAGS[1:]:
        _tag = f"{_coop}__{_sig}"
        _add(
            f"gda_signal_{_coop}_{_sig}",
            f"cco_gda_signal__{_tag}",
            [_U64, _I32, _I32] + GDA_SIGNAL_ARGS[_sig] + [_I32],
            _I32,
            family="gda_signal",
            tag=_tag,
        )
    _add(
        f"gda_wait_signal_{_coop}",
        f"cco_gda_wait_signal__{_coop}",
        [_U64, _I32, _I32, _U64, _I32],
        _I32,
        family="gda_wait_signal",
        tag=_coop,
    )

_add(
    "gda_read_signal",
    "cco_gda_read_signal",
    [_U64, _I32, _I32, _I32],
    _U64,
    family="gda_read_signal",
)
_add(
    "gda_reset_signal",
    "cco_gda_reset_signal",
    [_U64, _I32, _I32],
    _I32,
    family="gda_reset_signal",
)

# GDA counters: local slots, bumped by gda_counter once the context has drained.
# (devComm, ctx, counterId, bits) -> value
_add(
    "gda_read_counter",
    "cco_gda_read_counter",
    [_U64, _I32, _I32, _I32],
    _U64,
    family="gda_read_counter",
)
_add(
    "gda_reset_counter",
    "cco_gda_reset_counter",
    [_U64, _I32, _I32],
    _I32,
    family="gda_reset_counter",
)
for _coop in COOP_TAGS:
    # (devComm, ctx, counterId, least, bits)
    _add(
        f"gda_wait_counter_{_coop}",
        f"cco_gda_wait_counter__{_coop}",
        [_U64, _I32, _I32, _U64, _I32],
        _I32,
        family="gda_wait_counter",
        tag=_coop,
    )

# The DevComm's GDA team: my index, its size, and a peer of it as a world rank.
for _field in ("rank", "n_ranks"):
    _add(
        f"gda_{_field}",
        f"cco_gda_{_field}",
        [_U64],
        _I32,
        pure=True,
        family="gda_team",
    )
# (devComm, peer, flags) -> world rank
_add(
    "gda_world_peer",
    "cco_gda_world_peer",
    [_U64, _I32, _I32],
    _I32,
    pure=True,
    family="gda_team",
)

for _db in GDA_FLUSH_DOORBELL_TAGS:
    for _coop in ("warp", "block"):
        _add(
            f"gda_flush_{_coop}{_db[1:]}",
            f"cco_gda_flush__{_coop}{_db}",
            [_U64, _I32],
            _I32,
            family="gda_flush",
            tag=f"{_coop}{_db}",
        )
        _add(
            f"gda_flush_peer_{_coop}{_db[1:]}",
            f"cco_gda_flush_peer__{_coop}{_db}",
            [_U64, _I32, _I32, _I32],
            _I32,
            family="gda_flush_peer",
            tag=f"{_coop}{_db}",
        )
        # (devComm, ctx, counterId)
        _add(
            f"gda_counter_{_coop}{_db[1:]}",
            f"cco_gda_counter__{_coop}{_db}",
            [_U64, _I32, _I32],
            _I32,
            family="gda_counter",
            tag=f"{_coop}{_db}",
        )
    # (devComm, ctx, peer, flags) -> request, for gda_wait_<coop>
    for _coop in COOP_TAGS:
        _add(
            f"gda_flush_async_{_coop}{_db[1:]}",
            f"cco_gda_flush_async__{_coop}{_db}",
            [_U64, _I32, _I32, _I32],
            _U64,
            family="gda_flush_async",
            tag=f"{_coop}{_db}",
        )

for _coop in COOP_TAGS:
    # (devComm, ctx, request) -> 0
    _add(
        f"gda_wait_{_coop}",
        f"cco_gda_wait__{_coop}",
        [_U64, _I32, _U64],
        _I32,
        family="gda_wait",
        tag=_coop,
    )

CCO_DEVICE_FUNCTIONS_BY_SYMBOL = {
    meta["symbol"]: (name, meta) for name, meta in CCO_DEVICE_FUNCTIONS.items()
}

__all__ = [
    "CCO_DEVICE_FUNCTIONS",
    "CCO_DEVICE_FUNCTIONS_BY_SYMBOL",
    "FUSION_ABI_VERSION",
    "SEGMENT_FIELDS",
    "CoopScope",
    "SignalOp",
    "ThreadMode",
    "Team",
    "GdaDoorbell",
    "GDA_DOORBELL_TAG",
    "GDA_FLUSH_DOORBELL_TAG",
    "gda_doorbell_tag",
    "GdaFlags",
    "gda_flags",
    "SdmaOptFlags",
    "SdmaFlags",
    "SdmaCmp",
    "sdma_flags",
    "sdma_signals",
    "SIGNAL_TAG",
    "COOP_TAG",
    "DATA_PATH_TAG",
    "GDA_DATA_TAGS",
    "GDA_SIGNAL_TAGS",
    "GDA_SIGNAL_ARGS",
    "COOP_TAGS",
    "GDA_DOORBELL_TAGS",
    "GDA_FLUSH_DOORBELL_TAGS",
]
