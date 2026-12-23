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
"""The expert rows' way back: the return window and the combine, the big-path kernel's last phase.

GEMM2 writes its rows to a local send buffer ``S`` grouped by the rank their token came from, exact counts, packed::

    S = [ rank 0: rows... | rank 1: rows... | ... ]

Within a rank's run rows are in expert order, so a prefix of every run is finished as soon as the first experts are, and
the run leaves in packets while GEMM2 computes (``gemm2_return``). One cco window holds all of it, at the same offsets on
every rank (:class:`ReturnLayout`)::

    [ S | R | inv | flags | done | counter | end cells | prog | word sources ]

- **Landing rows.** A row's landing row counts from the start of ``S``: ``S`` is ``[0, send_rows)``, ``R``, the peers'
  rows, ``[send_rows, send_rows + recv_rows)``. A rank's own run never travels: it is read from ``S``. ``R`` holds what one
  rank gets back, at most ``max_tok * topk`` rows. ``S`` holds what one rank sends, which skewed routing can make several
  times the even share; a row past its end is stored straight into the token rank's ``comb_inp[slot]`` (behind the window's
  regions).
- **inv.** ``inv[slot]`` (slot = token * topk + k) is the landing row of that slot's row with its source rank above
  (``INV_SRC_SHIFT``), or a negative mark (-1: no row). The sender writes it, so no index travels with the rows; the combine
  resets it to -1 once read.
- **Call number.** ``counter``, advanced by the combine only. ``flags[src]`` = n: ``src`` has stored every inv entry of
  call n. ``done[dst]`` = n: ``dst`` has read call n, so a sender may overwrite that peer's ``R`` and ``inv``.
- **Progress words.** Behind every so many rows of a run its sender puts the landing row reached, short of each queue's last
  lag packets, into ``prog[q * npes + sender]`` for each queue ``q`` it uses, the call number's low two bits on top. A
  sender on one queue marks its words ``PROG_ONE``; otherwise a row has landed when its landing row is below both words.
- **Completion packets.** A queue's last packet has a row packet's size and ends with the call number. It follows lag
  repeats of the queue's last row packet, so once it is in, every row of that queue has landed: part of a copy can land
  after copies posted behind it, and the lag keeps ``dispatch.READY_MARGIN`` bytes between them.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import T

from ._vendor import comm_ops
from ._vendor.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from ._vendor.mxfp4_gemm_common import lds_typed_ptr
from ._vendor.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor
from .device import (
    BAR_STRIDE,
    FROM_MEMORY,
    align,
    memrealtime,
    uniform_i32,
    uniform_i64,
)

#: the return's queues a peer (0 the link's even SDMA engine, 1 its odd one) and the most rows a return packet holds
RET_QUEUES = 2
RET_PKT_ROWS = 4
#: the fewest rows of a run between two progress words (the word source cells are sized for it)
RET_PROG_ROWS = 32
#: a progress word of a sender on one queue: that word alone bounds its rows
PROG_ONE = 1 << 29
#: an inv entry's source rank sits above its landing row
INV_SRC_SHIFT = 24
INV_ROW_MASK = (1 << INV_SRC_SHIFT) - 1
#: ``inv`` of a slot whose row is in this rank's ``comb_inp``
INV_P2P = -2
#: ``inv`` of a slot whose row was added to another row of its token (merged return rows): nothing lands for it
INV_MERGED = -3

#: threads of a combine block (two a workgroup), blocks of a group of the blocks-done count
BLOCK = 256
FIN_GROUP = 32
WAVE = 64
#: the window's regions start on cache lines
_LINE = 128


@dataclass(frozen=True)
class ReturnLayout:
    """Byte offsets inside the return window; the same on every rank."""

    npes: int
    send_rows: int
    recv_rows: int
    row_bytes: int
    slot_cap: int

    @property
    def off_r(self):
        return self.send_rows * self.row_bytes

    @property
    def off_inv(self):
        return self.off_r + self.recv_rows * self.row_bytes

    @property
    def off_flags(self):
        return self.off_inv + align(self.slot_cap * 4, _LINE)

    @property
    def off_done(self):
        return self.off_flags + align(self.npes * 4, _LINE)

    @property
    def off_counter(self):
        return self.off_done + align(self.npes * 4, _LINE)

    @property
    def off_end(self):
        """The completion packets: a landing cell per (queue, source), then my copy per (queue, peer). The call number is
        a cell's last dword, so a packet of any size up to ``RET_PKT_ROWS`` rows ends on it.
        """
        return self.off_counter + _LINE

    @property
    def end_cell(self):
        return align(RET_PKT_ROWS * self.row_bytes, _LINE)

    def end_word(self):
        """(offset, stride) of the call numbers, by ``queue * npes + source``."""
        return self.off_end + self.end_cell - 4, self.end_cell

    @property
    def off_prog(self):
        """``prog[q * npes + src]``: the landing row up to which ``src``'s run has landed, as of the last progress
        word on queue ``q``; 0 until the call's first word."""
        return self.off_end + 2 * RET_QUEUES * self.npes * self.end_cell

    @property
    def off_wsrc(self):
        """The progress words' source cells, ``wsrc_cells`` per (peer, queue): one per word of a call."""
        return self.off_prog + align(RET_QUEUES * self.npes * 4, _LINE)

    @property
    def wsrc_cells(self):
        return self.recv_rows // RET_PROG_ROWS + 1

    @property
    def total_bytes(self):
        return self.off_wsrc + self.npes * RET_QUEUES * self.wsrc_cells * 4

    def check(self):
        # the combine addresses S and R through one 32-bit buffer-resource offset
        if self.off_inv >= 1 << 32:
            raise ValueError("S+R exceed the 4 GiB buffer-resource range")
        if self.send_rows + self.recv_rows > INV_ROW_MASK or self.npes > 64:
            raise ValueError(
                "an inv entry holds a landing row below 2**24 and a source rank below 64"
            )


def fin_words(blocks: int) -> int:
    """int32 words of the blocks-done counters (``arg_fin``): the top one, then one a group of blocks, each on its own
    cache line."""
    return (1 + -(-blocks // FIN_GROUP)) * BAR_STRIDE


def _inv_row(x):
    """The landing row of an inv entry (its source rank masked off); the negative marks as they are."""
    return (x >= fx.Int32(0)).select(x & fx.Int32(INV_ROW_MASK), x)


class _Rows:
    """The return rows as the combine reads them: a token's rows summed in f32 in slot order and stored in bf16. A thread
    works on units of 8 values. Methods run inside the kernel body.

    ``sent``, ``direct``: ``S`` (``R`` behind it) and ``comb_inp``, as (32-bit words, with fp8 rows their scale bytes).
    """

    def __init__(self, sent, out, comb_inp, *, hidden, topk, row_bytes, b16, shared_out, loads_first):  # fmt: skip
        self.topk, self.hidden, self.row_bytes = topk, hidden, row_bytes
        self.b16, self.loads_first = b16, loads_first
        self.units = hidden // 8
        self.words = 4 if b16 else 2  # of a unit
        self.sent, self.direct = self._view(sent), self._view(comb_inp)
        self.out = ptr_buf_tensor(out, fx.BFloat16, unit_elems=8)
        self.shared = (
            ptr_buf_tensor(out, fx.Int32, unit_elems=4) if shared_out else None
        )

    def _view(self, addr):
        base = uniform_i64(addr)
        rows = ptr_buf_tensor(base, fx.Int32, unit_elems=self.words)
        return rows, None if self.b16 else ptr_buf_tensor(base, fx.Int8)

    def _unit(self, view, row, u, cm=0):
        """Unit ``u`` of row ``row`` of ``view``: its words, and with fp8 rows the scale byte of its 32 values."""
        rows, scales = view
        row0 = row * fx.Int32(self.row_bytes)
        at = row * fx.Int32(self.units) + u
        if not self.b16:
            at = (row0 + u * fx.Int32(8)) // fx.Int32(8)
        words = fx.Vector(
            buf_copy_load(rows, at, fx.Int32, unit_elems=self.words, cache_modifier=cm)
        )
        if self.b16:
            return words, None
        at = row0 + fx.Int32(self.hidden) + u // fx.Int32(4)
        return words, buf_copy_load(scales, at, fx.Int8, cache_modifier=cm)

    def _f32(self, words, scale, use):
        """The 8 values of a unit in f32, zeros unless ``use``: the row read in place of a missing one may hold NaNs."""
        words = [use.select(words[i], fx.Int32(0)) for i in range(self.words)]
        if self.b16:
            words = fx.Vector.from_elements(words, fx.Int32)
            return words.bitcast(fx.BFloat16).to(fx.Float32)
        v2f32 = T.vec(2, T.f32)
        parts = []
        for word in words:
            lo = cvt_pk_f32_fp8(res=v2f32, src=word, word_sel=False)
            hi = cvt_pk_f32_fp8(res=v2f32, src=word, word_sel=True)
            parts.append(fx.Vector(lo.shuffle(hi, [0, 1, 2, 3])))
        vals = fx.Vector(parts[0].shuffle(parts[1], list(range(8))))
        # an e8m0 scale is an f32's exponent
        scale = fx.Uint8(scale).to(fx.Uint32).bitcast(fx.Int32) << fx.Int32(23)
        return vals * use.select(scale.bitcast(fx.Float32), fx.Float32(0.0))

    def load(self, sl, u, cm=0):
        """Unit ``u`` of a token's rows in ``sent``, by slot, and whether the slot has one (``sl``: their landing rows)."""
        per = []
        for k in range(self.topk):
            ok = sl[k] >= fx.Int32(0)
            row = ok.select(sl[k], fx.Int32(0))
            per.append((*self._unit(self.sent, row, u, cm), ok))
        return per

    def sum(self, per, tok, u, direct=None):
        """The f32 sum of a token's rows (``per``: :meth:`load`'s); with ``direct``, those slots' rows come from
        ``comb_inp``."""
        acc = fx.Vector.filled(8, 0.0, fx.Float32)
        for k in range(self.topk):
            words, scale, ok = per[k]
            if direct is not None:
                d = direct[k]
                slot = d.select(tok * fx.Int32(self.topk) + fx.Int32(k), fx.Int32(0))
                other, other_scale = self._unit(self.direct, slot, u)
                words = [d.select(other[i], words[i]) for i in range(self.words)]
                scale = None if self.b16 else d.select(other_scale, scale)
                ok = ok | d
            acc = acc + self._f32(words, scale, ok)
        return acc

    def store(self, tok, u, acc):
        """Unit ``u`` of the token's output row: the routed sum in bf16, plus the shared expert's row already there."""
        at = tok * fx.Int32(self.units) + u
        row = acc.to(fx.BFloat16)
        if self.shared is not None:
            words = fx.Vector(buf_copy_load(self.shared, at, fx.Int32, unit_elems=4))
            shared = words.bitcast(fx.BFloat16).to(fx.Float32)
            row = (row.to(fx.Float32) + shared).to(fx.BFloat16)
        buf_copy_store(self.out, at, row, fx.BFloat16, unit_elems=8)

    @comm_ops.traced
    def reduce(self, tok, sl, tid, cm=0):
        """Token ``tok``'s output row from its slots' landing rows, ``BLOCK`` units at a time; ``loads_first``: all its loads
        (cache modifier ``cm``) issued before the first sum."""
        at = [fx.Int32(first) + tid for first in range(0, self.units, BLOCK)]
        inside = [u < fx.Int32(self.units) for u in at]
        loaded = None
        if const_expr(self.loads_first):
            loaded = [
                self.load(sl, i.select(u, fx.Int32(0)), cm) for u, i in zip(at, inside)
            ]
        direct = [sl[k] == fx.Int32(INV_P2P) for k in range(self.topk)]
        any_direct = direct[0]
        for k in range_constexpr(1, self.topk):
            any_direct = any_direct | direct[k]
        for c in range_constexpr(len(at)):
            u = at[c]
            if inside[c]:
                per = loaded[c] if self.loads_first else self.load(sl, u)
                if any_direct:
                    self.store(tok, u, self.sum(per, tok, u, direct))
                else:
                    self.store(tok, u, self.sum(per, tok, u))


def _reduce(rows, *args):
    """``rows.reduce``, called inside the kernel's dynamic ifs and loops: FlyDSL carries the base object of a method call made
    there as state."""
    rows.reduce(*args)


def call_number(w, rank, layout: ReturnLayout):
    """This call's number, from ``counter`` of the return window ``w``: the combine advances it behind every reader."""
    counter = fx.Int64(w.lsa_ptr(rank, layout.off_counter))
    counter = create_buffer_resource_from_addr(uniform_i64(counter))
    return fx.Int32(buffer_load(counter, 0, vec_width=1, dtype=T.i32)) + fx.Int32(1)


def build_combine(*, layout: ReturnLayout, rank: int, hidden: int, topk: int, blocks: int, b16: bool,
                  active_only: bool, slots_once: bool, early: bool, shared_out: bool):  # fmt: skip
    """The combine as a phase of the big-path kernel (``fused``: ``blocks`` blocks of 256 threads, two a workgroup, after
    every workgroup's GEMM2 rows are in ``S``). Returns ``phase``, traced code to call with the kernel's
    arguments, a peeked ``storage`` as ``lds`` and the block as ``tid`` / ``bid``, and ``storage`` (its LDS struct, or None).

    A. wait for every peer's flag and completion packets of this call, one acquire a workgroup;
    B. ``out[t] = sum_k row[inv[t * topk + k]]`` in f32 in slot order, rounded once to bf16, one token a block in turn;
    C. the last block to finish advances ``counter`` and publishes ``done`` to every peer.

    ``b16``: bf16 rows, else fp8 1x32. ``shared_out``: the output already holds the shared expert's bf16 rows; it gets
    ``bf16(f32(bf16(routed)) + f32(shared))``.

    ``slots_once``: a block loads its inv slots once (at most ``2 * WAVE``: lane j holds slot j) and resets them in one batch
    behind its last token, written through, so no block needs a release; without ``active_only`` every load of a token is
    issued before its first sum. Else it loads and resets them token by token.

    ``active_only``: calls with fewer tokens than blocks: only the blocks that own a token (block 0 at least) wait and
    count; the counters go back to zero, because the number of active blocks varies by call.

    ``early`` (``slots_once``, topk >= 4, uncached windows): before A, each wave sums the block's tokens whose rows have all
    landed, as they land, by the senders' progress words, until every completion packet is in; A (the flags only) and B then
    run only in a workgroup with a token left (rows in ``comb_inp``, ``-1`` ids, inv entries not in yet).

    Block 0 zeroes the progress words once every completion packet is in."""
    import mori.cco.device.flydsl as cco

    npes = layout.npes
    assert hidden % 32 == 0 and layout.row_bytes == (
        2 * hidden if b16 else hidden + hidden // 32
    )
    assert not early or (slots_once and not active_only and 2 * WAVE // topk <= 32)
    end0, end_stride = layout.end_word()
    # the progress cells, one per (queue, source); bit 31 of a cell: its queue's completion packet is in
    cells = RET_QUEUES * npes
    all_landed = -(1 << 31) | INV_ROW_MASK
    # LDS words: the cells, the poll time, a vote a wave
    polled_at, votes = cells, cells + 1
    assert votes + 2 * BLOCK // WAVE <= WAVE
    poll = 50  # 100 MHz ticks between two polls of the progress words by one workgroup

    @fx.struct
    class Storage:
        words: fx.Array[fx.Int32, WAVE, 16]

    @comm_ops.traced
    def phase(
        *, lds, tid, bid, win, arg_inv, arg_out, arg_comb_inp, arg_fin, i32_tokens
    ):
        tid, bid, tokens = fx.Int32(tid), fx.Int32(bid), fx.Int32(i32_tokens)
        lane, wave = tid % fx.Int32(WAVE), tid // fx.Int32(WAVE)
        w = cco.Window(win)
        call = call_number(w, rank, layout)
        # this rank's window
        mine = fx.Int64(w.lsa_ptr(rank, 0))
        ends, progress = mine + fx.Int64(end0), mine + fx.Int64(layout.off_prog)
        rows = _Rows(mine, arg_out, arg_comb_inp, hidden=hidden, topk=topk, row_bytes=layout.row_bytes, b16=b16,
                     shared_out=shared_out, loads_first=slots_once and not active_only)  # fmt: skip
        # blocks [0, n_active) own a token (tokens are strided over the blocks)
        n_active = (tokens < fx.Int32(blocks)).select(tokens, fx.Int32(blocks))
        n_active = (n_active < fx.Int32(1)).select(fx.Int32(1), n_active)
        # the block's tokens and slots
        n_tok = (tokens - bid + fx.Int32(blocks - 1)) // fx.Int32(blocks)
        n_tok = (n_tok > fx.Int32(0)).select(n_tok, fx.Int32(0))
        n_slots = n_tok * fx.Int32(topk)

        def active(cond):
            """``cond``, in the blocks that wait and count."""
            return cond & (bid < n_active) if active_only else cond

        def zero_progress():
            """Block 0, once every completion packet, so every progress word, is in: for the next call."""
            if (bid == fx.Int32(0)) & (tid < fx.Int32(cells)):
                comm_ops.store_i32_global_system_monotonic(
                    progress + fx.Int64(tid) * fx.Int64(4), fx.Int32(0)
                )

        # --- ``slots_once``: slot j of the block's tokens in lane j % 64 of slots[j // 64]
        inv = create_buffer_resource_from_addr(uniform_i64(arg_inv))

        def slot_at(j):
            """The index in ``inv`` of the block's slot ``j``."""
            i = j // fx.Int32(topk)
            return (bid + i * fx.Int32(blocks)) * fx.Int32(topk) + (
                j - i * fx.Int32(topk)
            )

        def load_slot(j, cm=0):
            return fx.Int32(
                buffer_load(
                    inv, slot_at(j), vec_width=1, dtype=T.i32, cache_modifier=cm
                )
            )

        def token_slots(i, slots):
            """The landing rows of the slots of the block's token ``i``."""
            sl = []
            for k in range_constexpr(topk):
                j = i * fx.Int32(topk) + fx.Int32(k)
                lo = fx.Int32(rocdl.readlane(T.i32, slots[0], j & fx.Int32(WAVE - 1)))
                hi = fx.Int32(rocdl.readlane(T.i32, slots[1], j & fx.Int32(WAVE - 1)))
                sl.append(_inv_row((j < fx.Int32(WAVE)).select(lo, hi)))
            return sl

        def sum_as_they_land():
            """``early``. Returns the tokens this wave has summed, a bit each, and whether a wave of the workgroup has one
            left."""
            box = lds_typed_ptr(fx.Int32(fx.ptrtoint(lds.words.ptr)), T.i32)
            is_cell = lane < fx.Int32(cells)
            word_at = progress + fx.Int64(lane) * fx.Int64(4)
            end_at = ends + fx.Int64(lane) * fx.Int64(end_stride)

            def clock():
                return fx.Int32(memrealtime() & fx.Int64(0xFFFFFFFF))

            def is_in(slot, j, reached):
                """The row of slot ``j`` is in: in S, or below what its source has reached (lane s of ``reached``), or merged
                into another slot's; a slot past the block's counts as in."""
                has_row = slot >= fx.Int32(0)
                x = has_row.select(slot, fx.Int32(0))
                row = x & fx.Int32(INV_ROW_MASK)
                source = x.shrui(fx.Int32(INV_SRC_SHIFT))
                upto = fx.Int32(rocdl.ds_bpermute(T.i32, source * fx.Int32(4), reached))
                landed = (row < fx.Int32(layout.send_rows)) | (row < upto)
                return (
                    (j >= n_slots) | (slot == fx.Int32(INV_MERGED)) | (has_row & landed)
                )

            started = clock()
            if is_cell:
                box[lane] = fx.Int32(0)
            if lane == fx.Int32(0):
                box[fx.Int32(polled_at)] = started - fx.Int32(poll)
            j1 = lane + fx.Int32(WAVE)
            slots0, slots1 = fx.Int32(-1), fx.Int32(-1)
            summed, all_in = fx.Int32(0), fx.Int32(0)
            while all_in == fx.Int32(0):
                now = clock()
                since = uniform_i32(now - fx.Int32(box[fx.Int32(polled_at)]))
                c = fx.Int32(0)
                if (since >= fx.Int32(poll)) | (since < fx.Int32(0)):
                    if lane == fx.Int32(0):
                        box[fx.Int32(polled_at)] = now
                    if is_cell:
                        c = fx.Int32(comm_ops.load_i32_global_system(word_at))
                        end = fx.Int32(comm_ops.load_i32_global_system(end_at))
                        # a word of this call: the call number's low two bits on top
                        ours = (c.shrui(fx.Int32(30)) & fx.Int32(3)) == (
                            call & fx.Int32(3)
                        )
                        c = ours.select(c & fx.Int32((1 << 30) - 1), fx.Int32(0))
                        c = ((end - call) >= fx.Int32(0)).select(
                            fx.Int32(all_landed) | (c & fx.Int32(PROG_ONE)), c
                        )
                        box[lane] = c
                else:
                    if is_cell:
                        c = fx.Int32(box[lane])
                # lane s < npes: the landing row source s's rows have reached, whether a queue of its is still open
                reached = c & fx.Int32(INV_ROW_MASK)
                both = (c & fx.Int32(PROG_ONE)) == fx.Int32(0)
                still_open = c >= fx.Int32(0)
                for q in range_constexpr(1, RET_QUEUES):
                    at = (lane + fx.Int32(q * npes)) * fx.Int32(4)
                    c_q = fx.Int32(rocdl.ds_bpermute(T.i32, at, c))
                    row = c_q & fx.Int32(INV_ROW_MASK)
                    reached = ((row < reached) & both).select(row, reached)
                    still_open = still_open | (c_q >= fx.Int32(0))
                waits = (lane < fx.Int32(npes)) & (lane != fx.Int32(rank)) & still_open
                all_in = (fx.Int64(rocdl.ballot(T.i64, waits)) == fx.Int64(0)).select(
                    fx.Int32(1), fx.Int32(0)
                )
                # the block's inv slots not in yet
                if (lane < n_slots) & (slots0 == fx.Int32(-1)):
                    slots0 = load_slot(lane, FROM_MEMORY)
                if (j1 < n_slots) & (slots1 == fx.Int32(-1)):
                    slots1 = load_slot(j1, FROM_MEMORY)
                in0 = fx.Int64(rocdl.ballot(T.i64, is_in(slots0, lane, reached)))
                in1 = fx.Int64(rocdl.ballot(T.i64, is_in(slots1, j1, reached)))
                got = fx.Int32(0)
                for i in range(fx.Int32(0), n_tok, fx.Int32(1)):
                    # the token's slots are the bits [i * topk, i * topk + topk) of in1:in0
                    j = i * fx.Int32(topk)
                    low = j < fx.Int32(WAVE)
                    a0 = fx.Int64(low.select(j, fx.Int32(0)))
                    a1 = fx.Int64(low.select(fx.Int32(0), j - fx.Int32(WAVE)))
                    bits = low.select(
                        in0.shrui(a0)
                        | ((in1 << (fx.Int64(WAVE - 1) - a0)) << fx.Int64(1)),
                        in1.shrui(a1),
                    )
                    every = fx.Int64((1 << topk) - 1)
                    if ((bits & every) == every) & (
                        ((summed >> i) & fx.Int32(1)) == fx.Int32(0)
                    ):
                        sl = token_slots(i, (slots0, slots1))
                        _reduce(rows, bid + i * fx.Int32(blocks), sl, tid, FROM_MEMORY)
                        summed = summed | (fx.Int32(1) << i)
                        got = fx.Int32(1)
                if got == fx.Int32(0):
                    rocdl.s_sleep(4)
            zero_progress()
            # in 64 bits: up to 32 tokens
            every = fx.Int32((fx.Int64(1) << fx.Int64(n_tok)) - fx.Int64(1))
            if lane == fx.Int32(0):
                vote = bid % fx.Int32(2) * fx.Int32(BLOCK // WAVE) + wave
                box[fx.Int32(votes) + vote] = (summed != every).select(
                    fx.Int32(1), fx.Int32(0)
                )
            fx.barrier()
            left = fx.Int32(0)
            for v in range_constexpr(2 * BLOCK // WAVE):
                left = left | fx.Int32(box[fx.Int32(votes + v)])
            return summed, uniform_i32(left)

        def wait_and_sum(summed):
            """A and B. ``early``: but for the block's tokens ``summed``."""
            if active(tid < fx.Int32(npes)):
                if tid != fx.Int32(rank):
                    # the flag follows every inv entry; the completion packets cover the rows
                    flags = mine + fx.Int64(layout.off_flags)
                    comm_ops.spin_until_ge_i32_system(
                        flags + fx.Int64(tid) * fx.Int64(4), call
                    )
                    if const_expr(not early):
                        for q in range_constexpr(RET_QUEUES):
                            at = fx.Int64(tid + fx.Int32(q * npes)) * fx.Int64(
                                end_stride
                            )
                            comm_ops.spin_until_ge_i32_system(ends + at, call)
            fx.barrier()
            if const_expr(not early):
                zero_progress()
            # one invalidate for the CU and its L2, not one a poll
            if active((bid % fx.Int32(2) == fx.Int32(0)) & (tid == fx.Int32(0))):
                comm_ops.fence_system_acquire()
                rocdl.s_waitcnt(0)
            fx.barrier()
            if const_expr(slots_once):
                slots = []
                for h in range_constexpr(2):
                    j = lane + fx.Int32(h * WAVE)
                    ok = j < n_slots
                    slots.append(
                        ok.select(load_slot(ok.select(j, fx.Int32(0))), fx.Int32(-1))
                    )
            for i in range(fx.Int32(0), n_tok, fx.Int32(1)):
                tok = bid + i * fx.Int32(blocks)
                if const_expr(slots_once):
                    todo = True
                    if const_expr(early):
                        todo = ((summed >> i) & fx.Int32(1)) == fx.Int32(0)
                    if todo:
                        _reduce(rows, tok, token_slots(i, slots), tid)
                else:
                    first = tok * fx.Int32(topk)
                    sl = []
                    for k in range_constexpr(topk):
                        slot = buffer_load(
                            inv, first + fx.Int32(k), vec_width=1, dtype=T.i32
                        )
                        sl.append(_inv_row(fx.Int32(slot)))
                    _reduce(rows, tok, sl, tid)
                    # every thread has the slots in registers; only then may they be reset
                    fx.barrier()
                    if tid < fx.Int32(topk):
                        buffer_store(fx.Int32(-1), inv, first + tid)

        def count_block():
            """C, thread 0: the blocks are counted in groups, each group on its own cache line, then the groups. Returns
            whether this block is the last one out."""
            n = n_active if active_only else fx.Int32(blocks)
            group = bid // fx.Int32(FIN_GROUP)
            n_groups = (n + fx.Int32(FIN_GROUP - 1)) // fx.Int32(FIN_GROUP)
            size = n - group * fx.Int32(FIN_GROUP)
            size = (size < fx.Int32(FIN_GROUP)).select(size, fx.Int32(FIN_GROUP))
            top = fx.Int64(arg_fin)
            counter = top + fx.Int64(group + fx.Int32(1)) * fx.Int64(BAR_STRIDE * 4)
            old = fx.Int32(comm_ops.atomic_add_agent(counter, fx.Int32(1)))
            last = (old + fx.Int32(1)) % size == fx.Int32(0)
            out = fx.Int32(0)
            if last & (n_groups == fx.Int32(1)):
                out = fx.Int32(1)
            elif last:
                old = fx.Int32(comm_ops.atomic_add_agent(top, fx.Int32(1)))
                out = ((old + fx.Int32(1)) % n_groups == fx.Int32(0)).select(
                    fx.Int32(1), fx.Int32(0)
                )
                if const_expr(active_only):
                    if out != fx.Int32(0):
                        comm_ops.atomic_add_agent(top, fx.Int32(0) - n_groups)
            if const_expr(active_only):
                # every arrival is in: back to zero
                if last:
                    comm_ops.atomic_add_agent(counter, fx.Int32(0) - size)
            return out

        def publish_done(w):
            """C, the last block out: the peers may overwrite what this call has read."""
            # the window's fields, read before the fences: the stores below go out back to back
            at = [None] * npes
            for p in range_constexpr(npes):
                if const_expr(p != rank):
                    at[p] = fx.Int64(w.lsa_ptr(p, layout.off_done)) + fx.Int64(rank * 4)
            comm_ops.fence_agent_acquire()
            comm_ops.store_i32_global_system_monotonic(
                mine + fx.Int64(layout.off_counter), call
            )
            comm_ops.fence_system_release()
            for p in range_constexpr(npes):
                if const_expr(p != rank):
                    comm_ops.store_i32_global_system_monotonic(at[p], call)

        summed, left = fx.Int32(0), fx.Int32(1)
        if const_expr(early):
            summed, left = sum_as_they_land()
        if left != fx.Int32(0):
            wait_and_sum(summed)
        if const_expr(slots_once):
            # written through: no inv line is dirty in L2 when done goes out (the wait below retires them first)
            fx.barrier()
            if tid < n_slots:
                buffer_store(
                    fx.Int32(-1), inv, slot_at(tid), cache_modifier=FROM_MEMORY
                )
        rocdl.s_waitcnt(0)
        fx.barrier()
        if active(tid == fx.Int32(0)):
            if const_expr(not slots_once):
                comm_ops.fence_agent_release()
            if count_block() != fx.Int32(0):
                publish_done(w)

    return SimpleNamespace(phase=phase, storage=Storage if early else None)
