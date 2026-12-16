Communication APIs
==================

MORI's communication layers, each targeting a different use case.

MORI-EP (Expert Parallelism)
-----------------------------

Dispatch and combine kernels for MoE expert parallelism.

**Imports:**

.. code-block:: python

   from mori.ops import (
       EpDispatchCombineConfig,
       EpDispatchCombineOp,
       EpDispatchCombineKernelType,
   )

**Kernel Types:**

.. list-table::
   :header-rows: 1

   * - Type
     - Value
     - Use Case
   * - ``IntraNode``
     - 0
     - Single-node EP via XGMI
   * - ``InterNode``
     - 1
     - Multi-node baseline
   * - ``InterNodeV1``
     - 2
     - Multi-node optimized bandwidth
   * - ``InterNodeV1LL``
     - 3
     - Multi-node low-latency
   * - ``AsyncLL``
     - 4
     - Async low-latency with pipelining
   * - ``IntraNodeLL``
     - 5
     - Single-node low-latency, for small token counts

**EpDispatchCombineOp methods:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Method
     - Description
   * - ``dispatch(input, weights, scales, indices)``
     - Route tokens to expert ranks. Returns (output, weights, scales, indices, recv_count).
   * - ``combine(input, weights, indices)``
     - Combine expert outputs back. Returns (output, weights).
   * - ``dispatch_send() / dispatch_recv()``
     - Split dispatch for overlapping communication with computation.
   * - ``combine_send() / combine_recv()``
     - Split combine for overlapping communication with computation.
   * - ``reset()``
     - Reset internal state between iterations.
   * - ``get_dispatch_src_token_pos()``
     - Get source positions of dispatched tokens (for verification).
   * - ``get_registered_combine_input_buffer(dtype)``
     - Get pre-registered zero-copy combine buffer.

See :doc:`MORI-EP Guide <../MORI-EP-GUIDE>` for full API reference.

AsyncLL v2 SDMA overlap
~~~~~~~~~~~~~~~~~~~~~~~

The HIP backend of ``mori.ops.dispatch_combine_v2`` supports
``async_ll=True, async_ll_transport="sdma"``. Run independent computation
between ``dispatch_send()`` and ``dispatch_recv()``, and between
``combine_send()`` and ``combine_recv()``. Receive data and counts are ready
after the corresponding receive phase completes on the stream.

SDMA queues are shared per GPU pair by all ops in a process. When two ops
interleave on one stream (single-stream two-batch overlap), set
``async_ll_own_sdma_queue=True`` on both so a receive does not wait for the
other op's send. When the ops run on separate streams the option is not a
clear win: a two-op microbenchmark gets slower, while DeepSeek-V4 prefill with
two-stream two-batch overlap got faster. It is off by default; measure your
workload before turning it on there. Only the ``"sdma"`` transport uses it.

On a single gfx950 or gfx1250 node, the send phase now posts each payload followed by
its ready notification on the same SDMA queue. The receive phase still waits
for outgoing copies before the source buffers can be reused. Zero-token peers
also exchange notifications. The redundant dispatch receive-count reset is
omitted because the receive copy writes the total, including zero.

These options are read once when an op is constructed:

.. list-table::
   :header-rows: 1

   * - Environment variable
     - Default and effect
   * - ``MORI_ASYNCLL_EARLY_NOTIFY``
     - ``1`` on single-node gfx950 and gfx1250 SDMA; ``0`` elsewhere. Posts
       notifications in the send phase. Other architectures can opt in with
       ``1``.
   * - ``MORI_ASYNCLL_SKIP_RESET``
     - No longer has an effect. It skipped the host-side ``total_recv`` reset
       before each dispatch; that reset has been removed for every kernel
       family (the dispatch kernels now produce the count themselves), and
       AsyncLL's receive copy always assigned it. Still accepted, so existing
       settings do not fail.
   * - ``MORI_ASYNCLL_FUSED_RECV``
     - ``0``. Set ``1`` to fold receive waits into the copy passes. One wave
       per block waits, then an acquire and block barrier release the copy waves.
   * - ``MORI_ASYNCLL_FUSED_RECV_BLOCKS``
     - ``0``, meaning half the compute units this process may use: the
       device's, or its share under ``HSA_CU_MASK``. Grid ceiling for the
       fused receive copies; ignored unless ``MORI_ASYNCLL_FUSED_RECV=1``.
       The former name, ``MORI_ASYNCLL_FUSED_RECV_CTAS``, is still accepted.
   * - ``MORI_ASYNCLL_DIRECT``
     - Unset: on for an op on gfx950 without a quantized combine (the
       segmented layout directly, the compact one through
       ``MORI_ASYNCLL_COMPACT_RESERVE``), off otherwise. ``1`` turns it on
       (also on gfx942), ``0`` off, which also turns compact reserve off. Direct sources have the copy engines read the tokens where the
       caller left them: dispatch posts each peer's rows from the input, one
       packet per run of adjacent source tokens (and, in the segmented layout,
       one more for the run's scale rows), and combine posts each peer's rows
       from the expert output, so neither send phase gathers them first. The
       dispatch input and scales and the combine input are read until the
       matching ``dispatch_recv`` / ``combine_recv``: do not write them in between,
       and do not pass a tensor this op returns from a receive as the dispatch
       input. The op's arena then leaves out the send staging the engines no
       longer read, about a third of it, so every rank must use the same
       value. Needs early notification; ignored
       without it. ``1`` is refused with a quantized combine (``quant_type``),
       which is packed on the send side. gfx942 and gfx950 only.
   * - ``MORI_ASYNCLL_FUSE_META``
     - ``1``. With direct sources (``MORI_ASYNCLL_DIRECT``) on an op whose
       ``async_ll_recv_layout`` resolves to ``"segmented"``, slot assignment
       also writes the metadata rows, so a segmented round's ``dispatch_send``
       runs two passes instead of three; compact reserve needs it. ``0`` keeps
       the separate metadata pass, and on a compact op also turns compact
       reserve off, which changes the arena, so every rank must use the same
       value. Otherwise ignored without direct sources.
   * - ``MORI_ASYNCLL_COMPACT_RESERVE``
     - Applies to a compact op with early notification (single-node SDMA);
       segmented, LSA and multi-node ops ignore it. Unset: on for such an op on
       gfx950 without a ``quant_type`` unless ``MORI_ASYNCLL_DIRECT`` or
       ``MORI_ASYNCLL_FUSE_META`` is ``0``; ``0`` turns it off; ``1`` requires
       it, and is refused there on another arch, with a ``quant_type``, or with
       either of those set to ``0``. Each source reserves its rows'
       range in every receiver's recv views with one remote atomic per peer,
       and the copy engines place rows, scales and metadata there, so
       ``dispatch_recv`` copies nothing. Direct sources and fused metadata
       come with it. The views keep the compact contract, a dense prefix of
       ``total_recv`` rows located by the reverse map, but sources appear in
       arrival order (each source's rows contiguous, in slot order), and since
       peers write them the views are valid only until this rank's
       ``combine_send``. A combine input inside the recv views (an expert run
       in place on them) is first copied to ``combine_in_view()``; any other
       tensor, or ``combine_in_view()`` itself, is sent in place. The arena
       leaves out the dispatch landing, so every rank must use the same value.
   * - ``MORI_ASYNCLL_SEND_BLOCKS``
     - ``0``, meaning the whole device. Grid ceiling for the send-side copy
       passes: slot assignment and the dispatch and combine gathers (not the
       LSA transport's fused dispatch gather). A positive value is rounded down
       to a multiple of the world size, and up to the world size if smaller; it
       never widens a pass's default grid. With direct sources and
       fused metadata (``MORI_ASYNCLL_FUSE_META``, on by default) in the
       segmented layout, or with compact reserve, it also
       sets the send transfer's blocks per peer,
       ceiling / world size (one when 0), up to the device.
   * - ``MORI_ASYNCLL_RECV_BLOCKS``
     - ``0``, meaning the whole device. Grid ceiling for the receive-side copy
       passes: the dispatch and combine receive copies, in either receive
       layout. Rounded like ``MORI_ASYNCLL_SEND_BLOCKS``. On gfx942 and gfx950
       the segmented ``dispatch_recv``, which copies no tokens, already runs
       on at most two rows per thread of its largest round, world size times
       the largest segment stride (16 blocks of 1024 threads at EP8 and 4096
       tokens per rank); the ceiling only lowers that. With
       ``MORI_ASYNCLL_FUSED_RECV=1`` the lower of this and the fused receive
       ceiling (``MORI_ASYNCLL_FUSED_RECV_BLOCKS``, half the usable compute units
       by default) applies.
   * - ``MORI_ASYNCLL_SEND_BLOCKS_SCHEDULE``,
       ``MORI_ASYNCLL_RECV_BLOCKS_SCHEDULE``
     - Unset: one ceiling per op, from the two variables above. Set to
       ``tokens:blocks`` pairs, for example ``128:64,0:128``, to pick the
       ceiling per call: the first pair with T <= ``tokens`` applies,
       ``tokens`` 0 matches any T, and a T past every bound keeps the single
       ceiling. The send schedule uses the call's token count; the receive
       schedule uses the matching send's token count, or the segment stride
       for a segmented ``dispatch_recv``. ``blocks`` follows the rounding above
       and 0 means no ceiling. All entries share one compiled module.

``MORI_ASYNCLL_EARLY_NOTIFY``, ``MORI_ASYNCLL_SKIP_RESET``,
``MORI_ASYNCLL_FUSED_RECV``, ``MORI_ASYNCLL_DIRECT``,
``MORI_ASYNCLL_FUSE_META`` and ``MORI_ASYNCLL_COMPACT_RESERVE`` accept ``0`` or ``1``; the ``*_BLOCKS`` variables
accept a non-negative integer and the schedules a comma-separated list of
``tokens:blocks`` pairs. Skipping the reset or fusing receive requires
early notification. Set the first three to ``0`` for the legacy sequence.
LSA and multi-node ops retain their existing protocol and ignore the SDMA
options; ``MORI_ASYNCLL_SEND_BLOCKS`` and ``MORI_ASYNCLL_RECV_BLOCKS`` apply to
every AsyncLL op. The resolved notification mode is part of every native Plan's
configuration and generated source, so different ops can coexist without
changing the protocol of an already constructed Plan.

Migrating from earlier releases: on single-node gfx950 SDMA without a
``quant_type``, an AsyncLL op runs direct sources (segmented layout) or compact
reserve (compact layout) by default. Three behaviors a caller may rely on change:

* Compact row order. Sources appear in arrival order, so the row order of the
  compact recv views can differ between runs; each source's rows stay
  contiguous. Locate a row through the reverse map, not by its position.
* Compact recv view lifetime. Peers write the compact recv views (tokens,
  indices, weights, scales, reverse map), so they are valid only until this
  rank's ``combine_send``, not until the next dispatch. Copy what is needed
  later before ``combine_send``.
* Source buffers, in both layouts. The copy engines read the dispatch input
  and scales until ``dispatch_recv``, and the combine input until
  ``combine_recv``, so do not write them in between. The op keeps them alive
  until then.

``MORI_ASYNCLL_COMPACT_RESERVE=0`` restores the earlier compact behavior, and
``MORI_ASYNCLL_DIRECT=0`` restores the earlier source-buffer behavior in both
layouts. Neither is checked at run time.

For two-batch overlap on the fewest compute units on gfx950, either receive
layout works: the segmented one turns on direct sources by default, and the
compact one compact reserve, which runs the same send and combine passes and
keeps the dense compact views (on gfx942 use the segmented layout with
``MORI_ASYNCLL_DIRECT=1``). Add ``MORI_ASYNCLL_FUSED_RECV=1`` when
both micro-batches run on one stream (see below), with schedules such as
``MORI_ASYNCLL_SEND_BLOCKS_SCHEDULE=1024:8,0:32`` and
``MORI_ASYNCLL_RECV_BLOCKS_SCHEDULE=128:64,0:128``. Both send phases then run on
eight blocks, the dispatch receive only marks the unused rows of each segment
on its own small grid (compact reserve: one block, nothing to mark), and the
combine receive, the one phase whose time follows
its block count, is sized by the token count. The send schedule assumes direct
sources: without them the send passes gather the token rows and need the whole
device.

The default targets single-node gfx950 and gfx1250 overlap. On MI355X (gfx950,
EP8, hidden 7168, top-6), early notification beat the legacy sequence at every
token count from 128 to 4096: by 2-5% on one stream and 3-11% with two
overlapping streams. Receive fusion remains opt-in because its additional
benefit depends on the token count and compute window.

Receive fusion is a single-stream optimisation. A fused receive copy waits for
its peers inside every block, so its whole grid stays resident for the wait. When
two micro-batches overlap on two streams (two-batch overlap), that grid can
crowd out the send pass the other stream must run before any peer's wait can
end, and the ranks deadlock. The grid ceiling makes this unlikely but cannot
rule it out: it is sized from the compute units the process may use, not from
those another stream, kernel or process is occupying at the time.

Do not combine receive fusion with micro-batches on two streams, especially
when the device may be shared. On MI355X, two streams gained nothing from
fusion over early notification, so dual-stream callers should use early
notification alone, which is the gfx950 default.

v2 SDMA kernel family
~~~~~~~~~~~~~~~~~~~~~

``v2_sdma=True`` in ``EpDispatchCombineConfig`` moves every byte between ranks
with the SDMA copy engines, so the transfers occupy no compute units. Dispatch is
one launch: one block per peer reserves its rows in the peer's output and posts
them straight from the input, so the receive side copies nothing. Combine is one
launch or two (``MORI_V2_SDMA_COMBINE`` below). The recv views, ``total_recv``,
the routing handle and the combine output, weight fold
(``combine(..., weights=...)``) included, match the v2 intranode kernels; only
the order of the received rows can differ. ``kernel_config()`` reports the family
``"v2_sdma"``, and ``capabilities`` contains ``"v2_sdma"``.

Like ``async_ll``, it is an op-level switch rather than a ``*_kernel`` value,
because it needs host resources of its own: a device communicator with SDMA
queues only (no GDA connections, signals or counters). It does not combine with
``async_ll``.

A dispatch with ``routing=`` replays the routing of the op's last
``dispatch(return_routing=True)`` on every rank, with that dispatch's indices (as
for the v2 kernels): the rows land where that round put them, with no count or
reservation. Only the handle of the op's last fresh dispatch replays; one from an
earlier round, one after a dispatch without ``return_routing`` or after
``reset()``, and one rebuilt with ``from_tensors`` are refused on every rank
alike. As for every kernel, a handle that aliases the op's buffers stays valid
only until the next ``dispatch(return_routing=True)``.

The weight fold is collective: every rank passes ``weights=`` to the same
``combine()``, or none does. ``dispatch()`` needs ``indices`` on every rank (an
empty ``[0, topk]`` tensor on a rank without tokens); a rank without tokens may
pass ``weights=None``. A rank with tokens that dispatched without weights still
runs a weighted combine, so that its peers do not wait for it, and then raises:
its ``out_weights`` are not valid.

It runs on the HIP backend (picked when ``kernel_backend`` is unset), on one
gfx942 or gfx950 node with ``MORI_ENABLE_SDMA=1``, with a gather combine, without
a ``quant_type``, StdMoE or ``low_latency=True``, and with at most 65534 tokens per
rank. ``MORI_ENABLE_SDMA`` is process-wide: it also moves mori shmem's same-host
transport to SDMA and its heap to uncached memory. The launch geometry is fixed
per kernel: leave ``dispatch_block_num``, ``combine_block_num``,
``warp_num_per_block`` and ``schedule`` unset (a value equal to the fixed one is
accepted); ``combine_warp_num_per_block`` sets the pair receive's block width.
Each ``dispatch()`` pairs with the next ``combine()``; the split calls,
``segment_stride`` and ``snapshot=True`` are refused.

Pass ``max_num_inp_token_across_ranks`` to every ``dispatch()``, the same on every
rank: it picks the round's copy queues and combine. Without it the op picks them
from ``max_num_inp_token_per_rank`` and rank 0 warns once. A value above the
capacity is refused; one below this rank's token count is allowed. Ranks that
pass different values are counted by ``hint_mismatches()``, but values on both
sides of ``MORI_V2_SDMA_DUAL_MIN`` (gfx950) or, under
``MORI_V2_SDMA_COMBINE=auto``, of ``MORI_V2_SDMA_STREAM_MIN`` make the ranks pick
different dispatches or combines and hang.

The op shares the process's SDMA queues with every other SDMA user in the
process, including ops on other streams. It asks its communicator for two queues
per peer (``q`` and ``q ^ 1``), or four with ``v2_sdma_own_queue=True`` so that
two such ops take a pair each and neither waits behind the other's copies; an
own-queue op also avoids the queues of own-queue AsyncLL ops on the device while
there are enough. ``v2_sdma_queue_count``, else ``MORI_SDMA_NUM_CHANNELS``, sets
another count. The first device communicator on a communicator that asks for
queues fixes their count, and rank 0 warns when the op got another count than it
asked for: build an own-queue op (or any SDMA operator that needs more queues)
first, or give it its own communicator. On MI308X (at most three queues per peer)
the queues are not paired.

On gfx950, from a ``max_num_inp_token_across_ranks`` of ``MORI_V2_SDMA_DUAL_MIN``,
the dispatch splits each peer's rows over queues ``q`` and ``q ^ 1`` when the
device communicator reports them on two engines on every rank
(``DevCommHandle.sdma_paired_engines``; rank 0 warns when they are not).
Otherwise, and always on gfx942 (MI300X), each peer's rows stay on one queue. The
combine sends each peer's replies on one queue.

.. list-table::
   :header-rows: 1

   * - Environment variable
     - Default and effect
   * - ``MORI_V2_SDMA_COMBINE``
     - ``auto``. ``pair`` sends the replies in one launch and reduces them in a
       second once all have landed. ``stream`` runs the combine as one launch:
       the replies go back in chunks, and each token is reduced as soon as its
       rows have landed. ``auto`` takes ``stream`` from a
       ``max_num_inp_token_across_ranks`` of ``MORI_V2_SDMA_STREAM_MIN`` and
       ``pair`` below it. Every rank must use the same value.
   * - ``MORI_V2_SDMA_STREAM_MIN``
     - From the config: the ``max_num_inp_token_across_ranks`` at which each link
       carries about 13 MB of replies on MI355X (gfx950) and 9 MB on MI300X
       (gfx942) at 8 ranks, times sqrt(7 / (ranks − 1)) at other sizes. A link
       carries that value × P(a token has an expert on the peer) × ``hidden_dim``
       × the combine element size. For DeepSeek-R1 (hidden 7168, top-8 of 256
       experts, bf16 combine, 8 ranks) that is 1371 on MI355X and 949 on MI300X.
       Every rank must use the same value.
   * - ``MORI_V2_SDMA_DUAL_MIN``
     - ``1536``. gfx950: rounds with a ``max_num_inp_token_across_ranks`` from this
       value run the dispatch on two queues per peer; a value above
       ``max_num_inp_token_per_rank`` keeps every round on one. Every rank must use
       the same value.
   * - ``MORI_V2_SDMA_STREAM_BLOCKS``
     - ``64``. The streamed combine's grid (0 means 24 blocks).
   * - ``MORI_V2_SDMA_SMALL_MAX``
     - ``16``. Rounds with a ``max_num_inp_token_across_ranks`` up to this value
       run the small dispatch: when a rank has at most 8 rows for a peer, it sends
       the rows, their index, weight and scale rows and the count in one post
       instead of two. 0 turns it off. On gfx950 rounds from
       ``MORI_V2_SDMA_DUAL_MIN`` run the two-queue dispatch even when this value is
       higher, and a replay never runs the small dispatch. Every rank must use the
       same value.
   * - ``MORI_V2_SDMA_RECV_BLOCKS``
     - ``8:8,16:16,32:32,64:64,0:0``. The pair combine's receive grid by this rank's
       token count, as ``tokens:blocks`` pairs: the first bound at or above the
       count wins, bound 0 matches any count, and blocks 0 is the receive cap.

Every grid is a multiple of the world size. The receive grids are capped at half
the CUs the process can use (``HSA_CU_MASK`` included), since a receive waits for
its peers with its whole grid resident and must leave room for another stream's
sends. The ``MORI_ASYNCLL_*`` variables do not apply to a ``v2_sdma`` op. When
``torch.distributed``'s default group is the op's ranks, the op compares
``MORI_V2_SDMA_COMBINE``, ``MORI_V2_SDMA_DUAL_MIN``, ``MORI_V2_SDMA_STREAM_MIN``,
``MORI_V2_SDMA_SMALL_MAX`` and ``MORI_JIT_EXTRA_FLAGS`` across ranks when it is
built and refuses ranks that differ; an invalid ``MORI_V2_SDMA_*`` value on one
rank then refuses the op on every rank. It also refuses a
``MORI_JIT_EXTRA_FLAGS`` that sets ``MORI_V2SDMA_DUAL``,
``MORI_V2SDMA_FIELDQ``, ``MORI_V2SDMA_DUAL_MIN``, ``MORI_V2SDMA_FIELDQ_MIN``,
``MORI_V2SDMA_CDUAL`` or ``MORI_V2SDMA_CDUAL_MIN``: the op picks the dispatch's
queues itself.

MORI Shmem (Symmetric Memory)
-------------------------------

OpenSHMEM-style APIs for GPU memory management and RDMA.

**Imports:**

.. code-block:: python

   import mori.shmem

**Initialization:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Description
   * - ``shmem_torch_process_group_init(group_name)``
     - Init from PyTorch process group (recommended)
   * - ``shmem_init_attr(flags, rank, nranks, unique_id)``
     - Init with broadcast unique ID
   * - ``shmem_finalize()``
     - Cleanup shmem resources

**Query:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Description
   * - ``shmem_mype()``
     - Get current PE (rank) ID
   * - ``shmem_npes()``
     - Get total number of PEs
   * - ``shmem_num_qp_per_pe()``
     - Get RDMA queue pairs per PE

**Memory Management:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Description
   * - ``shmem_malloc(size)``
     - Allocate symmetric GPU memory
   * - ``shmem_malloc_align(alignment, size)``
     - Aligned symmetric allocation
   * - ``shmem_free(ptr)``
     - Free symmetric memory
   * - ``shmem_buffer_register(ptr, size)``
     - Register existing buffer for RDMA
   * - ``shmem_buffer_deregister(ptr, size)``
     - Deregister buffer

**Communication:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Description
   * - ``shmem_ptr_p2p(ptr, my_pe, dest_pe)``
     - Translate pointer to P2P address on remote PE
   * - ``shmem_barrier_all()``
     - Global barrier across all PEs

See :doc:`Shmem Guide <../MORI-SHMEM-GUIDE>` for full API reference.

MORI-IO (Point-to-Point I/O)
------------------------------

RDMA-based P2P communication for KVCache transfer.

**Imports:**

.. code-block:: python

   from mori.io import (
       IOEngine, IOEngineSession, IOEngineConfig,
       BackendType, MemoryLocationType, StatusCode, PollCqMode,
       RdmaBackendConfig, XgmiBackendConfig,
       EngineDesc, MemoryDesc,
       set_log_level,
   )

**IOEngine methods:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Method
     - Description
   * - ``get_engine_desc()``
     - Get engine descriptor for remote registration
   * - ``create_backend(type, config)``
     - Create an RDMA, XGMI, FABRIC or OFI backend (TCP only in simulation mode)
   * - ``register_remote_engine(desc)``
     - Register a remote engine
   * - ``register_torch_tensor(tensor)``
     - Register a PyTorch tensor for transfers
   * - ``read(local, l_off, remote, r_off, size, uid)``
     - One-sided read (remote → local)
   * - ``write(local, l_off, remote, r_off, size, uid)``
     - One-sided write (local → remote)
   * - ``create_session(local_mem, remote_mem)``
     - Create reusable session for repeated transfers

**Enums:**

- ``BackendType``: ``Unknown``, ``XGMI``, ``RDMA``, ``TCP`` (simulation mode only),
  ``FABRIC``, ``OFI`` (needs MORI built with libfabric)
- ``StatusCode``: ``SUCCESS``, ``INIT``, ``IN_PROGRESS``, ``ERR_INVALID_ARGS``, ``ERR_NOT_FOUND``, ``ERR_RDMA_OP``, ``ERR_BAD_STATE``, ``ERR_GPU_OP``

See :doc:`MORI-IO Guide <../MORI-IO-GUIDE>` for full API reference.

Device Bitcode Integration (mori.ir)
-------------------------------------

Framework-agnostic device bitcode and ABI metadata for integrating MORI shmem
into GPU kernel frameworks (Triton, FlyDSL, MLIR, custom HIP, etc.).

**Imports:**

.. code-block:: python

   from mori.ir import (
       find_bitcode,
       get_bitcode_path,
       MORI_DEVICE_FUNCTIONS,
       SIGNAL_SET,
       SIGNAL_ADD,
   )

   # Triton-specific (reference backend)
   from mori.ir.triton import get_extern_libs, install_hook

**Host-side API (framework-agnostic):**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function / Constant
     - Description
   * - ``find_bitcode()``
     - Locate ``libmori_shmem_device.bc`` (auto JIT-compiled for current GPU + NIC)
   * - ``MORI_DEVICE_FUNCTIONS``
     - Dict of all device function ABI metadata (symbol, args, ret types)
   * - ``SIGNAL_SET`` / ``SIGNAL_ADD``
     - Signal operation constants for put-with-signal (values 9, 10)

**Triton-specific API (reference backend):**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Description
   * - ``get_extern_libs()``
     - Returns dict for Triton ``extern_libs`` parameter
   * - ``install_hook()``
     - Install Triton compilation hook for automatic bitcode linking

**Key device functions** (available as ``extern "C"`` symbols in bitcode):

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Category
     - Functions
     - Description
   * - Query
     - ``my_pe()``, ``n_pes()``
     - Get PE rank and total PE count
   * - P2P
     - ``ptr_p2p()``
     - Translate pointers across PEs
   * - Put
     - ``putmem_nbi_{thread,warp,block}``
     - Non-blocking put at thread/warp/block scope
   * - Put + Signal
     - ``putmem_nbi_signal_{thread,warp,block}``
     - Put with signal notification
   * - Atomics
     - ``uint{32,64}_atomic_{add,fetch_add}_thread``
     - Atomic operations on remote memory
   * - Wait
     - ``uint{32,64}_wait_until_{equals,greater_than}``
     - Spin-wait on remote memory values
   * - Sync
     - ``quiet_thread()``, ``fence_thread()``, ``barrier_all_block()``
     - Ordering and synchronization

See the :doc:`Shmem Guide <../MORI-SHMEM-GUIDE>` for the full device function table and integration examples.
