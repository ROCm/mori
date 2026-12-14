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
       per CTA waits, then an acquire and CTA barrier release the copy waves.
   * - ``MORI_ASYNCLL_FUSED_RECV_CTAS``
     - ``0``, meaning half the compute units this process may use: the
       device's, or its share under ``HSA_CU_MASK``. Grid ceiling for the
       fused receive copies; ignored unless ``MORI_ASYNCLL_FUSED_RECV=1``.

The first three variables accept ``0`` or ``1``. Skipping the reset or fusing
receive requires early notification. Set all three to ``0`` for the legacy sequence.
LSA and multi-node ops retain their existing protocol and ignore these SDMA
options. The resolved notification mode is part of every native Plan's
configuration and generated source, so different ops can coexist without
changing the protocol of an already constructed Plan.

The default targets single-node gfx950 and gfx1250 overlap. On MI355X (gfx950,
EP8, hidden 7168, top-6), early notification beat the legacy sequence at every
token count from 128 to 4096: by 2-5% on one stream and 3-11% with two
overlapping streams. Receive fusion remains opt-in because its additional
benefit depends on the token count and compute window.

Receive fusion is a single-stream optimisation. A fused receive copy waits for
its peers inside every CTA, so its whole grid stays resident for the wait. When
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
launch or two (``MORI_V2_SDMA_COMBINE`` below). The recv views, ``total_recv`` and
the routing handle are those of the v2 intranode kernels: a dense prefix of
received rows, the same rows, indices, weights and scales (in another order) and
the same combine output, weight fold (``combine(..., weights=...)``) included.
``kernel_config()`` reports the family ``"v2_sdma"``, and ``capabilities``
contains ``"v2_sdma"``.

It is an op-level switch, like ``async_ll``, and not a kernel name: a
``*_kernel`` field chooses between families that share the arena and the device
communicator (which is why ``internode_kernel="auto"`` can switch per call),
while ``v2_sdma`` needs host resources of its own. Its device communicator asks
for SDMA queues only, with no GDA connections, signals or counters. It does not
combine with ``async_ll``.

A dispatch with ``routing=`` replays the routing of the op's last
``dispatch(return_routing=True)``, on every rank, with that dispatch's indices
(as for the v2 kernels). It routes by the handle's dest map: the rows land where
that round put them, and the replay skips the count and the reservation. Only
the handle of the op's last fresh dispatch replays: one from an earlier round,
one after a dispatch without ``return_routing`` or after ``reset()``, and one
rebuilt with ``from_tensors`` are refused, on every rank alike, since the check
follows the call sequence. As for every kernel, a handle that aliases the op's
buffers stays valid only until the next ``dispatch(return_routing=True)``.

The weight fold is collective: every rank passes ``weights=`` to the same
``combine()``, or none does. A reply carries its weight rows only when its sender
asked for the fold. ``dispatch()`` needs ``indices`` on every rank (an empty
``[0, topk]`` tensor on a rank without tokens); a rank without tokens may pass
``weights=None``. A rank with tokens that dispatched without weights still runs a
weighted combine, so that its peers do not wait for it, and then raises: its
``out_weights`` are not valid.

It runs on the HIP backend (picked when ``kernel_backend`` is unset), on one
gfx942 or gfx950 node with ``MORI_ENABLE_SDMA=1``, with a gather combine, without
a ``quant_type``, StdMoE or ``low_latency=True``, and with at most 65534 tokens per
rank. ``MORI_ENABLE_SDMA`` is process-wide: it also moves mori shmem's same-host
transport to SDMA and its heap to uncached memory, for every mori user in the
process. The launch geometry is fixed per kernel: leave ``dispatch_block_num``,
``combine_block_num``, ``warp_num_per_block`` and ``schedule`` unset (a value equal
to the fixed one is accepted); ``combine_warp_num_per_block`` sets the pair
receive's block width. Each ``dispatch()`` pairs with the next ``combine()``; the
split calls, ``segment_stride`` and ``snapshot=True`` are refused.

Pass ``max_num_inp_token_across_ranks`` to every ``dispatch()``, with the same
value on every rank. It picks the round's copy queues and combine. Without it the
op picks them from ``max_num_inp_token_per_rank`` and rank 0 logs a warning once.
A value above the capacity is refused; one below this rank's token count is
allowed, since the value only picks code paths. Ranks that pass different values
are counted by ``hint_mismatches()``, unless their values fall on both sides of
``MORI_V2_SDMA_DUAL_MIN`` (gfx950) or, under ``MORI_V2_SDMA_COMBINE=auto``, of
``MORI_V2_SDMA_STREAM_MIN``: then the ranks pick different dispatches or combines
and hang.

The op posts to the process's SDMA queues through their commit chain. It shares
them with the process's other SDMA users, including ops on other streams. It asks
its communicator for two SDMA queues per peer (``q`` and ``q ^ 1``), four with
``v2_sdma_own_queue=True``, so that two such ops take a pair each and one does not
wait behind the other's copies; an own-queue op also takes queues that no
own-queue AsyncLL op on the device uses, while there are enough.
``v2_sdma_queue_count`` asks for another count, and without it
``MORI_SDMA_NUM_CHANNELS`` does. The first device communicator on a communicator
that asks for queues fixes their count, and rank 0 logs a warning when the op got
another count than it asked for: build an own-queue op first, or give it its own
communicator. Other SDMA operators that need more queues on the same communicator
must also be built first. On MI308X (at most three queues per peer) the queues are
not paired.

On gfx950, from a ``max_num_inp_token_across_ranks`` of ``MORI_V2_SDMA_DUAL_MIN``,
the dispatch splits each peer's rows over the link's queues ``q`` and ``q ^ 1`` when
the device communicator reports them on two engines on every rank
(``DevCommHandle.sdma_paired_engines``; rank 0 warns when they are not); otherwise
each peer's rows stay on one queue, since two queues on one engine only slow each
other down. On gfx942 (MI300X) a peer's rows always stay on one queue: one engine
already fills a link there, and a second only adds its posts and trigger. The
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
     - By the config: the hint at which each link carries about 13 MB of replies
       at 8 ranks on MI355X (gfx950) and 6.5 MB on MI300X (gfx942), times
       sqrt(7 / (ranks − 1)) at other sizes. A token sends a peer its reply when one
       of its ``num_experts_per_token`` experts is there, so a link carries hint ×
       P(hit) × ``hidden_dim`` × the combine element size. With a bf16 combine at 8
       ranks, for example 1371 (MI355X) and 686 (MI300X) for DeepSeek-R1 (hidden
       7168, top-8 of 256 experts), and 2533 and 1267 for hidden 6144, top-4 of 128
       experts. Every rank must use the same value.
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

Every grid is a multiple of the world size, and the receive grids are capped at
half the CUs the process can use (``HSA_CU_MASK`` included): a receive waits for
its peers with its whole grid resident, which must leave room for another stream's
sends. The ``MORI_ASYNCLL_*`` variables do not apply to a ``v2_sdma`` op. The op
compares ``MORI_V2_SDMA_COMBINE``, ``MORI_V2_SDMA_DUAL_MIN``,
``MORI_V2_SDMA_STREAM_MIN``, ``MORI_V2_SDMA_SMALL_MAX`` and
``MORI_JIT_EXTRA_FLAGS`` across ranks when it is built, and refuses ranks that
differ, when ``torch.distributed``'s default group is the op's ranks. It checks
the ``MORI_V2_SDMA_*`` values there too, after the ranks have compared what each
of them refuses, so an invalid value on one rank refuses the op on every rank. It
also refuses a ``MORI_JIT_EXTRA_FLAGS`` that sets ``MORI_V2SDMA_DUAL``,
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
