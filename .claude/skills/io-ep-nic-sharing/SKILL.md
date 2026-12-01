---
name: io-ep-nic-sharing
description: >-
  MoRI EP (dispatch / combine, and so the decode step) slowing down while MORI-IO KV-cache transfers run over the
  same NICs (PD disaggregation, a KV store or UMBP feeding decode nodes): confirm that EP is queueing behind the KV,
  then configure MORI-IO so that it does not, through the traffic class (MORI_IO_TC / MORI_IO_SL against EP's
  MORI_RDMA_TC) and the bytes each transfer keeps in flight (MORI_IO_ENABLE_CHUNKING, MORI_IO_CHUNK_BYTES,
  MORI_IO_MAX_CHUNKS, MORI_IO_QP_MAX_SEND_WR, MORI_IO_QP_PER_TRANSFER). Use when decode or EP gets slower once KV
  transfers start, when raising qp_per_transfer or enabling chunking for KV bandwidth next to EP, when choosing a
  traffic class for KV, or when KV in a lossy class shows retransmissions or a long tail.
---

# MORI-IO next to MoRI EP

The mechanism and the measurements behind every number here are in `docs/MORI-IO-GUIDE.md`, section "Sharing NICs
with MoRI EP". This skill is the procedure: collect the facts, confirm the cause, pick a setting, verify it.

In short: a MORI-IO transfer leaves at line rate. If it shares EP's traffic class, EP packets wait behind it in the
switch queue toward the receiving node, and the decode steps that a KV burst overlaps get longer. What matters is how
many bytes of one transfer are in flight, not the average bandwidth. Either bound those bytes to a few MiB, or give
KV a queue of its own.

## 1. Collect the facts

1. **NIC QoS** (ionic): `sudo nicctl show qos`. Note the DSCP to priority map, the PFC no-drop priorities and the
   DWRR weights. `mori setup` configures DSCP 26 to priority 3 (the only no-drop class, 90% DWRR), every other DSCP to
   priority 0 (lossy, 10%), and CNPs on DSCP 48 (priority 6, strict, rate-limited). A separate class only helps if
   the switch maps its DSCP to a separate queue too: ask for the switch's map when unsure.
2. **Which class each process uses.** EP: `MORI_RDMA_TC` / `MORI_RDMA_SL`. MORI-IO: `MORI_IO_TC` / `MORI_IO_SL`, and
   when those are unset, `MORI_RDMA_TC` / `MORI_RDMA_SL`. `source $(mori setup --path)` exports only the `MORI_RDMA_*`
   pair, so by default KV lands in EP's class. To see what each QP actually got, run with `MORI_APP_LOG_LEVEL=info`:

   ```bash
   grep "attr.ah_attr.sl" <logs>   # "ibverbs ..." lines: MORI-IO QPs; "ionic ..." (bnxt, mlx5): EP / shmem QPs
   ```

3. **How the KV moves**: who initiates (WRITE from the prefill or store, READ by the decode), QPs per transfer,
   chunking (`MORI_IO_ENABLE_CHUNKING`, `MORI_IO_CHUNK_BYTES`, `MORI_IO_MAX_CHUNKS`), SQ depth
   (`MORI_IO_QP_MAX_SEND_WR`, default 8192), the size of a typical transfer per NIC, and how many sources write one
   receiving NIC at once. `MORI_IO_*` environment variables override the `RdmaBackendConfig` a framework passes; a
   framework's own variables may not reach MORI-IO (some vLLM builds ignore `VLLM_MORIIO_QP_PER_TRANSFER` and log a
   warning; they read `qp_per_transfer` from `kv_connector_extra_config`).
4. **Receive buffers**: GPU memory, or host memory and on which NUMA node relative to the NIC.
5. **NIC firmware**: `ethtool -i <netdev> | grep firmware`. AINIC `1.117.5` builds after `a-45` mishandle
   retransmitted RDMA READs (`docs/MORI-IO-GUIDE.md`, Known Issues).

## 2. Confirm that EP queues behind KV

Do not judge from NIC byte charts: EP sends the same bytes either way, only over longer steps. Read the counters of
every RDMA device on the receiving node and on the senders, once over a stretch with KV and once without (ionic
counter names; mlx5 has `np_ecn_marked_roce_packets`, `rp_cnp_handled`, `out_of_sequence`, `local_ack_timeout_err`
instead, bnxt its own):

```bash
for d in /sys/class/infiniband/*; do
  h=$d/ports/1/hw_counters
  echo "$(basename $d) ecn=$(cat $h/rx_rdma_ecn_pkts) cnp=$(cat $h/rx_rdma_cnp_pkts)" \
       "retx=$(cat $h/tx_rdma_retx_pkts) ack_to=$(cat $h/tx_rdma_ack_timeout)" \
       "oos=$(cat $h/resp_rx_outouf_seq) nak=$(cat $h/req_rx_pkt_seq_err)"
done
```

- **EP queues behind KV**: `rx_rdma_ecn_pkts` of the receiving node climbs while KV runs (tens of thousands per second
  when it costs EP several percent), and `rx_rdma_cnp_pkts` climbs on the nodes sending to it: the KV source, and the
  EP peers of the receiving node. The decode step, or the dispatch / combine kernel time in a profiler trace, is
  longer than without KV.
- **KV is not the cause**: ECN marks stay at the no-KV level and the step time does not change. Look elsewhere.
- **For a picture**: `tools/netmon` (`ainic-netmon`) records these counters every 2 ms, with dashboards in
  `examples/monitoring/netmon`. Put the decode's per-step time on the same time axis as one node's receive rate and
  ECN marks; the steps a burst overlaps are the long ones.
- `ethtool -S <netdev>`: `tx_pripause_<p>_1us_count` / `rx_pripause_<p>_1us_count` show PFC per priority. With the
  `mori setup` QoS, PFC appears on priority 3 only, and mostly when a receiving NIC cannot drain (host memory on the
  far NUMA node), not from incast alone.

## 3. Pick the setting

| Situation | Setting |
|---|---|
| READ-style KV with 1 QP per transfer, no ECN rise at the decode | Leave the defaults |
| Transfers reach line rate, one source per receiving NIC | A or B |
| Several sources write one receiving NIC at once | A and B |
| READs in a lossy class on AINIC `1.117.5` after `a-45` | A, or B with `MORI_IO_QP_MAX_RD_ATOMIC=1` |
| Host-memory receive buffers on the far NUMA node | Move them to the NIC's NUMA node first |

**A. Bound the bytes in flight per transfer** (KV stays in the lossless class, nothing is lost):

```bash
export MORI_IO_ENABLE_CHUNKING=1
export MORI_IO_CHUNK_BYTES=1048576   # 1 MiB WRs
export MORI_IO_MAX_CHUNKS=4096       # >= the largest transfer / chunk size
export MORI_IO_QP_PER_TRANSFER=1
export MORI_IO_QP_MAX_SEND_WR=2      # in flight per transfer: QPs x depth x chunk = 2 MiB
```

- Aim for 2 to 4 MiB per transfer. The bound multiplies over the transfer's QPs: with 4 QPs per transfer use depth 1.
- The default `MORI_IO_MAX_CHUNKS=64` enlarges the chunks of a large transfer (1 GiB becomes 64 x 16 MiB).
- A full SQ makes the post wait (up to `MORI_IO_SQ_BACKOFF_TIMEOUT_US`, default 5 s). Current MORI-IO clamps the post
  batch to the SQ depth; older builds fail a larger batch with `SQ request exceeds capacity`, so there also set
  `MORI_IO_POST_BATCH_SIZE` (and the framework's post batch, e.g. `VLLM_MORIIO_POST_BATCH_SIZE`) to at most the depth.
- Cost: the peak rate of a single transfer drops (about 27 GB/s per NIC at 2 MiB in flight, against 45 GB/s). Check
  that the KV demand still fits.

**B. Give KV its own traffic class**: set `MORI_IO_TC` (and `MORI_IO_SL` where the SL selects the priority) to a DSCP
that maps to another queue. With the `mori setup` QoS that is `MORI_IO_TC=0`, a lossy class:

- One source per receiving NIC: no loss, and KV transfers get faster (they no longer share EP's queue).
- Several sources per receiving NIC: the switch drops. Writes recover through NAKs (one loss resends what was in
  flight behind it), adding tens of ms to the p99. Reads recover through the local ACK timeout,
  `4.096 us * 2^MORI_IO_QP_TIMEOUT` (67 ms at the default 14), per loss. A QP fails only after
  `MORI_IO_QP_RETRY_CNT` (7) retries of the same packet. Add A to stop the drops.
- Host-memory receive buffers on the far NUMA node drop in a lossy class.

Not worth trying: pacing that keeps large batches (the trains stay at line rate), counting on DCQCN without checking
that the QPs sit on a DCQCN-enabled profile (`nicctl show dcqcn`; on ionic `mori setup` writes profile 1, and QPs on
profile 0 receive CNPs without slowing down), and gating KV to the gaps between decode steps (it works, but needs the
framework to signal every step, delays each transfer by about a step and fits about 10 GB/s per node).

## 4. Verify

1. The same counters with KV running: ECN marks at the receiving node back near the no-KV level (B: zero for KV; A:
   far lower), `tx_rdma_retx_pkts` at zero (B under incast needs A as well).
2. EP: the decode step and the dispatch / combine kernel time back to their no-KV values.
3. KV: per-transfer time p50 / p99 and throughput against what the workload needs. Under A the transfers are slower
   at the peak; under B watch the p99 when several sources write one NIC.
4. Record which variables the processes really saw (`MORI_APP_LOG_LEVEL=info` lines, MORI-IO's warnings about
   ignored or invalid values), since a setting a framework did not pass changes nothing.
