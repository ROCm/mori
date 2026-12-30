---
name: io-ep-nic-sharing
description: >-
  MoRI EP (dispatch / combine, and so the decode step) slowing down while MORI-IO KV-cache transfers run over the
  same NICs (PD disaggregation, a KV store or UMBP feeding decode nodes): confirm that EP queues behind the KV, then
  configure MORI-IO so that it does not, by bounding the bytes in flight (MORI_IO_ENABLE_CHUNKING,
  MORI_IO_CHUNK_BYTES, MORI_IO_MAX_CHUNKS, MORI_IO_QP_MAX_SEND_WR, MORI_IO_QP_PER_TRANSFER) or by moving KV to its own
  traffic class (MORI_IO_TC / MORI_IO_SL against EP's MORI_RDMA_TC). Use when decode or EP gets slower once KV
  transfers start, when raising qp_per_transfer or enabling chunking for KV bandwidth next to EP, when choosing a
  traffic class for KV, or when KV in another class shows retransmissions or a long tail.
---

# MORI-IO next to MoRI EP

The settings, their caveats and the measurements are in
[docs/MORI-IO-GUIDE.md](https://github.com/ROCm/mori/blob/main/docs/MORI-IO-GUIDE.md), section "Sharing NICs with MoRI
EP". This is the procedure. Do not assume a cluster's QoS; read it.

## 1. Collect the facts

1. **Traffic classes of the QPs.** Run with `MORI_APP_LOG_LEVEL=info` and `grep "attr.ah_attr.sl" <logs>`:
   `ibverbs ...` lines are QPs on the ibverbs path (MORI-IO, and EP / shmem / CCO over it), `ionic ...` lines EP on
   ionic's IBGDA path. Cross-check the environment of each process (`MORI_RDMA_TC` / `MORI_RDMA_SL`,
   `MORI_IO_TC` / `MORI_IO_SL`); TC = DSCP × 4.
2. **The cluster's QoS**, NIC and switch: `sudo nicctl show qos` (ionic) or `mlnx_qos -i <netdev>` (mlx5) for the
   DSCP to priority map, the PFC no-drop priorities and the weights; ask for the switch's when unsure. Do not run
   `mori setup` to find out: it reconfigures the NICs.
3. **How the KV moves**: the initiating side (`write` from the prefill or store, `read` by the decode), QPs per
   transfer, chunking, SQ depth (`MORI_IO_QP_MAX_SEND_WR`, default 8192), the size of the WRs (segment sizes, and
   whether they are contiguous), how many peers one NIC talks to at once, and where receive buffers live (GPU, or
   host memory on which NUMA node).
4. **What reaches MORI-IO.** `MORI_IO_*` variables override the `RdmaBackendConfig` a framework passes;
   `MORI_IO_LOG_LEVEL=info` logs the result (`RdmaBackend created with config`). A framework's own variables may not
   get through (some vLLM builds ignore `VLLM_MORIIO_QP_PER_TRANSFER` with a warning and read `qp_per_transfer` from
   `kv_connector_extra_config`).

## 2. Confirm that EP queues behind KV

Compare a stretch with KV and one without, on the receiving node and on its senders (ionic names; mlx5 has
`np_ecn_marked_roce_packets`, `rp_cnp_handled`, `out_of_sequence`, `local_ack_timeout_err`):

```bash
for d in /sys/class/infiniband/*; do
  h=$d/ports/1/hw_counters
  echo "$(basename $d) ecn=$(cat $h/rx_rdma_ecn_pkts) cnp=$(cat $h/rx_rdma_cnp_pkts)" \
       "retx=$(cat $h/tx_rdma_retx_pkts) ack_to=$(cat $h/tx_rdma_ack_timeout)" \
       "oos=$(cat $h/resp_rx_outouf_seq) nak=$(cat $h/req_rx_pkt_seq_err)"
done
```

- **KV delays EP** if the receiving node's ECN marks climb while KV runs, CNPs climb at its senders, and the decode
  steps (or the dispatch / combine kernels in a profiler trace) that overlap a KV burst are longer. Compare per step;
  the average can hide it.
- **KV is not the cause** if ECN marks stay at the no-KV level and the steps do not change.
- Byte counters cannot show it. `tools/netmon` (`ainic-netmon`) records the counters every 2 ms, with dashboards in
  `examples/monitoring/netmon`.

## 3. Pick and apply a setting

| Situation | Setting in the guide |
|---|---|
| Transfers below line rate per NIC, no ECN rise | Nothing |
| Transfers at line rate, one source per receiving NIC | A (bound in flight) or B (own queue) |
| Several sources write one NIC at once | A and B |
| EP runs over the ibverbs path in the same process as MORI-IO | A (B would move EP too) |
| Host-memory receive buffers on the far NUMA node | Move them to the NIC's node first |

What gets missed most:

- **A**: set it on the initiating side. The bound is per peer, QPs per transfer × SQ depth × WR size, and adds up
  over concurrent peers. The depth counts WRs, not bytes: a WR is one chunk only where a segment is larger than the
  chunk, smaller segments stay as they are, so size the depth from the real WR size. On ionic, the warning about one
  QP per transfer is expected.
- **B**: pick a DSCP that the NICs and the switches map to another priority than EP's, and set `MORI_IO_TC` to that
  DSCP × 4 and `MORI_IO_SL` to that priority, in the MORI-IO processes on both sides (a READ's data comes from the
  side being read). If that priority is lossy, expect retransmissions under incast (reads wait for the ACK timeout per loss);
  add A.

## 4. Verify

1. A: with KV running, the receiving node's ECN marks are back near the no-KV level. B: judge by item 2 instead,
   since `rx_rdma_ecn_pkts` counts every queue of the port and the switch may mark KV's queue too. Both:
   `tx_rdma_retx_pkts` stays at zero (B under incast needs A as well).
2. The decode steps and the dispatch / combine kernel times match the no-KV run.
3. The KV's per-transfer time p50 / p99 and throughput still meet the workload (A lowers one transfer's peak rate).
4. The QP log lines from step 1 show the intended traffic class and SL; invalid values are ignored silently.
