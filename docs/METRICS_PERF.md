# Traffic metrics: cost and accuracy

What the IO / EP traffic metrics cost the EP dispatch and combine, and how what they count compares
with the hardware's own counters. How to turn them on is in
[`examples/monitoring/traffic`](https://github.com/ROCm/mori/blob/main/examples/monitoring/traffic/README.md).

**In short**

- **Metrics off** (the default): no cost. The EP kernels MORI compiles at run time are the ones a
  `BUILD_METRICS=OFF` build compiles. A FlyDSL or Triton kernel that sends RDMA itself (MegaMoE
  across nodes) tests a null pointer for each request.
- **Metrics on**: about 4–7 µs for each dispatch + combine pair on one node and 8–13 µs across
  nodes, whatever the number of tokens. That is 3–7 % at 128 tokens a rank and not measurable at
  4096.
- **Metrics on, one pair in 8 counted**: 1–2 µs on one node, 3–6 µs across nodes.
- **CPU**: about 0.07 % of a core per process with the defaults.
- **Accuracy**: IO bytes and RDMA payload match the hardware counters; the counters of an XGMI
  link read 1.14–1.61× the payload, depending on the traffic pattern.

## 1. Setup

| | MI300X | MI355X |
|---|---|---|
| GPUs | 8 a node | 8 a node |
| NICs | 8× ConnectX-7 InfiniBand 400 Gb/s | 8× AINIC |
| Software | ROCm 7.14, PyTorch 2.12 | ROCm 10.0, PyTorch 2.11 |

- **Shape**: hidden 7168, top-8, 256 experts, BF16, no quantization. T is the number of tokens of
  each rank.
- **Compared**: metrics off, `MORI_METRICS_ENABLE=1`, and the same with
  `MORI_METRICS_SAMPLE_EP=8`. The runs of the settings alternate; a value is the median of 5 to 15
  runs.
- **V1, one node**: `tests/python/ops/bench_dispatch_combine.py --max-tokens T --world-size 8
  --graph-replay-iters 100`; a pair is its end-to-end graph.
- **V2, one node**: `tests/python/ops/dispatch_combine_v2/bench_ep.py` with `BACKENDS=hip
  COMB_MODE=pull ITERS=1000`; graph mode on MI300X, eager on MI355X.
- **V2, across nodes**: `test_dispatch_combine_v2_internode.py --cmd bench --num-qp 8`.

## 2. Cost

### One node

Latency of a pair, and what metrics add to it.

| GPU | Kernel | T | Metrics off | On | On, 1 in 8 |
|---|---|---|---|---|---|
| MI355X | V1 | 128 | 74.6 µs | +4.5 µs (+6.0 %) | +1.1 µs (+1.4 %) |
| | V2 (eager) | 128 | 78.6 µs | +4.4 µs (+5.6 %) | +1.9 µs (+2.4 %) |
| | V2 (eager) | 4096 | 1584.1 µs | +3.7 µs (+0.2 %) | +1.5 µs (+0.1 %) |
| MI300X | V1 | 128 | 118.0 µs | +7.1 µs (+6.0 %) | +2.0 µs (+1.7 %) |
| | V1 | 4096 | 2103.6 µs | +4.4 µs (+0.2 %) | −0.1 µs |
| | V2 | 128 | 94.3 µs | +5.1 µs (+5.4 %) | +2.1 µs (+2.2 %) |
| | V2 | 4096 | 1861.0 µs | +5.3 µs (+0.3 %) | +1.3 µs (+0.1 %) |

### Across nodes

MI355X, V2. On the cluster used here the NIC queues had to live in host memory, so its latencies
are not what V2 reaches elsewhere; only the differences are given.

| Nodes | Kernel | T | On | On, 1 in 8 |
|---|---|---|---|---|
| 2 (16 ranks) | `v2` | 128 | +7.7 µs (+3.2 %) | +3.0 µs (+1.2 %) |
| | `v2_ll` | 128 | +13.4 µs (+6.9 %) | +5.7 µs (+2.9 %) |
| 4 (32 ranks) | `v2` | 128 | +11.4 µs (+2.9 %) | +3.9 µs (+1.0 %) |
| | `v2_ll` | 128 | +13.2 µs (+3.7 %) | +4.8 µs (+1.4 %) |

At T = 4096 the difference is below the spread of the runs (about 2 %) on both 2 and 4 nodes.

## 3. Where the cost comes from

- **A pair that counts**
  - about 50 atomic adds in device memory for each launch;
  - one thread reads the device clock when the launch starts and when it ends, and the thread that
    takes the end waits for every block;
  - the counters are copied to host memory at the end of the launch, 0.7–1.4 µs on MI300X (EP8).
    The host reads only that copy and makes no HIP call, so a CUDA graph can be captured and
    replayed with metrics on.
- **Every dispatch, counted or not**
  - one thread decides whether it counts. Once in N dispatches it reads the sampling period from
    host memory, 1.4–1.8 µs across PCIe;
  - in the V2 HIP dispatch on one node, every block reports when it is done.
- **Every RDMA operation of the GPU**: one atomic add in device memory. Sampling does not apply to
  it. The metrics thread loads these counters from device memory, about 1 µs a word.

## 4. Sampling

`MORI_METRICS_SAMPLE_EP=N` counts one pair in N, N-fold, so the metrics keep their scale. It can be
changed while the job runs, with `POST /sampling` on the metrics port or
`mori.metrics.set_sampling(ep=N)`; `ep=0` pauses the counting. A new N takes effect within the old N
dispatches, or within 64 after a pause.

## 5. Accuracy

The metrics count payload. The counters of a NIC or an XGMI link count what goes over the wire.

### RDMA

| Traffic | Compared with | Difference |
|---|---|---|
| EP V2, T = 4096 and 128, MI300X, 2 nodes | ConnectX-7 port counters | +0.84 % to +1.30 % for each NIC |
| IO write and read, 64 MiB | ConnectX-7 port counters | +0.59 % |
| IO write, 4 KiB | ConnectX-7 port counters | +1.95 % |
| EP V2, MI355X, 2 and 4 nodes | AINIC payload counters | none, on all 16 and 32 NICs |

- The difference on InfiniBand is the packet headers: 24–27 bytes a packet, 40 for a 4 KiB write.
- The AINIC counters `tx/rx_rdma_ucast_bytes` count payload, without atomics.
- Sender and receiver agree NIC by NIC, so the traffic is charged to the right NIC.
- EP's own RDMA bytes (tokens times bytes a token) are 0.9996–1.0001 of what the communication
  library counts.

### XGMI

Link bytes from [`xgmi-netmon`](https://github.com/ROCm/mori/blob/main/tools/xgmi_netmon/README.md) over the payload the metrics count,
on MI300X:

| Traffic | Link bytes / payload |
|---|---|
| IO, one direction, 1 MiB – 1 GiB | 1.14 – 1.17 |
| IO, both directions | 1.20 |
| IO, all 56 pairs | 1.29 |
| EP V1 / V2, T = 4096 | 1.451 / 1.445 |
| EP V1 / V2, T = 128 | 1.605 / 1.486 |
| Kernel storing a known number of bytes, all 56 pairs | 1.453 at full load, 2.6 – 2.9 when sparse |

- The ratio belongs to the links, not to the metrics: a kernel that does not use MORI and stores a
  known number of bytes shows the same one.
- It depends on the traffic pattern, so there is no fixed factor between the two. For one workload it
  repeats within 0.3 %.

## 6. CPU

Each process has a thread that reads the counters and a thread that answers `/metrics`; with
`MORI_METRICS_PUSH_URL` there is one more that sends. In percent of a core, EP V2 on one MI300X node:

| `MORI_METRICS_INTERVAL_MS` | Reading the counters |
|---|---|
| 1000 (default) | 0.07 |
| 100 | 0.59 |
| 10 | 3.9 |
| 1 | 11.3 |
| 1, with push | 11.6, and 3.5 for sending |

- **Prometheus**: a scrape takes about 0.5 ms of CPU, so 0.06 % of a core at one scrape a second.
- **EP sampling** does not change the CPU time: it is decided on the GPU.
- **IO**: metering a transfer takes about 82 ns on the thread that starts it, 12 ns with one in 8.
