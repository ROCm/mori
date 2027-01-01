# Traffic metrics: cost and accuracy

What the IO / EP traffic metrics cost the EP dispatch and combine, and how what they count compares
with the hardware's own counters. How to turn them on is in
[`examples/monitoring/traffic`](https://github.com/ROCm/mori/blob/main/examples/monitoring/traffic/README.md).

**In short**

- **Metrics off** (the default): no cost. The EP kernels MORI compiles at run time are the ones a
  `BUILD_METRICS=OFF` build compiles. A FlyDSL or Triton kernel that sends RDMA itself (MegaMoE
  across nodes) tests a null pointer for each request.
- **Metrics on**: 0–2 µs for each dispatch + combine pair on one node, whatever the number of
  tokens: 1–4 % at 16 tokens a rank, about 1 % at 128, nothing from 512 on. Across two nodes about
  2–6 µs, 1–3 %.
- **CPU**: about 0.07 % of a core per process with the defaults.
- **Accuracy**: IO bytes and RDMA payload match the hardware counters; the counters of an XGMI
  link read 1.14–1.61× the payload, depending on the traffic pattern.

## 1. Setup

| | MI300X | MI355X |
|---|---|---|
| GPUs | 8 a node | 8 a node |
| NICs | 8× ConnectX-7 InfiniBand 400 Gb/s | 8× AINIC |
| Software | ROCm 7.14, PyTorch 2.12 | ROCm 10.0, PyTorch 2.11 |

- **Shape**: hidden 7168, top-8, 256 experts, BF16. T is the number of tokens of each rank.
- **V2**: one process holds an op with metrics off and one with metrics on, each captured as a CUDA
  graph of 20 pairs. The graphs are replayed in turn, 40 to 80 times; the difference is the median
  of the differences within a turn, averaged over the ranks. Two ops with metrics off differ by up
  to 1.5 µs on one node (3 µs at 4096 tokens) and by 1–5 µs across nodes in the same test.
- **V1**: `tests/python/ops/bench_dispatch_combine.py --max-tokens T --world-size 8
  --graph-replay-iters 100`, processes with metrics off and on in turn, the median of 4 each.

## 2. Cost

A pair with metrics off, and what metrics add to it.

| Kernel | T | MI300X, off | on | MI355X, off | on |
|---|---|---|---|---|---|
| V1 `IntraNode` | 128 | 90.6 µs | +0.9 µs | 75.0 µs | +0.7 µs |
|  | 4096 | 2114.8 µs | +0.9 µs | 1819.8 µs | +2.9 µs |
| V1 `IntraNodeLL` | 128 | 85.4 µs | +1.4 µs | 69.2 µs | +0.9 µs |
| V2, HIP | 16 | 27.9 µs | +0.4 µs | 27.7 µs | +0.9 µs |
|  | 128 | 82.3 µs | −0.5 µs | 73.1 µs | +0.1 µs |
|  | 512 | 257.6 µs | +0.1 µs | 221.7 µs | −0.1 µs |
|  | 4096 | 1865 µs | −11 µs | 1586 µs | +1.7 µs |
| V2, FlyDSL | 16 | 28.1 µs | +0.6 µs | 29.4 µs | +0.5 µs |
|  | 128 | 82.2 µs | +0.5 µs | 80.5 µs | +0.6 µs |
|  | 512 | 286.5 µs | +0.8 µs | 266.1 µs | −1.4 µs |
|  | 4096 | 2051 µs | +0.8 µs | 1846 µs | −29 µs |
| V2 `async_ll` | 16 | 65.7 µs | +0.8 µs | 55.7 µs | +1.9 µs |
|  | 128 | 131.0 µs | +0.1 µs | 96.8 µs | +0.9 µs |
|  | 1024 | 651.0 µs | −1.9 µs | 417.3 µs | +1.3 µs |
| V2 `v2_sdma` | 16 | 33.3 µs | +0.2 µs | 33.4 µs | +0.6 µs |
|  | 128 | 81.8 µs | +1.2 µs | 73.9 µs | 0.0 µs |
|  | 1024 | 490.1 µs | −0.9 µs | 398.5 µs | +1.3 µs |

For a MegaMoE layer (`MegaMoeOp`, MiniMax M3, MI355X), from 49 µs at 1 token to 1.8 ms at 4096, the
difference is −3 to +2 µs; two ops with metrics off differ by up to 4 µs there.

Across two nodes of 8 MI300X the difference is close to what the test resolves:

| Kernel | T | Off | On |
|---|---|---|---|
| V2 `v2` | 128 | 303 µs | +2 µs |
| | 1024 | 1129 µs | +6 µs |
| V2 `v2_ll` | 128 | 214 µs | +6 µs |
| | 1024 | 1129 µs | +3 µs |

- Where metrics make a kernel faster, at 4096 tokens by up to 1.6 %, it is the code around the
  counting: the same kernel with any part of it left out runs at the speed of metrics off.
- With the expert ids of 16 tokens of each dispatch in the records (`MORI_METRICS_EP_TOKENS=16`)
  the differences are the same.
- For comparison, on MI355X: counting the tokens of each expert outside the kernels, one PyTorch
  `scatter_add_` a layer, takes 37–40 µs, and a kernel of its own for it 2.4–3.7 µs.

## 3. Where the cost comes from

What makes in-kernel statistics expensive is not the bytes written but blocks that meet: 128 blocks
adding to one word, or one block waiting for all the others, take 1–2 µs at the end of a launch, 256
blocks 2–3 µs. So no block does either:

- the kernels store the token counts they have anyway;
- blocks that are done leave the clock in a slot of their own;
- a warp of the next call that has nothing to do but wait puts the call together, adds it to the
  totals and writes it to host memory. The host reads that copy.

The last call before a pause has no next one: when nothing has come for a tick, the metrics thread
loads what it left, about 200 words, from device memory. It makes no HIP call and starts no copy, so
a CUDA graph can be captured and replayed with metrics on, and no SDMA queue is taken.

**Every RDMA operation of the GPU** adds one atomic in device memory. The metrics thread loads these
counters from there each tick, about 1 µs a word.

## 4. Accuracy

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

## 5. CPU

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
- **IO**: metering a transfer takes about 82 ns on the thread that starts it, 12 ns with one in 8.
