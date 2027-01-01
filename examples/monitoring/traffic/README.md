# MORI traffic dashboard: IO and EP in Grafana

A Grafana dashboard for the traffic metrics every MORI process exports (`mori_io_*`,
`mori_ep_*`, `mori_gpu_rdma_*`), and a Prometheus + VictoriaMetrics + Grafana stack to run it.

**MORI traffic overview: IO and EP** shows IO and EP on the same links and time axis (do they
take turns or overlap), per-GPU rates, the GPU links as the hardware counts them, NIC send wait,
GPU-to-GPU (XGMI) and NIC-to-NIC (RDMA) mesh tables, EP bytes / time per call and IO bytes /
time per transfer.

**Metrics are off by default.** A process counts only when it is started with `MORI_METRICS_PORT`,
`MORI_METRICS_PUSH_URL` or `MORI_METRICS_ENABLE=1`; `MORI_METRICS_ENABLE=0` keeps them off whatever
else is set. While they are off there is no thread, no port, and no counting code in the EP kernels
compiled at run time.

## Start

1. Run the jobs with metrics on:

   ```
   export MORI_METRICS_PORT=9400                  # /metrics on 9400 + local rank
   export MORI_METRICS_PORT_DIR=/tmp/mori-metrics # each process writes a Prometheus target file here
   ```

2. Start the stack on the host that shows the dashboard:

   ```
   ./traffic.sh up                                          # Prometheus :9090, Grafana :3000, data in ./data
   TRAFFIC_TARGETS_DIR=/shared/mori-metrics ./traffic.sh up # the jobs' MORI_METRICS_PORT_DIR
   TRAFFIC_TARGETS=node-a:9400,node-a:9401 ./traffic.sh up  # or a fixed list
   ./traffic.sh down                                        # stop; data is kept
   ```

   Everything listens on 127.0.0.1 (no login, every visitor is a Grafana admin). From another
   machine: `ssh -N -L 3000:127.0.0.1:3000 <host>`, then open `http://localhost:3000`.
   `TRAFFIC_LISTEN=<address>` listens there instead; visitors are then viewers, who can still
   press the buttons below (`TRAFFIC_GRAFANA_ROLE=Admin` to change that).
   Ports: `TRAFFIC_PROM_PORT`, `TRAFFIC_GRAFANA_PORT`, `TRAFFIC_VM_PORT`, `TRAFFIC_GATEWAY_PORT`.

3. Check `http://127.0.0.1:9090/targets`: every MORI process is one target; only `UP` ones show.

## Environment variables

Read when a process creates its first IO engine or EP op.

| Variable | Meaning |
| --- | --- |
| `MORI_METRICS_PORT` | Metrics on; `/metrics` on this port + local rank (next free port if taken) |
| `MORI_METRICS_ENABLE=1` | Metrics on without a port (`mori.metrics.snapshot()`); `0` forces off |
| `MORI_METRICS_PORT_DIR` | Directory for each process's Prometheus `file_sd` target file |
| `MORI_METRICS_ADDR` | Address to listen on (default all interfaces; see below) |
| `MORI_METRICS_HOST_ID` | `host` label instead of the hostname |
| `MORI_METRICS_SAMPLE_IO` | Count one IO transfer in N, N-fold (default 1 = all, 0 = none) |
| `MORI_METRICS_EP_TOKENS=N` | Keep the expert ids of N tokens of each EP v2 dispatch (default 0); see [One record per call](#one-record-per-call) |
| `MORI_METRICS_INTERVAL_MS` | How often counters are read (default 1000; 1 with a push URL) |
| `MORI_METRICS_PUSH_URL` | VictoriaMetrics URL: push every sample, millisecond resolution |

**The port has no authentication.** Whoever can reach it can read `/metrics` and change the
sampling with `POST /sampling`. On a shared network set `MORI_METRICS_ADDR` to an address only the
monitoring host reaches.

The EP kernels MORI compiles at run time carry the counting code only when metrics are on, so a run
without these variables does not pay for it. They are cached separately: warm the cache
(`MORI_PRECOMPILE=1`) with the same variables the job will have. FlyDSL and Triton kernels that send
RDMA themselves test a null pointer for each request while metrics are off. A build with
`BUILD_METRICS=OFF` counts nothing. Cost and accuracy are measured in
[`docs/METRICS_PERF.md`](../../../docs/METRICS_PERF.md).

## Data sources

| Data source | Resolution | How |
| --- | --- | --- |
| `mori-traffic` | one point per scrape (default 5 s) | Prometheus scrapes each process's `/metrics` |
| `mori-traffic-ms` | 1 ms | processes push to VictoriaMetrics (`MORI_METRICS_PUSH_URL=http://<host>:8429`) |

For millisecond data, pick `mori-traffic-ms` and zoom to a few seconds. Points arrive once a
second, so end the time range a couple of seconds back. A process that samples every
millisecond and pushes costs about 15 % of a core and 0.5–1 MB/s; put VictoriaMetrics close to the jobs.

## Switches

The first two rows are buttons, not charts. They act on every running process and need the
gateway `traffic.sh up` starts ([`sampling_gateway.py`](sampling_gateway.py)). The button in
effect has a ring.

- **IO metrics sampling** (`1/1`, `1/8`, `1/64`, `1/100`, `off`): count one IO transfer in N,
  N-fold, so the charts keep the same scale and the counting costs less. Same as
  `./traffic.sh sampling io=64`, `POST /sampling?io=64` on a process, or
  `mori.metrics.set_sampling(io=64)`. Per-NIC RDMA bytes and EP calls are never sampled. Turn
  metrics on for every rank of an EP job or for none: across nodes, a rank whose same-node peer
  does not count reads no `rx` from it.
- **Prometheus scrape interval** (`1s`, `2s`, `5s`, `10s`): rewrites `scrape_interval` and
  reloads Prometheus. Shorter = finer `mori-traffic` charts, more load. Does not affect
  `mori-traffic-ms`.

Open Grafana at the address it knows itself by (`localhost:<port>` by default, or
`TRAFFIC_GRAFANA_URL`), or the buttons fail. Anyone who can open the dashboard can change them.

## Reading the dashboard

- **Payload, not link bytes.** RDMA per NIC matches the NIC's own counter (exact on AINIC, about
  1 % below on InfiniBand: headers). XGMI hardware counters (`xgmi-netmon`) read 1.1–1.6× the
  payload depending on the traffic pattern. The dashboard shows them in a row of their own:
  [GPU links: hardware counters](#gpu-links-hardware-counters-xgmi-netmon).
- **Rate window**: how far back each chart point averages. `auto` = 20 s on
  `mori-traffic`; `1ms`–`500ms` only make sense on `mori-traffic-ms`. A rate needs two samples
  in its window. **Average over**: the window of the mesh tables.
- **EP bytes / kernel time per call**: their quotient is the kernel bandwidth an EP benchmark
  reports; it does not move with the call rate. Payload over wall time (the top charts)
  rises and falls with how often EP runs. A kernel that starts within 5 us of the previous EP
  kernel's end is timed from that end.
- **Mesh tables**: rows send, columns receive. XGMI: one table per host, GPU by GPU. RDMA: one
  table per host pair, NIC by NIC. Each cell is IO + EP.
- An IO transfer is counted once, by the process that started it, with both ends in its labels.
- EP inter-node counts a token once per hop: RDMA to the other node, then XGMI there. `async_ll`
  sends to each rank directly and counts it once.
- Not every op is counted: see [What is counted](#what-is-counted).

## GPU links: hardware counters (xgmi-netmon)

The row "GPU links as the hardware counts them" shows what each GPU sends and receives on its
XGMI links, from the counters of the hardware (read every 2 ms). Two charts per GPU, sent and
received, and under them two charts of one GPU, link by link. MORI does not read the counters
itself; [`xgmi-netmon`](../../../tools/xgmi_netmon/README.md) records them on each host and
pushes them to the VictoriaMetrics of this stack:

```
xgmi-netmon record -o /shared/exp42/{host} --push http://127.0.0.1:8429   # until Ctrl-C
xgmi-netmon import /shared/exp42/nodeA --url http://127.0.0.1:8429        # or after the run
```

- From other hosts: start the stack with `TRAFFIC_VM_LISTEN=<an address of this host>` and push
  to that address (no authentication: let only those hosts reach it), or `import` afterwards.
- The `host` label must be the one MORI uses (the hostname; `--host-id` where the jobs set
  `MORI_METRICS_HOST_ID`). GPU numbers are MORI's, so the host and GPU picked at the top apply to
  this row too. Lines as in the charts above: one per host where several hosts have counters,
  one per GPU, in its colour, where one host has.
- **One GPU, link by link**: click a GPU's line in a chart per GPU, then the link in the box
  that opens (or pick the GPU at the top, **Link detail: GPU**). The two charts below then show
  that GPU alone: a line per XGMI link, named by the GPU at its other end. `All` shows the links
  of all selected GPUs.
- The row reads the data source `mori-traffic-ms`, whichever is picked at the top, and does not
  follow **Rate window**: a point averages over one step of the chart, at least 6 ms.
- These are link bytes, headers included, of everything on the links, MORI or not: against the
  payload above, 1.1–1.6×. Received is what the peers sent to the GPU.
- The limit is a row of the legend, not a line: what the links of one GPU (of a host's GPUs
  with several hosts; one link in the charts of one GPU) carry in one direction, as the hardware
  reports it. Drawn, it would flatten the traffic under it.
- Recordings of one host that overlap in time are averaged, not added up.
- The GPU-to-GPU table and the peaks per link: `xgmi-netmon`'s own dashboard, in the
  [netmon stack](../netmon/); `import` the recording there as well.

## NIC send wait (InfiniBand)

"Send wait per NIC" shows the share of the time a NIC port had data to
send and sent none because the switch gave it no credits: the NIC is queueing, even when its
average rate is far below the link speed. It is the port's `PortXmitWait` counter, which MORI
does not read itself; [`ib_port_exporter.py`](ib_port_exporter.py) serves it as one more target:

```
python3 ib_port_exporter.py --list                      # on each host: its ports, as lines for --ports
python3 ib_port_exporter.py --addr 0.0.0.0 --ports ports.txt  # on one host with perfquery; port 9391
TRAFFIC_TARGETS=...,node-a:9391 ./traffic.sh up
```

- Needs `perfquery` (infiniband-diags) and root or passwordless sudo, on the one host that runs
  it: ports are read by LID, so that host reads every host of the subnet. Without `--ports` it
  reads its own ports. A line of `--ports` may also name a switch port (`<name> <label> <lid> <port>`).
- The `host` label must be the one MORI uses (the hostname, or `MORI_METRICS_HOST_ID`).
- The percentage is an estimate: the tick length is not documented, the dashboard takes
  4.25e9 ticks per second as 100 % (inferred on 400G, ConnectX-7 + MQM9700).
- Who blocks the NIC is not in this counter: read the switch port the traffic leaves through.
- RoCE NICs have no such counter; nothing is drawn for them.

## Your own Prometheus / Grafana

Copy the `mori_traffic` job from [`prometheus.yml`](prometheus.yml) and import
[`mori_traffic_overview.json`](grafana/dashboards/mori_traffic_overview.json). Set the data
source's scrape interval to match Prometheus. The row of the hardware counters needs
VictoriaMetrics as a data source with the uid `mori-traffic-ms`
([`traffic.yml`](grafana/provisioning/datasources/traffic.yml)).

## What is counted

| | `mori_ep_*` / `mori_io_*` | `mori_gpu_rdma_bytes_total` |
| --- | --- | --- |
| MORI IO, every backend | yes | – |
| EP v1 `IntraNode`, `IntraNodeLL` | yes | – |
| EP v1 `InterNodeV1`, `InterNodeV1LL` | yes | yes |
| EP v1 `AsyncLL`, `InterNode` | no | yes |
| EP v2 on one node: gather and scatter combine, bf16 / fp8 / fp4 | yes | – |
| EP v2 on one node with the HIP backend on gfx125x | no | – |
| EP v2 across nodes, `v2` and `v2_ll` | yes | yes |
| EP v2 `async_ll` | yes | yes |
| EP v2 `v2_sdma` | yes | – |
| EP KIWI | no | no |
| MegaMoE on one node | calls, time and the rows a rank computes; not the bytes | – |
| MegaMoE across nodes | no | large calls only |
| Fused GEMM ops, `ulysses_a2a`, `sdma_allgather`, CCL on one node | no | – |
| CCL all-gather across nodes | no | yes |
| Your own kernels, RDMA with `ccoGda` or shmem | – | yes, built with `MORI_ENABLE_METRICS` |
| Anything sent through a host proxy (`ccoProxy`, `MORI_ENABLE_HOST_PROXY=1`) | – | no |

- An EP v1 / v2 or MegaMoE op that is not counted logs a warning when metrics are on, and has no
  series: no line in a chart is not the same as no traffic.
- `mori_gpu_rdma_bytes_total` is all the RDMA the GPU sends through cco and shmem. The charts name
  it EP; CCL, MegaMoE and your own kernels are in it too.
- MegaMoE runs a whole MoE layer in one launch. Its series are `mori_ep_calls_total`,
  `mori_ep_kernel_seconds_total` and `mori_ep_expert_rows_total`, with `op="mega_moe"`. The other
  ranks wait for the one with the most rows.
- GPU to GPU traffic that is not counted still shows in the hardware counters of the
  [GPU links](#gpu-links-hardware-counters-xgmi-netmon).
- `mori_add_device_target()` defines `MORI_ENABLE_METRICS` for a CMake target; pass it yourself in
  other builds.

## One record per call

An EP op with metrics on also keeps a record of each of its last thousand or so dispatches and
combines.
`op.call_records(since=0)` of a v2 op returns the finished ones as numpy columns, one row a call:

| Column | |
| --- | --- |
| `seq`, `op`, `layer`, `tokens` | number of the call, 0 dispatch / 1 combine, the `layer_id=` given to `dispatch`, this rank's tokens |
| `start_us`, `us` | when it started on the GPU's clock, how long it took |
| `sent`, `recv` | tokens by peer rank |
| `arrive_us`, `ready_us` | when each peer's data was in, and when this rank's own was out, from the start. On one node only, and not with `async_ll`; `v2_sdma` has `arrive_us` for its dispatch. NaN otherwise |
| `experts` | the expert ids of N tokens of a dispatch, with `MORI_METRICS_EP_TOKENS=N` |

- It reads host memory only, so any thread may call it at any time, next to a replaying CUDA graph
  too. A call is there once the next one has started. In a graph, `layer` is the one of the capture.
- `MegaMoeOp.call_records()` has a row for each layer call: `seq`, `layer`, `tokens`, `start_us`,
  `us`, `experts`, and `rows`, the token rows each expert of this rank computed.
- **For expert balancing (EPLB)**: `experts` says which experts tokens use together, `sent` and
  `recv` what each link carried. A few thousand tokens of a layer are enough to plan a placement:
  32 dispatches of 8 ranks at N = 16 are 4096.
- **A rank that falls behind**: `mori_ep_peer_wait_seconds_total` adds up how long each rank, done
  with its own part, waited for each peer. The peer that all others wait for is the slow one. From
  the kernels that fill both `arrive_us` and `ready_us`, v1 `IntraNode` and `IntraNodeLL` too.

## Known limits

- A v1 EP op used with several hidden sizes or dtypes: tokens are exact, but its bytes are counted
  at the size of the last Python call. Replaying a captured graph makes no such call. Give each
  size its own op.
- A v1 combine is counted with the latest dispatch of its op. With several dispatches open at once
  (dispatch A, dispatch B, combine A, combine B with routing handles) the combine traffic is wrong;
  the dispatch traffic is right. A v2 combine is counted with the dispatch of its handle, for up to
  127 `snapshot=True` handles open at once; rebuild a handle with `from_tensors(..., call=h.call)`.
- The last EP call before a pause shows within two readings of the counters.
- Bytes a GPU puts on RDMA itself (`mori_gpu_rdma_bytes_total`) show once the kernel that put them
  has ended.
- A process killed by a signal leaves its target file; that target shows down until it is deleted.
- Containers with the same hostname writing to a shared target directory need different
  `MORI_METRICS_HOST_ID`s.
- Custom target files must not add labels named `rank`, `gpu` or `host`.
- A process that exits takes its last few seconds with it: whole-run totals read slightly low.
- GPU colours are fixed for GPU 0–7; matrix rows sort as text (GPU10 before GPU2).
- The hosts and GPUs at the top are those of the MORI metrics: a host that only has hardware
  counters shows under `All` and cannot be picked by itself (several such hosts: one line each,
  none per GPU).
