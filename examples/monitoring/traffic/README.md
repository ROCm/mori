# MORI traffic dashboard: IO and EP in Grafana

A Grafana dashboard for the traffic metrics every MORI process exports (`mori_io_*`,
`mori_ep_*`, `mori_gpu_rdma_*`), and a Prometheus + VictoriaMetrics + Grafana stack to run it.

**MORI traffic overview: IO and EP** shows IO and EP on the same links and time axis (do they
take turns or overlap), per-GPU rates, the GPU links as the hardware counts them and where data
waited in them, NIC send wait, GPU-to-GPU (XGMI) and NIC-to-NIC (RDMA) mesh tables, EP bytes /
time per call and IO bytes / time per transfer.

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
| `MORI_METRICS_ADDR` | Address to listen on (default all interfaces) |
| `MORI_METRICS_HOST_ID` | `host` label instead of the hostname |
| `MORI_METRICS_SAMPLE_EP`, `_IO` | Count one call in N, N-fold (default 1 = all, 0 = none) |
| `MORI_METRICS_INTERVAL_MS` | How often counters are read (default 1000; 1 with a push URL) |
| `MORI_METRICS_PUSH_URL` | VictoriaMetrics URL: push every sample, millisecond resolution |

Building with `BUILD_METRICS=OFF` removes the counting code entirely. Cost and accuracy are
measured in [`docs/METRICS_PERF.md`](../../../docs/METRICS_PERF.md).

## Data sources

| Data source | Resolution | How |
| --- | --- | --- |
| `mori-traffic` | one point per scrape (default 5 s) | Prometheus scrapes each process's `/metrics` |
| `mori-traffic-ms` | 1 ms | processes push to VictoriaMetrics (`MORI_METRICS_PUSH_URL=http://<host>:8429`) |

For millisecond data, pick `mori-traffic-ms` and zoom to a few seconds. Points arrive once a
second, so end the time range a couple of seconds back. Pushing costs about 7–11 % of a core
and 0.5–1 MB/s per process; put VictoriaMetrics close to the jobs.

## Switches

The first two rows are buttons, not charts. They act on every running process and need the
gateway `traffic.sh up` starts ([`sampling_gateway.py`](sampling_gateway.py)). The button in
effect has a ring.

- **Metrics sampling** (`1/1`, `1/8`, `1/64`, `1/100`, `off`, for EP and for IO): count one call
  in N, N-fold, so the charts keep the same scale and the counting costs less. Same as
  `./traffic.sh sampling ep=8 io=64`, `POST /sampling?ep=8` on a process, or
  `mori.metrics.set_sampling(ep=8)`. All ranks sample the same dispatches, so give every rank
  of an EP job the same EP period (and metrics on every rank or none): a rank whose same-node
  peer does not count a dispatch reads no `rx` from it. Per-NIC RDMA bytes are never sampled.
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
  rises and falls with how often EP runs.
- **Mesh tables**: rows send, columns receive. XGMI: one table per host, GPU by GPU. RDMA: one
  table per host pair, NIC by NIC. Each cell is IO + EP.
- An IO transfer is counted once, by the process that started it, with both ends in its labels.
- EP inter-node counts a token once per hop (RDMA to the other node, then XGMI).
- Not counted yet: EP AsyncLL, the gfx125x intra-node kernels, KIWI (only their RDMA bytes).

## GPU links: hardware counters (xgmi-netmon)

The row "GPU links as the hardware counts them" shows what each GPU sends and receives on its
scale-up links, from the counters of the hardware: the XGMI links of an MI355X (read every 2 ms)
or the UALoE network ports of an MI455X (one snapshot per second). Two charts per GPU, sent and
received, and under them two charts of one GPU, link by link. MORI does not read the counters
itself; [`xgmi-netmon`](../../../tools/xgmi_netmon/README.md) records them on each host and
pushes them to the VictoriaMetrics of this stack:

```
xgmi-netmon record -o /shared/exp42/{host} --push http://127.0.0.1:8429       # MI355X; until Ctrl-C
sudo xgmi-netmon record -o /shared/exp42/{host} --push http://127.0.0.1:8429  # MI455X needs root
xgmi-netmon import /shared/exp42/nodeA --url http://127.0.0.1:8429            # or after the run
```

- From other hosts: start the stack with `TRAFFIC_VM_LISTEN=<an address of this host>` and push
  to that address (no authentication: let only those hosts reach it), or `import` afterwards.
- The `host` label must be the one MORI uses (the hostname; `--host-id` where the jobs set
  `MORI_METRICS_HOST_ID`). GPU numbers are MORI's, so the host and GPU picked at the top apply to
  this row too. Lines as in the charts above: one per host where several hosts have counters,
  one per GPU, in its colour, where one host has.
- **One GPU, link by link**: click a GPU's line in a chart per GPU, then the link in the box
  that opens (or pick the GPU at the top, **Link detail: GPU**). The two charts below then show
  that GPU alone: a line per network port on an MI455X (18 stations of 2 ports; the counters are
  per port, not per lane), a line per XGMI link on an MI355X, named by the GPU at its other
  end. `All` shows the ports or links of all selected GPUs.
- The row reads the data source `mori-traffic-ms`, whichever is picked at the top, and does not
  follow **Rate window**: a point averages over one step of the chart, at least 6 ms on XGMI and
  2 s on UALoE.
- These are link bytes, headers included, of everything on the links, MORI or not: against the
  payload above, 1.1–1.6× on XGMI and 1.07–1.14× on UALoE (one-way copies of large messages).
  On XGMI, received is what the peers sent to the GPU.
- The limit is a row of the legend, not a line: what the links of one GPU (of a host's GPUs
  with several hosts; of one UALoE port) carry in one direction, as the hardware reports it.
  Drawn, the 1.8 TB/s of an MI455X would leave traffic of MB/s or a few GB/s flat at zero.
- Recordings of one host that overlap in time are averaged, not added up.
- The GPU-to-GPU table and the peaks per link of an MI355X: `xgmi-netmon`'s own dashboard, in
  the [netmon stack](../netmon/); `import` the recording there as well.
- **Where data waited** (MI455X only): the row under it, "GPU links: where data waited", shows
  per GPU the share of the time in which data waited in the GPU's stations (a station has two
  of its network ports). The firmware counts the clock cycles with the bytes, and `xgmi-netmon`
  records them in the same recording. Writes: the sending GPU was held back (the buffer that
  takes its data was full), and the receiving GPU held them up (it did not take what arrived).
  Reads: the same two, for the GPU read from and for the reading GPU. Sending: data was ready
  for the ports and not taken. Flow control: pause frames and XOFF on the ports, per second.
  The bytes are averages over the firmware's second; these are shares of it, so a GPU that was
  held back for 300 ms of a second shows 30 %. Lines, data source and steps as in the row
  above. How the shares are computed, and what is not checked against traffic yet:
  [xgmi-netmon's README](../../../tools/xgmi_netmon/README.md#where-data-waited).

## NIC send wait (InfiniBand)

"Send wait per NIC" shows the share of the time a NIC port had data to
send and sent none because the switch gave it no credits: the NIC is queueing, even when its
average rate is far below the link speed. It is the port's `PortXmitWait` counter, which MORI
does not read itself; [`ib_port_exporter.py`](ib_port_exporter.py) serves it as one more target:

```
python3 ib_port_exporter.py --list                      # on each host: its ports, as lines for --ports
python3 ib_port_exporter.py --addr 0.0.0.0 --ports ports.txt  # on one host with perfquery; port 9390
TRAFFIC_TARGETS=...,node-a:9390 ./traffic.sh up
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
source's scrape interval to match Prometheus. The two rows of the hardware counters need
VictoriaMetrics as a data source with the uid `mori-traffic-ms`
([`traffic.yml`](grafana/provisioning/datasources/traffic.yml)).

## Known limits

- A process killed by a signal leaves its target file; that target shows down until it is deleted.
- Containers with the same hostname writing to a shared target directory need different
  `MORI_METRICS_HOST_ID`s.
- Custom target files must not add labels named `rank`, `gpu` or `host`.
- A process that exits takes its last few seconds with it: whole-run totals read slightly low.
- GPU colours are fixed for GPU 0–7; matrix rows sort as text (GPU10 before GPU2).
- The hosts and GPUs at the top are those of the MORI metrics: a host that only has hardware
  counters shows under `All` and cannot be picked by itself (several such hosts: one line each,
  none per GPU).
