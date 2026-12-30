# xgmi-netmon

Per-link XGMI bandwidth of AMD Instinct GPUs (MI355X) at 2 ms resolution: recorded locally, shown
in Grafana live or after import. Same approach as ainic-netmon (`tools/netmon`, PR #1000) for the
NICs. A standalone C++17 tool: libc only, no root, no dependency on the rest of mori or ROCm.

GPUs whose scale-up links are UALoE (MI455X) are detected automatically and read from the ifoe
driver's telemetry instead: per network port, 1 s resolution, needs root. Everything about them is
in [MI455X (UALoE links)](#mi455x-ualoe-links); the rest of this file describes MI355X.

| Path | What |
|---|---|
| `src/` | the `xgmi-netmon` binary: `list`, `record`, `import` |
| `tests/` | unit tests (no GPU needed), `gpu_metrics` captures from MI355X, a telemetry snapshot from MI455X |
| `peer_copy_traffic.py` | torch peer copies with known byte counts, to check the numbers |
| `../../examples/monitoring/netmon/` | the VictoriaMetrics + Grafana stack shared with ainic-netmon; `grafana/dashboards/xgmi.json` is this tool's dashboard (data source `netmon-vm`) |
| `../../examples/monitoring/traffic/` | the MORI traffic stack: its dashboard has a row for this tool's counters, per GPU and, for one GPU, per port or link, under the traffic MORI counts itself, and a row of where data waited on an MI455X (data source `mori-traffic-ms`) |

## Build

```
cmake -S tools/xgmi_netmon -B build-xgmi -DCMAKE_BUILD_TYPE=Release
cmake --build build-xgmi -j
ctest --test-dir build-xgmi          # -DXGMI_NETMON_TSAN=ON for a ThreadSanitizer build
```

`build-xgmi/xgmi-netmon` links libstdc++ statically, so it can be copied to other hosts.

Like `ainic-netmon`, it ships in the mori wheel: the top-level CMake builds it
(`BUILD_XGMI_NETMON=ON`, the default; `BUILD_XGMI_NETMON=OFF` leaves it out), and the wheel has
the binary as `mori/bin/xgmi-netmon` with two entry points, `xgmi-netmon ...` and
`mori xgmi-netmon ...` (`mori xgmi-netmon --path` prints the binary's location). Both run the
binary built from this directory, so everything below applies to either. The unit tests run in CI
with those of `ainic-netmon` (`.github/workflows/netmon.yml`).

## Use

```
examples/monitoring/netmon/up.sh /tmp/netmon-data    # shared stack, :8428 + :3000; local disk, not NFS
xgmi-netmon list                                     # GPUs, XGMI port -> peer GPU, link max
xgmi-netmon record -o /shared/exp42/{host} -d 60s    # record only
xgmi-netmon record -o /shared/exp42/{host} --push http://127.0.0.1:8428   # and show live
xgmi-netmon import /shared/exp42/nodeA /shared/exp42/nodeB [--replace]
examples/monitoring/netmon/down.sh                         # keeps the data directory
```

- Run the recorder on the host, not in a container (it reads `/sys/class/drm`). No root needed.
- `{host}` expands to the host id (the full hostname, or `--host-id`). The
  experiment defaults to the name of the parent directory (`exp42`); `--experiment` sets it.
  The output directory may hold the files of other tools (ainic-netmon writes `nic_*`), so both
  tools can record into `-o exp42/{host}`. It must not have `xgmi_*` files: a recording is never
  overwritten.
- `--push` refuses to start if VictoriaMetrics is unreachable or already has data for this
  experiment and host. While recording, a slow or failed push only drops points (counted in
  `xgmi_meta.json`); the recording is never affected. A push gives up after 2 s without progress or
  3 s in total. A request that gave up may have been written in part, so it is never resent:
  re-import the recording with `--replace` for complete data.
- The live push sends about 2 MB/s for 8 GPUs (17 bytes per point). Run VictoriaMetrics on the
  same host or network; a push over a slow link (e.g. an ssh tunnel between sites) falls behind
  and drops points. `record` + `import` works over any link.
- `import` writes the same points as the live push (same code; checked point by point). It
  refuses an experiment and host that already have data; `--replace` deletes their `xgmi_*`
  series first. Imported data becomes visible in VictoriaMetrics after up to ~10 s.
- View: `ssh -L 3000:127.0.0.1:3000 <grafana host>`, open `http://localhost:3000`, pick
  experiment, host and the time range.
- Next to MORI's own traffic metrics: the dashboard of the MORI traffic stack
  ([`examples/monitoring/traffic`](../../examples/monitoring/traffic/README.md#gpu-links-hardware-counters-xgmi-netmon))
  has a row for these counters, sent and received per GPU. Push to its VictoriaMetrics
  (`--push http://127.0.0.1:8429`), or `import --url http://127.0.0.1:8429` the recording there
  as well.

## Output

```
DIR/xgmi.lock         created exclusively: pid, host, start time
DIR/xgmi_meta.json    status (running | complete | failed), host, experiment, GPUs and peers,
                      per-GPU statistics, push statistics, CPU time
DIR/xgmi_gpu<N>.bin   512-byte header (magic XGMINM01, GPU, peers, link max, host, experiment),
                      then records of 22 little-endian u64 (format 2):
                      t0_mono_ns, t1_mono_ns, real_ns, real_err_ns, firmware_timestamp (10 ns),
                      xgmi_read_data_acc[8], xgmi_write_data_acc[8] (KB), pcie_bandwidth_inst
                      (raw; 0 if the GPU has none). Format 1 files (21 u64, no PCIe) can still be imported.
```

A record is written only when `firmware_timestamp` changed. A recording killed mid-write may end
with a partial record; `import` drops it. A recorder that died leaves `status: running`.

## How it samples

- One thread per GPU wakes on the wall-clock grid (multiples of 2 ms in `CLOCK_REALTIME`, like
  ainic-netmon) with `clock_nanosleep(TIMER_ABSTIME)` and `pread`s `gpu_metrics`. It never blocks
  and never allocates: it hands records to a writer thread and a push thread through lock-free
  rings; a full ring drops the record and counts it.
- `gpu_metrics` v1.8 (fixed struct, amdgpu 6.16.6) and v1.9 (self-describing, amdgpu 6.16.13;
  offsets parsed at startup) are supported.

## What the numbers are

- PMFW refreshes `gpu_metrics` every 2 ms. Rate = delta bytes / delta `firmware_timestamp`, not
  host time. A missed snapshot loses no bytes; the interval just gets longer.
- No point for an interval where a counter went down (driver reload) or where the rate is above
  2x the link max (not physical); both are counted.
- `xgmi_write_data_acc` is what a GPU sent on a link, `xgmi_read_data_acc` what it received. Both
  count link bytes, not payload.
- Use the sender's `xgmi_write`. Checked with torch peer copies of known size on n06-21, GPUs 4-7,
  33 isolated random segments of 1-2 s (1-4 pairs at once, 16/64/256 MB blocks):

  | | counter / copied bytes |
  |---|---|
  | one-way copy, sender's `xgmi_write` | 1.1343 ± 0.0003, same for every block size |
  | reverse link of a one-way copy | 0.569 ± 0.001 |
  | both directions copying at once | 1.14–1.43: no fixed factor |
  | receiver's `xgmi_read` / sender's `xgmi_write`, same link | 0.70–1.30 per segment |

  The receiver's `xgmi_read` follows the sender within 0-10 ms when one flow arrives, but when a
  GPU receives several flows at once it can be off by up to 30 % in a 1-2 s window (per link and in
  total; over 60 s each link stays within 1.6 %). Cause unknown. So "received" is computed as what
  the peers' `xgmi_write` sent to the GPU.
- Payload = sent / 1.134 holds only for one-way traffic (1.118 on Crusoe v3-088, a VM with a
  newer driver). One copy ran at 61 GB/s payload; the link max is 72 GB/s per direction.
- Series: `xgmi_bytes`, `xgmi_rate_bytes_per_second` (labels experiment, host, gpu, peer,
  dir = wr | rd) and `xgmi_interval_seconds` (per GPU, with the labels `links` and
  `link_max_bytes_per_second`: the link capacity from `gpu_metrics`, for the dashboard's reference
  lines) and `xgmi_pcie_inst` (per GPU: the raw `pcie_bandwidth_inst` at the end of each interval).
  Point time = wall clock of the read that first saw the snapshot. Both the push and `import` write VictoriaMetrics' `/api/v1/import`
  format, one JSON line per series (as ainic-netmon), so labels are sent once per request.

## MI455X (UALoE links)

An MI455X has no per-link counters in `gpu_metrics`. Its scale-up links are 36 Ethernet ports
(18 stations x 2 network ports, 400 Gbps each: 50 GB/s per port, 1800 GB/s per GPU and direction)
behind the IFoE function next to the GPU (`000N:01:00.1`, driver `ifoe`). The firmware hands the
driver a snapshot of its counters once per second; `xgmi-netmon` maps it read-only from
`/dev/cbl-cfg-ifoe.cfg.<K>` and parses it itself (libc only, as before). `list`, `record` and
`import` pick this path when a GPU has `device/ualink/link_type` in sysfs.

```
sudo xgmi-netmon list                                  # GPUs, telemetry device, ports, port max
sudo xgmi-netmon record -o /shared/exp42/{host} -d 60s [--push http://127.0.0.1:8429]
xgmi-netmon import /shared/exp42/nodeA --url http://127.0.0.1:8429 [--replace]   # no root
```

- `:8429` is the VictoriaMetrics of the MORI traffic stack (`examples/monitoring/traffic`), whose
  dashboard shows these GPUs: sent and received per GPU and, for one GPU, per network port, and
  in a row of its own where data waited (below). `xgmi.json` of the netmon stack (`:8428`) shows
  none of the `ualoe_*` series.
- The devices are root-only (mode 0600). Under sudo, `record` opens them, then switches back to
  the calling user for good before it creates any file: the output belongs to that user. Opening
  and mapping the device changes nothing in the driver or firmware.
- **Resolution is 1 s**, set by the firmware, not by `--interval-ms` (which only says how often to
  look for the next snapshot, default 50 ms). A burst shorter than a second is averaged over it:
  a 219 GB copy that the benchmark reported at 1630 GB/s shows as 235 GB/s for one second.
  `ifoe` 0.3.1 cannot make it shorter: the firmware tells the driver the period of its snapshots
  (`MC_CMD_IFOE_TELEMETRY_SELECT`, which takes the categories and nothing else), the driver has
  no call that sets it, and it offers no other way to read these counters. What happens within
  a second shows in the counters of [where data waited](#where-data-waited): they count clock
  cycles, so a second in which a GPU was held back for 300 ms says so.
- Counters are per port, not per peer GPU, and there is no GPU-to-GPU matrix: the traffic of one
  GPU pair spreads over all 36 ports of the sender (evenly, within 1.5 %), so a port does not
  belong to a peer.
- Output: `DIR/xgmi_ualoe_gpu<N>.bin`, a 1024-byte header (magic `XGMIUA01`, GPU, ports with
  their station and network port, port max, host, experiment), then one record per snapshot of
  little-endian u64: `t0_mono_ns, t1_mono_ns, real_ns, real_err_ns, gen, firmware_ms`, then 28
  values per port (named in `port_fields` of `xgmi_meta.json`; what a station counts is in the
  values of its port 0): 8 KB per GPU and second. `xgmi.lock` and `xgmi_meta.json` as above,
  with `"links": "ualoe"`. A recording made when there were 15 values per port still imports;
  it has no series of where data waited. Not the other way round: an `xgmi-netmon` from before
  refuses a recording with 28.
- Series (labels experiment, host, gpu), rate = delta / delta firmware time:

  | Series | Labels | What |
  |---|---|---|
  | `ualoe_bytes`, `ualoe_rate_bytes_per_second` | station, netport, dir = tx \| rx | bytes on the wire per port, headers included |
  | `ualoe_class_bytes`, `ualoe_class_rate_bytes_per_second` | class = req \| res, dir | per GPU, by traffic class: req carries writes and read requests, res carries read data and acknowledgements |
  | `ualoe_events` | station, netport, kind | per interval: `fec_corrected`, `fec_uncorrected`, `rx_dropped`, `tx_pause`, `rx_pause`, `tx_xoff`, `rx_xoff` |
  | `ualoe_xoff_delay` | station, netport | per interval: how long packets were delayed because of XOFF, in the firmware's unit |
  | `ualoe_port_status` | station, netport | 0 = link up, no fault; else the firmware's fault flags |
  | `ualoe_station_cycles` | station, kind | per interval: the clock cycles in which data waited in a station, by kind ([below](#where-data-waited)) |
  | `ualoe_station_interval_cycles` | station | per interval: all clock cycles, to divide the above by |
  | `ualoe_interval_seconds` | ports, port_max_bytes_per_second | per GPU: the interval each point covers |

  `import --replace` and the check for existing data cover `xgmi_*` and `ualoe_*` series alike.
- Checked on a 4-GPU tray with mori CCO peer copies of known size (GPU 0 to GPU 1, 4 GiB
  messages, slope over 200 GiB):

  | | data direction: wire / copied bytes | reverse direction |
  |---|---|---|
  | put (SDMA or LSA) | 1.074 | 0.035 |
  | get (SDMA or LSA) | 1.137 | 0.070 |

  The sender's tx equals the receiver's rx to 4 digits, the uninvolved GPUs stay at 0, an idle
  GPU shows 0.5–2.4 kB/s. A put travels in class req, the data of a get in class res. A recording
  of one such copy gave 1.0742, and the live push and `import` wrote the same 44 280 points.
- CPU: 0.002 core for 4 GPUs (measured before the counters of where data waited were added).
- Not in any dashboard yet: the traffic classes, the FEC and drop events and the port status.
  Not measured yet: the factors for small messages and for traffic in both directions at once,
  and whether reading the telemetry affects a running workload.
- Compute partition modes (DPX, QPX, CPX) are not tried on hardware. By the source of amdgpu
  7.1.0 they change nothing here. A GPU has eight cards in sysfs in every mode, SPX included: its
  PCI function and seven platform devices `amdgpu_xcp_<N>`, each with a `ualink` directory. The
  mode only decides in which of the seven the files of that directory show (`link_type` among
  them): those of the partitions in use. `xgmi-netmon` takes the cards that are PCI functions.
  So it finds the same GPUs with the same telemetry devices, numbered as MORI numbers them (by
  the cards with `xgmi_device_id`, which only the PCI function has), and the counters are those
  of the whole GPU, whatever its partitions. The unit tests check this on sysfs trees of the
  four modes built after the driver source; the SPX tree is the one of a real tray.
- Written against `ifoe` 0.3.1 (telemetry header version `0x1020000`), the only version seen so
  far. The version is not checked: the counters are located through the snapshot's own
  descriptors, and a snapshot that does not parse is an error.

### Where data waited

The bytes per second say how much a GPU sent, not whether it had more to send. For that the
firmware counts, in each station (a GPU has 18, each with two of its network ports), the clock
cycles in which data waited. `xgmi-netmon` records ten of these counters and writes what each
added in an interval as `ualoe_station_cycles`, by `kind`:

| kind | the firmware's counter, after `IFOE_TELEM_ID_IFOE_` | cycles in which |
|---|---|---|
| `tx_write_data_full` | `SDP_TX_PACK_ORIG_DATA_EB_FULL` | the buffer that takes the data the GPU writes to its peers was full: the GPU had to wait |
| `tx_read_data_full` | `SDP_TX_PACK_RD_RSP_EB_FULL` | the same, for the data its peers read from the GPU |
| `tx_valid`, `tx_stall` | `TX_ENCAP_VALID_EGRESS_XRSEC`, `TX_ENCAP_STALL_EGRESS_XRSEC` | a beat of data (up to 64 bytes) went on to the encryption block in front of the ports; was ready and not taken |
| `rx_request_stall`, `rx_response_stall` | `SDP_RX_UNPACK_REQ_CYCLES_STALLED`, `..._RSP_CYCLES_STALLED` | received requests (writes, read requests) and responses (read data, acknowledgements) waited to go on to the GPU, for whatever reason |
| `rx_request_held`, `rx_response_held` | `SDP_RX_UNPACK_REQ_CYCLES_STALLED_CNT`, `..._RSP_CYCLES_STALLED_CNT` | ... because the GPU did not take them (no credits on the station's interface to the GPU, or no free tags) |

- Share of the time = the cycles of a kind / all cycles, both added up over the stations of a
  GPU. The firmware does not count all cycles. It counts those in which a buffer was full and
  those in which it was empty (`..._EB_EMPTY`, recorded too), and a buffer that is not in use is
  empty in every cycle. So `ualoe_station_interval_cycles` is full + empty of the write data
  buffer or of the read data buffer, whichever is more. That is exact while a GPU only writes or
  is only read from in the interval. When it does both, it is too low by the cycles in which the
  buffer with fewer of them was partly filled, and the shares are too high by as much.
- The dashboard of the MORI traffic stack has a row of these shares per GPU: writes (the sending
  GPU held back, `tx_write_data_full`; held up by the receiving GPU, `rx_request_held`), reads
  (`tx_read_data_full`, `rx_response_held`), and `tx_stall`. A sender that is held back while
  its receiver holds nothing up is limited by the links between them rather than by the
  receiving GPU.
- Flow control of the ports, in `ualoe_events`: pause frames sent and received (`tx_pause`,
  `rx_pause`: 802.3x and per priority) and what the firmware calls the "count of time XOFF was
  applied" to what a port sends and receives (`tx_xoff`, `rx_xoff`: the request and the response
  queue together). `ualoe_xoff_delay` is its "amount of time a packet transmission was delayed
  due to XOFF"; the firmware's header gives no unit. All are in one chart of that row.
- What the telemetry capture in `tests/fixtures` says (one snapshot of a tray that had been up
  3.6 days, so these are totals): the read data buffer of every station was empty in 1.8393e9
  cycles per second of the firmware's time and full in 1 to 5 cycles in all (the 18 stations
  agree to 1e-6), which is about the rate of the station's clock. A station put 63.2 bytes on
  the wire per `tx_valid` cycle. Per `tx_valid` cycle its write data buffer was full in 0.76
  cycles and partly filled in 0.19, and `tx_stall` was 0.02. Of `rx_request_stall` 89–92 % were
  `rx_request_held`, of `rx_response_stall` 0.3–0.4 %. No XOFF on any port; 0.16 to 6.8 million
  pause frames sent per port, none received.
- Not done yet: comparing these counters with traffic of a known shape (a sender that its links
  hold back, a receiver that is slow). What they mean is taken from the firmware's header
  (`ifoe_telemetry.h` of the driver) and from that capture; the recording, the import and the
  dashboard were checked with the capture and with made-up recordings. How high
  `tx_write_data_full` gets when the links are the limit is therefore not known; it need not be
  100 %, since a buffer that is being drained is not full in every cycle. That the counters of
  the three parts of a station (the buffers, the encapsulation, the unpacking) count cycles of
  one clock is assumed; the 0.76 + 0.19 cycles with data in the buffer per beat sent fit it.

## Dashboard

Open it in Grafana through Dashboards, folder `netmon`, `xgmi-netmon` (the home page of the shared
stack is the NIC overview, which does not link to it). `xgmi.json` is written by hand, not
generated: edit the JSON itself.

Pick experiment, host, GPU and two variables:

- **resolution**: the finest bin of the time charts (auto = 6 ms, 10 ms, 100 ms, 1 s, 5 s; the data
  itself is 2 ms, coarser bins average more).
- **average window**: what the tiles, tables, matrix and bars average over: the selected range, or
  only the last 1 s / 10 s / 1 min before its end (for live use, where the range is minutes long).

Top to bottom:

![Tiles, GPU overview table, sent matrix and the bars of sent and received per GPU](../../examples/monitoring/netmon/images/xgmi_summary.png)

- Tiles: Total Sent, Total Util (share of the capacity), Busiest Sent and Busiest Received (the GPU
  with the highest average sent / received bandwidth in the window; received = what the peers sent
  to it), Busiest PCIe (the GPU with the highest average PCIe traffic; reads and writes added,
  because `gpu_metrics` has one total; the unit of the raw value is not documented and is taken
  as 0.1 MB/s per count, an estimate, so it is an order of magnitude) and Last Data (the newest sample within the hour or the selected range before its end, whichever is
  longer; Live while it is at most 10 s old; otherwise its age in
  seconds, yellow from 10 s and red from 30 s: the recorder or the push stalled, or it is a
  recording and this is how old it is. While recording the age moves between about 2.6 and 4.4 s,
  because the recorder pushes once per second and VictoriaMetrics makes new data searchable about
  every 2 s, so it is not shown as a number; in the first 6-10 s of a recording it shows no data, because VictoriaMetrics needs
  that long to make a new series searchable).
- GPU overview table (like rdmatop's device table): per GPU the average sent and received
  bandwidth, each also as a bar of the GPU's capacity (links x link max), the coverage (the share
  of the window with valid sampling intervals; below 100 % the numbers cover only part of the
  window; under 1 % is shown as <1 %) and a wide trend of the sent bandwidth (the other columns have a fixed width, the trend
  takes the rest). Bar colours as
  in rdmatop: under 5 % grey, 5-40 % dim green, 40-70 % green, 70-85 % yellow, from 85 % red.
- Sent matrix: row GPU -> column GPU, coloured in the same five steps as the util bars, as shares
  of one link's 72 GB/s (xgmi link width 16 x speed 36 Gbps, from `gpu_metrics`): under 5 % grey, up to
  40 % dim green, 70 % green, 85 % yellow, above that red.
- Sent and received per GPU as bars (average GB/s).

![Sent GPU to GPU over time, sent per GPU, and the row of GPU 0 with its links](../../examples/monitoring/netmon/images/xgmi_links.png)

- Sent GPU -> GPU over time, and sent per GPU.
- One row per GPU: the sent bandwidth to each peer over time with the 2 ms peak (red dashed), and
  a link table (one row per link: sent, share of one link's capacity, 2 ms peak, trend).
- Diagnostics: the longest sampling interval per GPU.

The screenshots are from an MI355X node with 8 GPUs, live, recorded with `--interval-ms 100`
instead of the default 2 ms: the peak there is the highest 100 ms interval, and the dashboard's
peak labels were changed to say so.

All panels use the senders' `xgmi_write`; received is what the peers sent to the GPU. The time
charts are steps: a point is the average of the bin that ends at it, so the value is drawn over
that bin, not as a slope between points. The grey dashed lines are the capacity of one link and of
all links of a GPU, read from the `links` / `link_max_bytes_per_second` labels (data recorded
before they existed has no reference lines, no util bars and no total util). The average panels
use exact milliseconds (`${__range_ms}ms`; Grafana's `$__range` is whole seconds and would cut the
start).

The dashboard of the MORI traffic stack (`examples/monitoring/traffic`, data source
`mori-traffic-ms`) shows the same counters per GPU, MI455X included, under the traffic MORI counts
itself: see its README.

## Measured on n06-21 (MI355X, 8 GPUs, idle)

| | |
|---|---|
| snapshots per GPU | 489–497 per s (500 is every PMFW snapshot) |
| intervals > 3 ms | 0.02 %–1.1 % per 6–30 s run (0.0–0.1 % on Crusoe v3-088, v1.9) |
| read start after the grid point | ~55 µs on every GPU |
| CPU | 0.46–0.64 core kernel time (the sysfs reads), 0.05 core user; 0.12–0.18 core user with `--push` |
| live push | 1.97 MB/s, 17.4 bytes per point |
| live push vs import | 232 series, 3 435 398 points, identical |

## Known limits

- KB = 1024 bytes is assumed; it cannot be separated from the 1.12x link overhead with this test.
- The effect of reading `gpu_metrics` every 2 ms on a running workload is not measured yet.
- Point times are read times: up to ~2 ms after the snapshot.
- PCIe: `pcie_bandwidth_inst` is a total of both directions, with no H2D / D2H split, and its unit is
  not documented (0.1 MB/s per count is an estimate from three points, about 6 % error). An idle GPU
  shows about 7 MB/s. Recordings made before this field was added show N/A.
- The stack (`examples/monitoring/netmon`, from the ainic-netmon change) uses `docker run`, listens
  on 127.0.0.1 only, and Grafana allows anonymous admin: do not expose it. `up.sh` copies the
  Grafana files into the data directory, so copy `xgmi.json` there again after editing it.
- `import` also reads `gpu<N>.bin`, the file name of the first version.
