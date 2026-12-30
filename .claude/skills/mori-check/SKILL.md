---
name: mori-check
description: >-
  Diagnose hosts that run, or should run, MORI over AINIC (Pollara) NICs: whether one host or a pair is configured
  correctly (NIC firmware and links, RDMA, PFC / DSCP / DCQCN, GPU access, kernel options), and why a job is slow or got
  slower while the configuration looks fine. Changes a host only with `mori setup`, after the user confirmed the values.
  Use when the user asks whether machines can run MORI, when a MORI job fails to start, hangs or errors across nodes, or
  when EP or KV transfers slow down.
---

# Diagnose MORI hosts

The tools report facts. You form the hypotheses, pick the next check, and say how sure you are. The path of the
diagnosis is yours to choose. What you were allowed is not yours to widen: which hosts, and what you do to them.

## Rules

Only connect to hosts the user named. What you may do there depends on what it does to the host:

| | Commands | Effect on the host | You |
|---|---|---|---|
| Read | `mori check ... --json` without `--traffic`, every `summary`, `mori schema`, `mori setup --dry-run`; plain reads such as `cat /sys/...`, `ethtool -S`, `ip route get`, `ip -br addr` | None. `rdma.register` registers 4 KB on each NIC and frees it, `rdma.connect` sends five 4 KB messages per NIC pair | Run it |
| Record | `mori record`, `ainic-netmon record`, `xgmi-netmon record` | No traffic, no change. Polls the NIC firmware ~500 times/s per NIC (XGMI: reads `gpu_metrics` every 2 ms); the effect on a running job is not measured | Say what you record, on which hosts and for how long, then run it with `--yes`. Do not wait for an answer. On shared hosts too |
| Load | `mori check ... --traffic`, `mori check [PEER]` without `--json`, perftest, benchmarks | Saturates the NICs for minutes and slows every job there | Everyone who uses the hosts has to agree. Run it, and say so, only if the user said that these hosts are theirs alone and may be loaded, or that everyone else there agreed. Otherwise ask the user first |
| Change | `mori setup`, `source $(mori setup --path)` | Rewrites the QoS and DCQCN of every NIC of one vendor, for all users of the host, and switches every port on, also one that was switched off on purpose | Only after the user confirmed the values and agreed, each time: see "Changing the configuration" |
| Other changes | `nicctl update`, `dcb`, `sysctl`, drivers, firmware, user groups | | Never. Give the user the command and what it affects |

- **Whether hosts are the user's alone is for the user to say, and matters for load only.** The tools cannot tell:
  `nic.idle` is one second and does not say whose traffic it saw. "Test the bandwidth" does not say it. Before any
  load, read `gpu.idle` and `nic.idle` of every host in `mori check PEER --json`: if they show someone else's process,
  or traffic nobody explained, name them and ask, whatever was said before.
- **`--yes` is not consent.** Without it, recording and load start nothing and stop with `confirmation_required`: a
  wall against mistakes, not a way to look. The table decides whether you pass it; trying again does not.

In a result, `next` is a suggestion. You may leave it, but not go past its `run_by`, nor run its `cmd` on another host:

| `run_by` | You |
|---|---|
| `agent` | Run it |
| `notify` | Record: say so and run it |
| `ask_first` | Load, as above. Results saved by older versions mark `mori check PEER` so: it is a load test too |
| `confirm_config` | Change, as above |
| `human`, or a value you do not know | Never you. It goes under "For you to run" |
| none (results saved by older versions) | What the rules above say of the command itself. A command they do not list is not yours to run |

`exec_on` is the host the command has to run on, named as in `hosts`; `targets` are the other hosts it acts on;
`requires` is what `exec_on` must have installed. Started elsewhere, `mori check B --json --traffic` tests another pair
and `mori setup` reconfigures another host. So run it on `exec_on` only: over ssh if that is not this host (compare
with `hostname`), the user named it, and it has what `requires` lists (`ssh HOST command -v mori`). If not, it goes
under "For you to run", with the host. Without `exec_on` the tool cannot tell which host is meant: ask.

## Commands

| Command | Answers |
|---|---|
| `mori check --json [--only ID,...]` | This host only. `--only qos` runs a group, `--only qos.pfc` one check |
| `mori check PEER... --json` | This host and its peers, compared, and `rdma.connect`: which NICs reach each other (five 4 KB writes per NIC pair, no load), from this host to the peer. Needs ssh; the peers need `python3` and perftest, not MORI |
| `mori check A B --no-local --json` | A and B only, writes from A to B. For another pair of hosts, or for the other direction |
| `mori check [PEER...] --qps --json` | Also the DSCP of every open connection, and which hosts they go to. Run it while the job runs |
| `mori check [PEER] --json --traffic --yes` | Load. Also `latency.inter`, `rdma.atomic`, `bw.inter` from this host to the peer, and `bw.intra` between the NICs of this host only. **Saturates the NICs for minutes.** Only GPU memory is judged for speed, between NICs of the same number, one pair at a time: below 300 Gb/s is a `fail`. The other numbers are from up to 8 pairs at once, which share NICs and switch ports: they say who works, not how fast a pair is (between two healthy hosts, some pairs showed half the speed of the others in 8 of 10 runs). A NIC that is slow in all of its pairs is a `warn` (`slow_nics`), one that fails in all of them a `fail` (`failed_nics`) |
| `mori check --from-json a.json b.json --json` | The same comparison from saved `mori check --json` output, when ssh is not possible |

**`mori check [PEER]` without `--json`, `--only`, `--qps`, `--no-local` or `--from-json` is the old full check: load.**
It, too, stops without `--yes`.
`--json` prints JSON to a pipe; on a terminal it prints text and writes `./mori-check-<time>.json`. With `--out FILE`
the JSON goes to that file, never over an existing one, and the text to stdout. Exit status: 0 pass or warn, 1 fail,
3 incomplete; 2 wrong use, 5 a bug in the tool.

With `--json` an error is one JSON object on the last line of stderr: `{"error": {"kind", "message", "hint"}}`.
`mori schema [COMMAND]` lists options, output fields and error kinds; `"mutating": false` marks what only reads.

| Command | Answers |
|---|---|
| `mori record PEER... --duration 30s [--no-local] --yes` | Record. The NIC counters of all hosts at once, and the summary. It says if someone is recording there already |
| `ainic-netmon-report summary DIR... --json` | Rates, congestion and retransmissions per NIC, `retx_events` (sender) and `seq_gap_events` (receiver): when, on which NICs together. `--bins 1` adds a time series; `--nics`, `--window 10,20` narrow it |
| `xgmi-netmon record -o DIR -d 30s --yes` | Record. The XGMI links of this host's GPUs. No root |
| `xgmi-netmon summary DIR... --json` | GB/s (bytes, not bits) per GPU and link: average, p99, 10 ms peak, share above 80 % of the capacity. `--bins 1`, `--window 10,20` as above |
| `mori setup --dry-run [--config FILE]` | What `mori setup` would write on this host: the vendor, its NICs, the ports and their state, the values, which of them differ from now (AINIC only), the commands. Changes nothing |
| `mori setup [--config FILE]` | Change. Writes them |

Without MORI installed, in the source tree: `tools/env_check.sh [PEER...] --json`,
`python3 tools/mori_probe.py --record --binary <built ainic-netmon>`,
`python3 tools/netmon/report/ainic_netmon_report.py summary`, `bash tools/env_setup.sh --dry-run`.

## Reading the status

| Status | Meaning |
|---|---|
| `pass` / `warn` / `fail` | Checked |
| `skipped` | Could not be checked; `reason` says why. **Unknown, not fine** |
| `not_run` | Left out on purpose, such as anything that needs traffic |
| `blocked` | Pointless until the checks in `blocked_by` are fixed |

`verdict: incomplete` means nothing failed but something was `skipped`: asked "can it run?", answer "not known yet",
and what is missing. A `fail` can hide gaps too: always read every `skipped` and `blocked` check; with several hosts
`unchecked` lists them. `no_root` means `nicctl` needs passwordless sudo: ask the user for the command in `next`, and
feed the saved files of both hosts to `--from-json` (it cannot give `rdma.connect`). Where a host's `as_root` is true,
its `gpu.access` and `host.memlock` say nothing about the job's user. A saved result says what was true at `time_utc`:
repeat the read-only checks before you rely on it or follow its `next`. An `env` in `next`, also on a `pass`
(`qos.sl_tc`), is for the job to set: pass it on. Where you read the facts differently than the tool's `status`,
report both.

A `pass` on both hosts does not cover the switch: its PFC and DSCP mapping cannot be read from a host.

## A. Can these hosts run MORI?

1. Run `mori check PEER... --json`, with `--no-local` if this host is not one of them. `rdma.connect` goes one way,
   from each host to those named after it: the hosts in the other order (`mori check B A --no-local --json`) test the
   way back. Run that too: a job sends both ways. If a host is unreachable, report the ssh reason first and still
   use the other host's results.
2. Start from the lowest layer that failed: ssh, then `nic.*` / `rdma.*`, then `rdma.connect`, then `qos.*` /
   `dcqcn.*` and `compare.*`. Failures above it may only be consequences. Report every independent failure: a QoS or
   DSCP mismatch loses packets under load, but does not stop a connection, so it does not explain `rdma.connect`.
   `rdma.register` with `ENODEV` means that the driver gave up on that NIC, though its port is ACTIVE. It explains every
   other failure of that NIC, and `mori setup` does not help: `known-issues`, Issue 11.
3. Read `rdma.connect` by its pattern. Active ports only prove the link to the switch: without a `pass` here, never say
   that the hosts are connected.

   | `rdma.connect` | Suspect |
   |---|---|
   | `fail`, every pair | Routing between the two hosts, or the network. `RTR` in the error: the peer's address was not resolved |
   | `fail`, and the error is the NIC's own: `allocate MR`, `create CQ` or `QP`, `get context for the device` | That NIC or its host, not the network: `rdma.register` and `host.memlock` there |
   | `fail`, every pair with one NIC | That NIC, its route, or its switch port. Run the other direction too. If it fails only as the receiver, small ACKs reach it and 4 KB does not: compare the MTU |
   | `warn`, only NICs of the same number work | Rail-only network, by design or for lack of routes. MORI-EP v1 needs all pairs, so for a job that hangs across hosts this **is** a likely cause. Only the network's owner can change it; `MORI_RDMA_DEVICES` with one and the same NIC on every host can test the theory, but is no fix |
   | `skipped` | Unknown, neither working nor broken: `no_perftest` or `test_failed` |

   `next` has the route to look up, or names the NIC that failed by itself. The network's owner can check the switch.
4. Read `evidence`: one NIC out of eight is a different problem from all eight. `mori setup` has no per-NIC mode.
   A port that is not `ACTIVE` with `Disabled` is often switched off on the host; `Polling` points at the cable or
   switch. Until one NIC is repaired, a job can leave it out with `MORI_RDMA_DEVICES=^ionic_2` on every host
   (`ionic_0,ionic_1` lists the ones to use); say that this is untested for their job.
5. Look up the firmware, driver and kernel versions in `facts` in the `known-issues` skill, installed next to this
   one (`../known-issues/SKILL.md`). If it is not there, say that they were not looked up.
6. If everything passes, say that the NICs reach each other, one way or both as tested, but that bandwidth and GPU
   memory were not tested:
   `mori check PEER --json --traffic` tests them from the host it runs on to the peer, so for both directions run it
   on each host (load: see the rules).

## Changing the configuration

A failed `qos.*` or `dcqcn.*` check, or `compare.*`, suggests `mori setup` with `run_by: confirm_config`. Which DSCP and
priority are right is decided by the switch, which you cannot read: so the user confirms the values, every time. "Fix
whatever you find", said earlier, is not that.

1. The host is `exec_on`. Without one (`compare.*`), ask which host differs from the switch, and which DSCP and
   priority the switch keeps lossless.
2. Run `mori setup --dry-run` there and show the user what it lists, not a summary: the vendor (the one with the most
   RDMA devices, not always AINIC), the NICs, the values, what they change (`now -> after`), every port it would
   switch on, and that running jobs lose their lossless class meanwhile. For AINIC the values are in
   `~/.mori/mori.conf` on that host. To change one, copy the template the dry run names, if the file is not there yet,
   set what the user told you, and show the dry run again.
3. Run `mori setup` once the user confirmed these values for this host and agreed; nothing else counts. If the dry
   run is not fresh by then, repeat it first: it must still list the same.
4. Repeat the failed checks (`mori check --json --only qos,dcqcn,rdma.link`; for `compare.*` the whole
   `mori check PEER --json`) and report what changed. The job has to set the `env` of `qos.sl_tc` itself: `mori setup`
   only prints it, and sourcing the script for it is a second setup. For another vendor than AINIC, say that nothing
   here can check the result.

## B. The configuration is fine, but the job is slow

There is no fixed order; let each result choose the next step.

1. Pin the symptom down: which step, on which node, since when, compared with what? What else uses these NICs or GPUs?
   Ask for step times. EP waits for its slowest rail, so one slow NIC can slow every step.
2. Run A first, unless it was just done. It is cheap, and a wrong traffic class looks like a slow job.
3. Run `mori check PEER... --qps --json` while the job runs. It shows the class the connections really use, and every
   host they go to: one you did not check may matter. If the job is stopped, `mori check PEER --json --traffic`
   measures instead (load: see the rules).
4. Say so, then `mori record` on every node involved **while it is slow**, and once while it is fine if possible.
   Without a baseline you can only compare NICs with each other.
5. Compare the NICs in the summary, then always look at `--bins` too: totals and averages hide bursts.
   The counters do not say whose traffic it is (EP or KV); match the times with the job's log.
   `ibdev` links a netdev to the names in `mori check`: `benic1p1` need not be `ionic_0`. A host's `not_recorded`
   with `source: ipc` means the recorder was not root: the RDMA counters are complete, and the `frames_*` totals
   (pause, CRC) hold over the whole recording, but they refresh only every ~5 s and are `null` in a short `--window`.

| What you see | Suspect | Next |
|---|---|---|
| Retransmissions or ACK timeouts on one NIC | That rail: cable, port, or switch port, at either end | Port error counters on both ends (below) |
| Retransmissions on many NICs, at the same moments | Loss in the fabric: incast into one receiver, QoS mismatch, or a lossy class | `seq_gap_events` on the receivers at the same UTC time: another single NIC each time fits incast better than one faulty NIC. It stays a suspicion: the switch is not visible, and the hosts' clocks must agree. `mori check PEER... --qps --json`. If both hosts are lossless and the sender got no `frames_rx_pripause`, ask for the switch's PFC and drops per queue |
| `rx_rdma_ecn_pkts` high on the receiver, `rx_rdma_cnp_pkts` on its senders | Congestion: incast, or KV sharing EP's queue | The `io-ep-nic-sharing` skill |
| Pause frames high | A receiver that cannot keep up, or backpressure | Which node sends them. Where the NIC's own `not_recorded` lists the counter: unknown |
| One NIC much slower, no congestion | GPU–NIC placement or that rail | A bandwidth test (load: see the rules) |
| `slow_nics` or `failed_nics` in `bw.inter` or `bw.intra` | That NIC, its cable or switch port, or the path between | The NIC is slow in all of its pairs, at best the number given, or fails in all of them (`bw.intra`: `from X` as sender, `to X` as receiver). One slow pair says nothing. Failed: `rdma.register` of its host first. Then its `next`, the same test started on the peer: slow there too, and in that host's `bw.intra`, is the NIC, its cable or switch port; fast there is the path between. Compare its PCIe link (`current_link_speed`, `current_link_width` in `/sys/class/infiniband/ionic_N/device/`) and port speed (`ethtool NETDEV`) with another NIC |
| Nothing unusual | Not the NICs | XGMI: `xgmi-netmon`, one GPU or link busier or slower than the others (`known-issues` 1, 7). Then GPU or host |

   The flag `no_data` means that this NIC's RDMA counters could not be read: unknown, not idle. `low_coverage` means
   short peaks may be missing: do not conclude from `p99` or `peak_10ms`. A `peak_10ms` a few percent above the line
   rate is the error of the sample times, not a burst.
   The NIC that retransmits is the **sender**. Either its data or the ACKs coming back were lost, so it is not
   necessarily the faulty end. A connection can also cross rails: the receiver need not be the same NIC number, nor a
   host you recorded. `req_rx_pkt_seq_err` counts NAKs (a gap was seen: a drop on the way), `tx_rdma_ack_timeout` that
   nothing came back.
   The flag is `few_retransmissions` below 0.1 % of the packets and one timeout per second. That is a rule of thumb, not
   "harmless": each timeout stalls a queue, so check whether the rate drops at the times in `retx_events`.

   `rdma.link` only reads whether the port is up now. For an intermittent link, compare these (read-only) on both ends
   before and after a slow period, and ask for the switch port's CRC / FEC errors:

   ```bash
   d=/sys/class/infiniband/ionic_5/device/net; n=$(ls $d)
   ethtool -S $n | grep -E 'frames_rx_(bad_fcs|stomped_crc|dropped)|pripause:'
   cat /sys/class/net/$n/carrier_changes      # goes up when the link flaps
   ```
6. Test the hypothesis before reporting it: zoom in with `--window`, repeat the one check, or compare with the baseline.

`--qps` reads the connection table of the NIC itself (`sudo nicctl`), not that of one user: `no_qp` means that none is
open. Where it is `skipped` for `no_root`, the job's log has the class too: `MORI_APP_LOG_LEVEL=info`, then grep
`attr.ah_attr.sl`. It should match `sl` and `tc` in `facts`.

## Reporting

Answer in the user's language. The reader should see at a glance whether it works, what is wrong and what to do: say
each thing once, in as few words as it takes. Apart from a dry run, a report is about 15 lines, in this shape:

````markdown
**<Yes | No | Not known yet>: <what decides it, in one sentence>.**

| | Finding | What to do |
|---|---|---|
| **Problem** | <host, NIC>: <what is wrong> (<check id or counter>: <value>) | <the fix, or "below"> |
| Note | <a warning, a difference between the hosts, known issue N> | <the workaround> |
| Suspected | <what you think>: <what points to it> | <what would confirm it> |

**Passed**: <what was checked and is fine, by name>.
**Not checked**: <what> (<why>); <what> (<why>).

**For you to run** on <host> (<what it affects>):
```
<the command>
<the check to repeat afterwards>
```
The job sets `<env>`. <What you recorded, loaded or changed, and where; or that you only read.>
````

- The table has what needs attention, worst first, one short sentence per cell. `Problem` decides the answer: a
  confirmed failure, or a check that could not be made. `Note` is confirmed but does not decide. `Suspected` is all
  that is not proven, however likely. Notes that ask nothing of the user share one row, the last. One value is
  evidence enough: more numbers, the values of what passed and the text of a known issue are for when the user asks.
- **Not checked** is one line: every `skipped`, `blocked` and `not_run` that matters here and is not in the table,
  and the switch, each with its reason in a few words. What you would run once the user agrees, such as a load test,
  is named here, not given as a command.
- **For you to run** is what you may not or cannot run. The check to repeat is `mori check --json --only ID`; for
  `rdma.connect` and `compare.*` the whole `mori check PEER --json`; for `bw.*`, `latency.inter` and `rdma.atomic` the
  load test.
- A change that waits for the user's confirmation is a part of its own: the dry run as it was printed, in a block,
  then what exactly to confirm.
- A question the user has to answer comes last, on a line of its own.
- Leave out a part that has nothing in it. No headings, no label in two languages, and none of the tool's words
  (`fail`, `not_run`, `needs_traffic`) in brackets: say what they mean.

## Enforcing the rules

The rules above are instructions, not a lock. In Claude Code the user can have every change put to them, and the
rest refused, in `.claude/settings.json`:

```json
{"permissions": {"ask": ["Bash(*mori setup*)", "Bash(*env_setup.sh*)"], "deny": ["Bash(*nicctl update*)"]}}
```
