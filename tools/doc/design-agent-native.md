# Agent-native design of the MORI tools

**The tools give facts, the agent picks the next step from the evidence, and the user decides. The agent chooses its
own path through a diagnosis, but does not widen what it was allowed to do.** It runs read-only checks and light
probes at once, and runs a recording and says so. It starts a load test by itself only on hosts the user said are
theirs alone and may be loaded, and changes the configuration of a host only after the user confirmed the values and
agreed. The checks of the NIC configuration cover AINIC only.

![A user asks the agent (Claude Code, ...) two kinds of questions: can the hosts run MORI (configuration, do the NICs reach each other), and why is a job slower (retransmissions, congestion, links). The agent reads the skills that mori skills install installed (mori-check, known-issues), runs command-line tools in a shell and reads the JSON they return. Reads and light probes (mori check --json, ainic-netmon-report summary, xgmi-netmon summary, mori schema) it runs at once. A recording (mori record, xgmi-netmon record) sends no traffic: it runs it and says so. A load test (mori check --traffic) saturates the NICs: it runs it only if the user said that the hosts are theirs alone and may be loaded, and asks first if they are shared or nobody said. mori setup changes the configuration of the host: the agent first lists what would change, and runs it once the user confirmed the values and agreed. In the end the agent writes the report, and the user decides.](../../docs/assets/agent-native-loop.png)

The JSON has three layers. **Facts** (`evidence`, `facts`) can be quoted as they are. A **judgment** (`status`,
`verdict`) is what the current rules conclude: quote it with its facts. A **suggestion** (`next`) may be left, but not
run past its `run_by`, nor on another host. Where the agent reads the facts differently than the tool, the report
gives both.

## 1. How an agent investigates

### The sender retransmits. Why look at the receiver?

`ainic-netmon-report summary DIR_A DIR_B --json` on a 30 s recording of a vLLM + Mooncake job on two hosts. Every NIC
of the sender A has a few retransmissions:

![In each of three retransmission events, 6 to 7 NICs of the sender A retransmit 30 to 40 thousand packets, while the sequence gaps of the receiver B are on a single NIC: 27 on NIC 2, 20 on NIC 3, 46 on NIC 1. The NIC of A with that number retransmits nothing. Below, the report in four parts: confirmed, suspected, not checked, for you to do.](../../docs/assets/agent-native-retx-evidence.png)

1. **The sender alone does not locate it.** `retx_events` has 3 events with 6 to 7 NICs each, which does not say where
   the packets were lost. Retransmissions at most 100 ms apart are one event, so the NICs need not have retransmitted
   at the very same time.
2. **Compare with the receiver, by UTC.** The gaps in `seq_gap_events` are on a single NIC each time, and on three
   different ones. That fits many flows into one NIC (incast) better than one NIC that is always faulty.
3. **Zoom in.** With `--window` on the 200 ms around each event (absolute UTC times), the NAKs that A received (27, 21
   and 50) roughly match the gaps on B, and the NIC with the gaps has 44 to 82 % of all the ECN marks of B.

It stays a suspicion: a host cannot see the switch, and comparing two hosts takes clocks that agree far better than
the 200 ms of the window. The window of event 1 is also flagged `low_coverage`: short peaks may be missing, so a
moderate rate does not rule out congestion.

### "Can A and B run MORI?"

`mori check A B --no-local --json` checks A and B and compares them; it does not check the host it runs on. Say
`compare[]` has this entry (shortened):

```json
{"id":"compare.dscp","status":"fail","evidence":{"dscp":{"26":["A"],"24":["B"]}},"next":{"cmd":"mori setup","run_by":"confirm_config"}}
```

The **fact** is that the DSCPs the tool picked for A and B differ. The **judgment** is `fail`, as always when the PFC
priority or the DSCP differs between the two ends. If the switch treats both values as lossless, that is a false
alarm: a person checks it and ignores it. The **suggestion** is `mori setup`, which the agent runs once the user
confirmed the configuration. Which host to change, and to what, depends on the DSCP that the switch puts into its
lossless queue. No host can look that up, so the user has to confirm the values. The other way round, a `pass` on
configuration and connections does not prove that transfers from GPU memory work or that the bandwidth is reached.
Only a load test shows that.

The suggestion of a load test has to say where to run it. An agent that checks from a third host C and runs `mori
check B --json --traffic` there tests C to B. So `next` has three more fields:

```json
{"cmd":"mori check B --json --traffic","run_by":"ask_first","exec_on":"A","targets":["B"],"requires":["mori"]}
```

`exec_on` is the host to run the command on, `targets` are the hosts it tests, and `requires` is what `exec_on` must
have (A may not have MORI installed). The agent runs the command on `exec_on` only. If it cannot get there, or
something is missing there, the command goes under "for you to run" in the report.

## 2. Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Use the command line, and put the experience into skills; no MCP server | A person can repeat the same command. `mori skills install` installs [mori-check](../../.claude/skills/mori-check/SKILL.md) and `known-issues` | No server enforces permissions (section 3). The skills are copies: after an upgrade, install them again with `--force` |
| Install nothing on the peer | The scripts and the recorder are sent over ssh | Needs ssh without a password, and `python3`. The QoS and DCQCN checks also need root or `sudo nicctl` without a password, else they are `skipped`. The connection test needs `ib_write_bw` on both hosts, and the host that starts a load test needs MORI |
| Summary first, then the details | No need to load every sample. [AINIC](../netmon/README.md#report) and [XGMI](../xgmi_netmon/README.md) recordings both have an offline `summary --json`, without Grafana | Only the 20 largest events are listed, and averages hide bursts: look again with `--bins` and `--window` |

## 3. Operations and permission

Permission has two sides: which hosts to connect to (only those the user named), and what to do there. The second
depends on two separate questions: **does it load the host**, and **does it change the configuration of the host**.
The agent acts within the permission it has, and asks before it goes further. By effect on the host, the smallest
first:

| Operation | Example | Effect on the host | The agent | `next.run_by` |
|---|---|---|---|---|
| Check of this host | `mori check --json`; `--only qos.pfc` repeats one check | Reads only, sends no RDMA packets | Runs it | `agent` |
| Offline comparison | `mori check --from-json A.json B.json --json` | Reads files only, connects to no host | Runs it | `agent` |
| Check of several hosts | `mori check B --json`; `--qps` adds the DSCP in use and the peers | Five 4 KiB messages per NIC pair, 64 pairs for 8 x 8 NICs | Runs it, on hosts the user named | `agent` |
| Recording | `mori record B -d 30s --json` | Sends nothing. Polls the firmware of each NIC about 500 times per second; the effect on a job is not measured | Runs it and says so, on shared hosts too | `notify` |
| Load test | `mori check B --json --traffic` | May saturate the NICs for minutes | If the user said that the hosts are theirs alone and may be loaded: runs it and says so. If they are shared or nobody said: asks first | `ask_first` |
| The old check | `mori check [IP]` without `--json` or another new option | A load test. It, too, stops without `--yes` | As the load test | `ask_first` |
| Configuration | `mori setup` | Configures the NICs of the vendor with the most RDMA devices, which need not be the AINICs that were checked. On AINIC it rewrites the QoS and DCQCN of every port and switches all ports on, also those that were switched off on purpose | Shows with `mori setup --dry-run` the NICs, ports and values of this host, and what differs from now. Runs it once the user confirmed the values and agreed, then repeats `mori check` | `confirm_config` |

`run_by` is the class of a suggestion in `next`. `ask_first`: with consent only; clear consent given beforehand
counts. `notify`: run it and say so. `confirm_config`: the agent runs it once the user confirmed the configuration.
`human`: only a person runs it, for what an agent cannot do, such as adding a user to a group or looking at the
switch.

- **Whether hosts are the user's alone matters for load only, and only the user can say it.** `nic.idle` samples one
  second, passes below 1 Gb/s, and cannot tell whose traffic it saw. If `gpu.idle` finds someone else's processes, or
  `nic.idle` finds traffic nobody explained, the agent asks before a load test even if the user said that the hosts
  are theirs alone.
- **Saying so does not wait for an answer.** The agent says what it will do, what that does to the host and for how
  long, and does it.
- **A change needs its content confirmed, each time.** Which DSCP and priority to write depends on the switch, which
  the agent cannot look up. General permission given beforehand does not count.
- **`--yes` is not permission.** Without it, recordings and load tests stop with `confirmation_required`. The table
  decides whether the agent passes it, not a second attempt. With `--traffic` this stop comes after the light probes.
- **An agreement is not a lock.** `run_by` and the rules of the skill are agreements. What does stop an agent are the
  permission rules of the agent product, which are off by default (in Claude Code, `Bash(*mori setup*)` can be made to
  need approval each time).

## 4. Reading the results

- One host is `mori.check/v1`: see `checks`. Several hosts are `mori.compare/v1`: see `hosts`, `compare`, and
  `unchecked`, the list of all checks that are `skipped` or `blocked`.
- `skipped` could not be checked, `blocked` waits for what `blocked_by` names, and `not_run` was left out this time.
  All three are unknown, and belong in the report even if something else failed.
- `verdict` is the first that applies of `fail` (exit status 1), `incomplete` (something was skipped or blocked, 3),
  `warn` and `pass` (both 0). `not_run` does not count. So `pass` only says that nothing is wrong with what was
  checked: an offline comparison, which does not test connections, can be `pass` too.
- v1 only grows: the fields and values it has keep their meaning. The rules of a judgment, such as `fail` or `warn`
  for the same fact, may change, so quote a judgment with its `evidence`.
- The values of `run_by` keep their meaning for a reason. In saved results `ask_first` marks the old load test `mori
  check PEER`, which did not stop to ask in older versions. Had `ask_first` been redefined as "run it and say so", an
  agent reading such a result would start a load test. So `notify` and `confirm_config` are values of their own, and a
  reader takes a value it does not know as `human`, the strictest.
- `mori check --json` prints JSON to a pipe. On a terminal it shows a summary and saves a file (`--out` sets the
  path). `mori schema check` lists the options, fields and error kinds.

## 5. How it is tested

A fresh agent gets the skill and a question, with no hint of the next command. It has to choose the next step by
itself, cite the evidence and tell what it knows from what it suspects, and stop where the evidence or its permission
ends. `tests/tools/blind.py` builds the scenarios: the real tools on simulated hosts, and a log of what each agent
ran, checked against the rules of section 3. Whether an answer is right is for a person to judge.
`tests/tools/test_check.py` holds the contract of the results.
