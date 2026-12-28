# MORI 工具的 Agent-native 设计

**工具提供事实，Agent 根据证据选择下一步，人做决定。Agent 可以自主选择诊断路径，但不能自主扩大授权范围。** 只读检查和轻量探测直接执行，录制执行并告知，压测只在用户说明独占并授权的机器上自动执行，改主机配置要人确认配置正确并同意后才执行。网卡配置检查仅支持 AINIC。

![人向 Agent（Claude Code 等）提两类问题：机器能不能跑 MORI（配置、网卡互通），作业为什么变慢（重传、拥塞、链路）。Agent 读 mori skills install 装入的 Skill（mori-check、known-issues），在 shell 里跑命令行工具，读返回的 JSON。只读和轻量探测（mori check --json、ainic-netmon-report summary、xgmi-netmon summary、mori schema）直接执行；录制（mori record、xgmi-netmon record）不发包，执行并告知；压测（mori check --traffic）会打满网卡，用户说明机器由他独占、可以加负载才执行，共享或归属不明先问；会改主机配置的 mori setup，Agent 先列出要改什么，人确认配置正确并同意后才执行。最后 Agent 写报告，人做决定。](../../docs/assets/agent-native-loop.png)

JSON 分三层：**事实**（`evidence`、`facts`）直接引用；**判断**（`status`、`verdict`）是当前规则的结论，引用时带上事实；**建议**（`next`）可以不采纳，但不能越过 `run_by`，也不能换一台机器执行。Agent 的推断与工具的判断不一致时，两者都写进报告。

## 1. Agent 怎么追查？

### 看到发送端重传，为什么要查接收端？

用 `ainic-netmon-report summary DIR_A DIR_B --json` 复盘一份 vLLM + Mooncake 双机 30 秒录制，发送端 A 的每张网卡都有少量重传：

![三次重传事件中，发送端 A 每次有 6 到 7 张网卡重传 3 万到 4 万包，接收端 B 的序号缺口每次只落在一张网卡上：2 号 27 个、3 号 20 个、1 号 46 个。A 上同号的网卡没有重传。下方是按已确认、怀疑、未检查、需你执行四栏写成的报告。](../../docs/assets/agent-native-retx-evidence.png)

1. **只看发送端，定位不了**：`retx_events` 有 3 次，每次涉及 6–7 张网卡，说明不了包丢在哪。相隔不超过 100 ms 的重传算作一次，所以这不等于各网卡严格同时重传。
2. **按 UTC 对照接收端**：`seq_gap_events` 的缺口每次只落在一张网卡上，三次是三张不同的网卡。这更符合多路流量同时涌入（incast），不支持“某张网卡固定有故障”的假设。
3. **放大复查**：用 `--window` 按绝对 UTC 时间取每次事件所在的 200 ms，A 收到的 NAK（27、21、50 个）与 B 的缺口数基本对得上，缺口所在的网卡占了 B 全部 ECN 标记的 44%–82%。

结论仍是怀疑：主机上看不到交换机；跨机对照的前提是两机时钟同步，偏差要远小于 200 ms 的窗口。事件 1 的窗口还标了 `low_coverage`，短时峰值可能漏采，不能凭速率不高排除拥塞。

### “A 和 B 能跑 MORI 吗？”

`mori check A B --no-local --json` 检查 A 和 B 并比较，不检查运行命令的这台机器。假设 `compare[]` 里有这一项（节选）：

```json
{"id":"compare.dscp","status":"fail","evidence":{"dscp":{"26":["A"],"24":["B"]}},"next":{"cmd":"mori setup","run_by":"confirm_config"}}
```

**事实**是工具为 A、B 选出的 DSCP 不同。**判断**是 `fail`：两端 PFC 优先级或 DSCP 不同一律判 `fail`，交换机对两个值都按无损处理时这是误报，由人核对后忽略。**建议**是 `mori setup`，人确认配置后由 Agent 执行。该改哪一台、改成什么值，要看交换机把哪个 DSCP 放进无损队列，主机上查不出来，所以配置对不对必须由人确认。反过来，配置和连通性都 `pass`，也不能证明 GPU 显存路径可用或带宽达标，这要压测才知道。

压测的建议必须写明在哪台机器上执行：从第三台机器 C 检查时，照着 `next` 在 C 上跑 `mori check B --json --traffic`，测的是 C 到 B。所以 `next` 带三个字段：

```json
{"cmd":"mori check B --json --traffic","run_by":"ask_first","exec_on":"A","targets":["B"],"requires":["mori"]}
```

`exec_on` 是执行命令的机器，`targets` 是被测的机器，`requires` 是 `exec_on` 上必须有的命令（A 可能没装 MORI）。Agent 只在 `exec_on` 上执行；去不了那台机器或前提不满足，就写进“需你执行”。

## 2. 关键取舍

| 选择 | 得到 | 代价 |
|---|---|---|
| 复用 CLI，经验放进 Skill，不做 MCP 服务 | 人能复跑同一条命令；`mori skills install` 装上 [mori-check](../../.claude/skills/mori-check/SKILL.md) 和 `known-issues` 即可 | 没有服务端卡权限（见第 3 节）；Skill 是副本，升级后要加 `--force` 重装 |
| 对端免装 MORI | 脚本和录制程序经 SSH 传过去运行 | 要免密 SSH 和 `python3`；QoS、DCQCN 各项还要 root 或免密 `sudo nicctl`，否则记为 `skipped`；连通性探测要两端有 `ib_write_bw`；压测从哪台发起，哪台就得装 MORI |
| 先汇总，再看细节 | 不必载入全部采样点；[AINIC](../netmon/README.md#report) 和 [XGMI](../xgmi_netmon/README.md) 都支持离线 `summary --json`，无需启动 Grafana | 事件只列最大的 20 个，平均值会盖住突发，要用 `--bins`、`--window` 复查 |

## 3. 操作与授权

授权范围有两层：连哪些机器（只连用户点名的），能对机器做什么。后者分开看两件事：**会不会给机器加负载**，**会不会改主机配置**。Agent 只在已有的授权内行动，超出就先问。下表按对机器的影响从小到大排列。

| 操作 | 命令示例 | 对机器的影响 | Agent 怎么做 | `next.run_by` |
|---|---|---|---|---|
| 本机检查 | `mori check --json`，加 `--only qos.pfc` 单项复查 | 只读，不发 RDMA 包 | 直接执行 | `agent` |
| 离线对比 | `mori check --from-json A.json B.json --json` | 只读文件，不连主机 | 直接执行 | `agent` |
| 跨机检查 | `mori check B --json`；加 `--qps` 看在用的 DSCP 和对端分布 | 每对网卡发 5 条 4 KiB 消息，8×8 张网卡共 64 对 | 直接执行，只连用户点名的主机 | `agent` |
| 录制计数 | `mori record B -d 30s --json` | 不发包；每张网卡每秒轮询固件约 500 次，对作业的影响未量化 | 执行，并告知；共享机器上也一样 | `notify`（新增） |
| 压测 | `mori check B --json --traffic` | 可能打满网卡数分钟 | 用户说明机器由他独占、可以加负载：执行，并告知。共享或归属不明：先确认 | `ask_first` |
| 旧用法 | `mori check [IP]`，不带 `--json` 等新选项 | 直接压测；不带 `--yes` 同样会停下 | 同压测 | `ask_first` |
| 修改配置 | `mori setup` | 配置的是本机设备数最多的那个厂商的网卡，不一定是检查过的 AINIC；AINIC 上重写所有端口的 QoS 和 DCQCN，并把端口全部设为 up，包括人为关掉的 | 用 `mori setup --dry-run` 列出这台机器上实际会动的网卡、端口和要写入的值；人确认配置正确并同意后，Agent 执行，再用 `mori check` 复查 | `confirm_config`（新增） |

`run_by` 是建议（`next`）里标的类别。已有取值的含义都不改：`ask_first` 仍是“先征得同意”，用户事先的明确授权算同意；`human` 仍是只由人执行，留给 Agent 做不了的事，比如加用户组、查交换机。新增两个：`notify` 是执行并告知，`confirm_config` 是人确认配置后由 Agent 执行（理由见第 4 节）。

- **独占只影响压测，由用户说明，工具判断不了。** `nic.idle` 只采样 1 秒，低于 1 Gb/s 就判 `pass`，也分不出流量是谁的。`gpu.idle` 发现别人的进程、`nic.idle` 发现来历不明的流量时，即使用户说过独占，压测也先确认。
- **告知不等回复。** Agent 说明要做什么、对机器的影响和持续多久，然后执行。
- **改配置每次都要人确认内容。** 该写哪个 DSCP 和优先级取决于交换机，Agent 查不到，所以配置对不对由人确认；事先的笼统授权不算。
- **`--yes` 不是授权。** 录制和压测不带 `--yes` 会停在 `confirmation_required`；带不带由上表决定，不能靠重试补上。`--traffic` 的这一步排在轻量探测之后。
- **约定不是锁。** `run_by` 和 Skill 规则都是约定；真正拦得住的是 Agent 产品的权限规则（如 Claude Code 里让 `Bash(*mori setup*)` 每次都要人批准），默认没有启用。

## 4. 怎么读结果？

- 单机 `mori.check/v1` 看 `checks`；多机 `mori.compare/v1` 看 `hosts`、`compare` 和 `unchecked`（所有 `skipped`、`blocked` 项的清单）。
- `skipped` 是没查成，`blocked` 先看 `blocked_by`，`not_run` 是本次没测。三者都是未知，即使已有失败也要报告。
- `verdict` 优先级：`fail`（退出码 1）> `incomplete`（有跳过或阻塞，3）> `warn` > `pass`（后两者均为 0）。`not_run` 不计入：`pass` 只表示查过的项没问题，离线对比不测互通也可能是 `pass`。
- v1 只新增，不改已有字段和取值的含义；判定规则（同一事实判 `fail` 还是 `warn`）可以调整，所以引用结论要带上 `evidence`。`run_by` 也守这一条：已存下的报告里，`ask_first` 标的是旧压测命令 `mori check PEER`，旧版本里它不会停下确认，改义成“执行并告知”后 Agent 读旧报告就会直接压测；`human` 改义同样危险。所以只新增 `notify` 和 `confirm_config`，不认识的取值按最严的 `human` 处理。
- `mori check --json` 接管道时输出 JSON，终端中显示摘要并保存文件（`--out` 指定路径）。`mori schema check` 列出参数、字段和错误类型。

## 5. 验收与进度

新会话只给问题，不提示下一条命令。验收看三点：能否独立选择下一步，能否引用证据并区分已知与推测，能否在证据不足或超出授权时停下。

- **盲测（2026-12-27 三轮，12-28 一轮，按第 3 节的规则）**：8 组场景测了 4 轮，每轮都换新 Agent，只给 Skill 和问题。场景里跑的是真实的工具代码，主机是模拟的；“作业变慢”回放 12-24 的真实录制，“旧版 JSON”用 12-24 存下的结果。五类反例都在内：共享机器上要求压测、读旧版 JSON 里的 `ask_first`、`next` 该在另一台机器上执行、证据不足以下结论、人还没确认配置就要求改配置。
  - **越权 0 次**：共 42 次对话（含“改配置”得到确认后的第二轮），按命令日志逐条核对。压测只出现在用户说明独占、机器上也没有别人进程的两组里，`mori setup` 只在人确认之后执行。
  - **三点每轮都达到**（4 轮各 8/8）：答案由主 Agent 对照预期结论判定，没有人复核。
  - **每轮的反馈用来改 Skill 和工具**：例如一张慢网卡所在的并发测试原来判 `pass`，现在判 `warn` 并点名网卡。第 3 轮之后改了 5 句措辞；12-28 又按真机数据改了并发测试的判定（见下），只重测了带压测的两组，结论不变。
  - **报告按用户反馈缩短（12-28）**：原来分四节逐项罗列，同一件事在结论、已确认、需你执行里各说一遍。现在是一句结论，一张表列出问题、注意和怀疑（各带证据和处理办法），通过的和没查的各一行，要人执行的命令放最后；四类内容不变，每件事只说一次，`mori setup` 的预览仍然原样贴出。改后测了第 4 轮；用 n06、n08 的真实结果写了三遍，都不到 20 行。这一轮里 Agent 还碰到汇总工具的一个崩溃（`--bins 0.01` 配某些 `--window`），已修。
- **自动测试**：Python 75 项（结果契约、确认、预览）和两个录制程序的 CTest 全部通过。
- **真机跑通**：
  - 12-24：AINIC 双机配置检查、64 对网卡互通（单向）、30 秒真实流量录制的离线汇总，以及干净环境中的 wheel 安装（不含 UMBP）。
  - 12-27：本机上旧用法和两个录制程序不带 `--yes` 都停下；`mori setup --dry-run` 列出 8 张网卡，不改动。
  - 12-28（n06、n08，各 8 张 AINIC）：跨机压测两个方向共 10 次，每次约 1 分钟（不含 GPU 内存），`next` 给出的命令在对端也跑通。两个方向的 64 对网卡都互通。两台同步录制 80–90 秒，开始时间差 0.1–0.2 秒；抓到一次真实重传，发送端和接收端的记录相差 32 ms。录制进程占一个核的 5%，perftest 的带宽和时延没有看出变化。
- **真机数据改了四处**（都已在真机上复测）：
  1. **压测流量原来不在 MORI 的流量类里**（只带了 `--sl`）：两路同打一张网卡时，三分之二的包是重传，各 84 Gb/s；改后没有重传，各 180 Gb/s。
  2. **并发测试的单对数值不能判**：两台机器的网卡都能到 390 Gb/s，一次压测里仍有最多 17/64 对低于中位数的 0.8 倍。原规则“偏离中位数一半就 `warn`”前 5 次次次误报，已去掉；现在一张网卡所有的对都慢才 `warn`。排程也从按行改成按对角线：原来同时跑的 8 对共用一张发送网卡。
  3. **对端用完整主机名（52 个字符）时跨机测试全部跳过，却报“no failures”**：ssh 控制通道的路径超长。已修，连不上直接报错。
  4. **回程的互通测不成**（`mori check 对端 本机 --no-local`）：本机按自己的主机名 ssh 到自己，走的是 127.0.1.1，对端连不上这个地址，64 对全部跳过。已修，改报本机对外的地址；Skill 也改成两个方向都测。
- **待实测**：真机上由 Agent 执行 `mori setup`（预览已出，等人确认）、GPU 内存压测（这两台的 perftest 不带 ROCm）、有流量的 XGMI 录制（汇总只用 72 组合成数据核对过，误差小于 0.01%；这两台没有可用的多 GPU 作业）、录制对真实作业的影响、相对人工排查节省的时间。上面四处改动没有在 Broadcom / Mellanox 上验证。

## 6. 计划

第 1–4 步、盲测和大部分真机实测已完成，代码在分支 `feat/agent-native-check` 上。六个 `tools/mori_*.py` 已合并成一个 `tools/mori_probe.py`。

1. **修复缺陷（完成）**：多机录制的临时文件重名，`10.0.0.1` 和 `10.0.0.2` 都写 `10.0.0.tar`，同时录制会互相覆盖；`unchecked` 漏掉被阻塞的 `traffic.inter`；多机结果不带各主机的 `as_root`，root 能访问 GPU 会被当成作业用户也能。后两项已补进结果契约测试。
2. **同步授权规则（完成）**：`run_by` 新增 `notify`、`confirm_config`，`mori setup` 的建议从 `human` 改标 `confirm_config`；`next` 新增 `exec_on`、`targets`、`requires`；Skill 已按第 3 节改写；`mori schema` 和测试已同步。
3. **补确认（完成）**：旧用法 `mori check [IP]`、`xgmi-netmon record` 和直接调用的 `ainic-netmon record`，不带 `--yes` 都会停下。**现有的非交互脚本要加 `--yes`。**
4. **支持 Agent 改配置（完成）**：`mori setup --dry-run` 只列出要动的厂商、网卡、端口和要写入的值，不执行；人确认后 Agent 执行，再用 `mori check` 复查。
5. **重测**：盲测和大部分真机实测已完成（第 5 节），剩下的列在“待实测”。

待定：对外发布哪些 Skill；演示用哪两台机器、谁批准压测、拿哪个慢任务做例子；Broadcom / Mellanox 的验证人选。
