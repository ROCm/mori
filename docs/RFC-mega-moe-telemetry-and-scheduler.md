# RFC: MegaMoE 轻量内核遥测与面向 AgentX / PD 分离场景的闭环调度设计

- **状态**: Prototype Implemented (`feat/mega-moe-straggler-telemetry`, commit `ac6d64c37`)
- **适用硬件**: AMD Instinct MI355X (`gfx950`, 8×XCD/GPU, 8×GPU/Node)
- **关联仓库**: `ROCm/mori`、`kawhil-amd/mori-harness`
- **关联代码**:
  - `python/mori/ops/mega_moe/telemetry.py`
  - `python/mori/ops/mega_moe/eplb_straggler.py`
  - `python/mori/ops/mega_moe/{dispatch,gemm1,fused,stage2,op}.py`
  - `examples/cco/python/mega_moe_straggler_scheduler_example.py`
  - `tests/python/cco/test_mega_moe_telemetry.py`

---

## 0. E2E 影响总览（Highlight）

### 0.1 对 E2E 性能的正面收益（分场景、PD 分离口径）

| 线上场景 | 节点角色 | 闭环动作 | 对 E2E 核心指标的影响（严格区分 `[实测]` 与 `[估算]`） |
|---|---|---|---|
| **混合长度 Prefill（真实 `varlen_attn`）** | P 节点 | `stage="dp"` 慢卡减 chunk → 均分正常卡 | **`[实测]` 整层耗时 `-4.94%`**（`5.857 → 5.568 ms`，4096 vs 512 混排）；`[估算]` 长短差达 1.5×–2× 时整层可达 `-10% ~ -20%`（极端 1.74× DP 差实测 `-20.62%`） |
| **单卡物理热降频（~3% / 5% / 10%–20%）** | P / D 节点 | `eplb_capacity_weights()` 减容 + 平滑区 DP 减载 | **`[实测]` ~3% 自然降频：仅 EPLB 整层 `-1.73%`（扣除 ±0.7% 波动净收益约 `0.8%–1.2%`）**；`[估算]` 5% 降频整层 `+1.2%–1.6%`（仅 EPLB）/ `+2.5%–3.8%`（DP+EPLB）；10%–20% 降频整层 `+6%–15%` |
| **领域专家路由热点**（代码/工具调用） | P / D 节点 | `stage="moe"` 零迁移冗余副本快调 + 按需 EPLB | **`[估算]`（假设热卡负载为均值 1.3×–1.5×，均衡后压回 ~1.05×–1.15×）**：MoE 段尾延迟降 `10%–30%`，按 MoE 占整层 ~35%–40% 折算，整层吞吐 `+4%–12%`（待真实 AgentX 路由 trace 实测） |
| **超长 KV 粘滞热卡（Prefix Cache 冲突）** | D 节点 | 尾延迟损失 > 重算代价时打破亲和性分流 | **`[估算]`**（待 D 节点真实长会话 trace 验证）：消除单卡长 KV 同步等待，显著收敛 P99 ITL |
| **D 节点低并发 / 流量波谷** | D 节点 | 冗余副本路由聚拢回主副本 + 预编译 `tile_n=256 / num_splits` 图桶 | **`[估算]`**（待 D 节点小 batch 扫参实测）：减少多副本重复读权重并补足 CU 利用率，压低低并发 ITL |
| **完全健康的均衡单机（物理差 < 3%）** | P / D 节点 | 死区门限 `slow_us >= 200 µs` 拦截 | **`[实测]` 零常驻退化**（采样 A/B `-0.33%`），避免盲目微调撞上 hipBLASLt 悬崖（`-5.76%`） |

### 0.2 对 E2E 的常驻开销（近乎为零）
- **计算路径**：`telemetry=False` 零额外指令；`telemetry=True` 实测 A/B 开销 **`-0.33%`**（在单机噪声带内，61 层完整 Forward 无可感知延迟增加）。
- **同步与图兼容**：**零热路径 Host Sync**，100% 兼容 HIP/CUDA Graph（实测 100 次 × 4 层 replay 稳定无退化）。
- **显存与 PCIe 带宽**：环形缓冲仅 **`~41 KB`**（64 槽），每次 Forward 结束复用现有 `copy_stream` 异步 D2H 仅 **`212 B`**。

### 0.3 对 E2E 稳定性的防退化护栏
- **不踩 hipBLASLt 悬崖**：实测非甜点 `M`（如 `6144 → 6208`）会反降 **`-5.76%`**；通过 3 秒标定甜点桶 + 死区门限 `slow_us >= 200 µs` 彻底规避。
- **不让 DP 与 MoE 控制环打架**：严格按 `stage` 归因分流（MoE 慢不动 DP token），叠加 `0.5–0.7` 阻尼与下一窗口实测回滚，确保最坏情况下自动退回均分基线。

---

## 1. 背景与动机

在 **PD 分离 + AgentX（多轮工具调用、共享长前缀、突发长短上下文混排、强领域专家热点）** 的分布式 MoE 推理中，`MegaMoeOp` 作为全卡同步的集体算子（Dispatch → GEMM1/SwiGLU → GEMM2 → Combine），每一层都存在两次跨卡隐式同步点：

$$T_{\text{layer}} = \max_r\big(T_{\text{DP}}(r)\big) + \max_r\big(T_{\text{MoE}}(r)\big)$$

只要任意一张卡在 DP 段（Attention / 投影 / Shared Expert）或 MoE 段慢下来，其余 7 张卡就会在同步点空等。当前上层调度器与主流框架 EPLB（vLLM / SGLang）存在 4 个观测盲区：

1. **只见粗粒度 TTFT/ITL，不见阶段瓶颈**：延迟飙升时无法区分慢在 `dp`（Attention $O(L^2)$ / 长 KV 粘滞）、`dispatch`（到达不齐）、`compute`（MoE 算力/热点/降频）还是 `combine`（链路拥塞）。
2. **纯 Token 计数 ≠ 真实微秒耗时**：默认 EPLB 假设各 GPU 同构且每 token 耗时相等，看不到局部 XCD 降频、专家 Tile padding 浪费以及 hipBLASLt 启发式跳变。
3. **黑盒插桩代价高且在 ROCm CUDA Graph 下受限**：MI355X 实测 `torch.cuda.Event(enable_timing=True)` 单次开销约 `3.5 µs`（60 层全插拖慢 ~13%），且在 PyTorch ROCm CUDA Graph 内调用 `elapsed_time()` 会报 `hipErrorInvalidHandle`。
4. **DP 调度与 EPLB 缺少归因边界**：实测表明若慢在 MoE 段而盲目挪动 DP token，会直接拉高 $\max_r T_{\text{DP}}(r)$ 导致整层负优化。

**本 RFC 目标**：在 `MegaMoeOp` 内提供零热路径同步、原生兼容 CUDA Graph 的轻量硬件采样与慢卡归因层，以极简异步接口向外部 Agentic Scheduler 和 EPLB 暴露每轮的**慢卡列表、5 阶段耗时与各卡 DP/MoE 实测耗时**，并给出面向 PD 分离场景的闭环调度算法。

---

## 2. 设计原则与非目标

### 设计原则
- **Opt-in 零侵入**：默认 `telemetry=False` 时不生成任何额外指令；开启后稳态开销 `< 0.5%`（实测 `-0.33%`，在噪声带内）。
- **零热路径同步 & CUDA Graph 原生安全**：游标更新、环形写入、窗口归约全部在 GPU 侧完成；通过 SGLang EPLB 风格的 `map_device_tensors` 复用现有 `copy_stream` 异步 D2H（每次仅 `212 B`）。
- **零黑盒插桩拿到 DP 耗时**：利用同一 forward 内相邻两层 `MegaMoeOp` 的时间戳差 $t_{\text{start}}^{(L)} - t_{\text{end}}^{(L-1)}$ 直接获得每张 DP rank 的非 MoE 耗时，不改动 Attention / GEMM 代码。
- **采样层与策略层解耦**：MORI 只负责低开销采样、GPU 归约与归因；请求重排、EPLB 权重迁移由上层 Scheduler 执行。

### 非目标
- 不在 `MegaMoeOp` 内部做跨卡权重迁移或运行时 kernel 重编译。
- 不针对单机健康卡间 `< 3%`（`< 100 µs`）的微弱自然波动做高频 DP token 抖动调优。
- 不在 Prefill 阶段单独开发跨卡 Shared Expert 代算（已被 DP 少分 token 零通信覆盖）。

---

## 3. 内核采样与多卡一致架构

### 3.1 架构总览

```mermaid
flowchart LR
  subgraph GPU["GPU Hot Path (CUDA Graph Safe, Zero Host Sync)"]
    A["MegaMoeOp Kernel<br/>s_memrealtime / s_memtime<br/>(640 B/slot, ~41 KB ring)"] --> B["extract_pass_stats_gpu<br/>per-rank [26] fp32"]
    B --> C["NCCL/RCCL all_gather<br/>[W, 26] fp32"]
    C --> D["GPU Circular Window<br/>[buffer_size, W, 26]"]
    D --> E["diagnose_on_gpu<br/>StragglerMetrics (212 B)"]
  end
  subgraph Async["Async Copy Stream"]
    E --> F["map_device_tensors(_async_d2h)<br/>+ copy_done.record()"]
  end
  subgraph CPU["Upper-Layer Agentic Scheduler"]
    F --> G["to_scheduler_input()<br/>stragglers + stage_us + rank_dp/moe_us"]
    G --> H["DP Scheduler (stage=dp)"]
    G --> I["EPLB / Fast Route (stage=moe)"]
    G --> J["CUDA Graph Bucket Lookup"]
  end
```

### 3.2 内核打点设计（零新增 Kernel 参数）
- Stage1 复用已有 `arg_trace` 指针，Stage2/Combine 在 `G2_TAB` 增加 `"tel"` 项，不增加跨 GEMM 的 SGPR 活跃区间。
- 每个环形槽位 `TEL_WORDS = 80` 个 `int64`（`640 B`），默认 `telemetry_ring = 64`（约 `41 KB`，DeepSeek-R1 58 层 MoE 建议设 `64` 或 `128`）。
- 关键硬件打点：
  1. **阶段边界（100 MHz 固定墙钟 `s_memrealtime`）**：
     - `TEL_T_START`：进核即打点（在任何跨卡等待之前）。
     - `TEL_T_G1_START`：`layout_phase` 结束、进入本地 GEMM1 前。
     - `TEL_T_HANDOFF_B`：本卡所有 CU 完成 GEMM1 + SwiGLU + GEMM2 并通过片内 `tree_barrier` 时。
     - `TEL_T_END`：Combine 最后一个 block 退出并原子递增游标 `tel[0]`。
  2. **无 SIMT 锁步的跨卡到达等待（`dispatch.py`）**：
     - `lbid == 0` 使用 8 个独立 wavefront（`p_wave = tid // 64`）分别轮询并打点 `TEL_T_FLAG0..7`，避免一个慢 peer 锁死同 wave 的其他 lane；完整保留 PR #1248 的每 block 单次 `fence_system_acquire()` 优化。
  3. **回传链路排水等待（`stage2.py`）**：
     - `bid == 0` 在轮询循环内分别打点 `TEL_T_RET_FLAG0..7` 与 `TEL_T_RET_SIG0..7`，差值即纯 SDMA 回传链路耗时。
  4. **8-XCD 真实运行频率（`gemm1.py` / `fused.py`）**：
     - 8 个分属不同 XCD 的 block（`bid = 1..8`, `xcd = bid & 7`）在 GEMM1 入口与 GEMM2 出口同时读取 `s_memrealtime`（$T_0, T_1$）与着色器时钟 `s_memtime`（$C_0, C_1$）：
       $$f_{\text{xcd}} = 100 \times \frac{C_1 - C_0}{T_1 - T_0}\ \text{MHz}$$

### 3.3 多卡统计一致性保证
1. **绝不跨卡做时间戳减法**：所有耗时与频率均在同卡内对 100 MHz 墙钟做差，免疫跨卡时钟零点偏差。
2. **序列号精确对齐**：`MegaMoeOp` 为同步集体调用，8 卡游标 `tel[0]` 严格一致；`extract_pass_stats_gpu` 通过 `rows[:, TEL_SEQ] == target_seqs` 校验保证 8 卡汇总完全同一批层。
3. **跨卡等待多 Peer 中位数互证**：rank $r$ 的到达等待和链路等待取其余 $W-1$ 张 peer 观测值的中位数，消除单卡观测抖动。
4. **有载过滤与确定性归约**：频率与单行耗时中位数仅统计有效行数 `num_valid >= min_rows_for_rate` 的有载卡（防止 0 行空载卡 boost 频率拉偏基线）；`all_gather` 后各卡在相同矩阵上确定性执行 `diagnose_on_gpu`。

---

## 4. 对外接口与数据契约

全部导出于 `mori.ops.mega_moe`：

### 4.1 接入代码（复用 SGLang 异步 D2H 契约）

```python
from mori.ops.mega_moe import GpuStragglerRecorder, MegaMoeOp

# 1. 初始化（仅一次）
op = MegaMoeOp(comm, ..., telemetry=True, telemetry_ring=128)
recorder = GpuStragglerRecorder(
    rank=rank,
    world_size=world,
    num_layers=num_moe_layers,  # DeepSeek-R1 = 58
    buffer_size=8,              # GPU 滑动窗口 pass 数
    group=ep_pg,                # 生产环境传 NCCL/RCCL 进程组
)
recorder.bind_op(op)

# 2. ModelRunner 前向（纯 GPU，零同步，兼容 CUDA Graph replay）
with recorder.with_forward_pass(forward_pass_id=step) as out:
    run_model_forward(...)
metrics = out["straggler_metrics"]  # StragglerMetrics (仅 212 B)

# 3. GenerationBatchResult.copy_to_cpu() 在 copy_stream 异步搬回 pinned host
metrics.map_device_tensors(lambda t: _async_d2h(t, copy_stream))
copy_done.record(copy_stream)

# 4. Scheduler 在 copy_done.synchronize() 后读取
copy_done.synchronize()
sched_in = metrics.to_scheduler_input()
```

*(独立控制面服务也可直接调用 `op.attach_telemetry_reporter(sink=...)` 由后台线程在独立 side stream 异步推送。)*

### 4.2 上报数据契约（`SchedulerStragglerInput.to_dict()` / `to_json()`）

```json
{
  "stragglers": [
    {"rank": 1, "stage": "dp", "slow_us": 317.0, "slow_pct": 18.0}
  ],
  "stage_us": {
    "dp": 3218.8,
    "dispatch": 42.3,
    "compute": 1760.5,
    "combine": 185.2,
    "total_moe": 1988.0
  },
  "rank_dp_us": [3591.6, 3575.1, 3214.1, 3295.4, 3218.8, 3205.0, 2938.3, 3031.7],
  "rank_moe_us": [1751.5, 1745.9, 1722.1, 1764.7, 1767.3, 1757.7, 1735.6, 1794.5]
}
```

| 字段 | 含义 |
|---|---|
| `stragglers` | 仅包含慢卡；`stage` 自动归因为 `"dp"` / `"moe"` / `"link"` / `"dp+moe"`；`slow_us` 为相对节点中位数多花的微秒数；`slow_pct` 为变慢百分比 |
| `stage_us` | 全节点中位数的 5 阶段单层耗时（µs）：`dp`（层间非 MoE）、`dispatch`、`compute`（纯本地 GEMM1/2）、`combine`、`total_moe` |
| `rank_dp_us` | 各 DP rank 实际层间非 MoE 耗时（Attention + 投影 + Shared Expert + Router） |
| `rank_moe_us` | 各 rank 实际本地 MoE 计算耗时 |
| `rank_weights` / `eplb_capacity_weights()` | 归一化（均值 1.0）每卡算力权重，供 EPLB 或 DP 分配器使用 |

---

## 5. 上层 Agentic Scheduler 闭环调度算法（PD 分离）

整套算法遵循 **“滤波归因 → 正交分流 → 护栏执行 → 验证回滚”** 四步闭环：

### 5.1 正交分流规则（防控制环打架）
- **仅 `stage="dp"` 且 `slow_us >= 200 µs`（连续多窗口）** → 触发 **DP 调度环**；禁止拿 DP token 去硬补 MoE 慢。
- **仅 `stage="moe"` 持续出现** → 触发 **MoE / EPLB 环**；锁定 DP token 分配不动。
- **`stage="link"` 或 `stage_us.combine` 异常升高** → 切换至 `inv_pipe=True` 图桶，并降低异常卡跨卡热专家配额。

### 5.2 DP 调度环（面向跨请求持续有效）
1. **跨请求速度系数校准**：
   $$\alpha_r \leftarrow \text{EMA}\left(\frac{\text{rank\_dp\_us}[r]}{\text{EstCost}(M_r, \sum L_r^2)}\right)$$
   解耦上一轮具体请求与卡的固有运行速度，再作用到下一轮新请求的已知 $(M, \sum L^2)$ 上。
2. **P 节点（Chunked Prefill）**：
   - 按 $\alpha_r \cdot \text{EstCost}_r$ 对齐各卡预估 DP 耗时；长序列（$\sum L^2$ 高）或降频卡下调 chunk，将卸下 token **均分给正常卡**（不单塞给某一张快卡）。
   - **静态护栏（无跳变甜点桶）**：启动时 3 秒离线标定 Dense GEMM 的 Pareto 最优 `M` 列表（剔除 hipBLASLt 悬崖点，如 `4096 / 6208 / 6400`），复用为 Chunked Prefill 档位与 CUDA Graph 桶；尾批落坑点时 pad `topk_ids = -1` 到更高甜点。
3. **D 节点（Decode — AgentX Prefix Cache 亲和性权衡）**：
   - 当某张热卡粘滞超长 KV 导致全节点尾延迟损失 $W \cdot \text{slow\_us} \cdot N_{\text{gen}}$ 超过一次前缀重算/KV 迁移代价时，主动打破亲和性，把新会话/新轮次分流到 `rank_dp_us` 最低的正常 D 卡。

### 5.3 MoE / EPLB 与预编译 CUDA Graph 桶环
`MegaMoeOp` 原生支持物理槽位路由与 `MegaMoeWeights` in-place `copy_()` 热更新（不破 CUDA Graph，前提为初始化时预留固定冗余槽位数如 `256 + 32`）。

1. **毫秒级快环（零权重迁移）**：
   - 对已在多卡持有冗余副本的热专家，直接按 `rank_weights` 下调慢卡副本的路由分发概率（仅改 `topk_ids` 映射，不搬权重，注意分散到多张正常卡且监控 `op.stats()["p2p_rows"]` 不超 `send_slack`）。
   - **D 节点小流量路由聚拢**：当某热专家总行数 $\le \text{sort\_block\_m}$ 时全部聚拢回单一正常卡主副本，闲置冗余槽位收 0 行自动跳过，减少 HBM 重复读权重。
2. **秒级慢环（按需权重重排）**：
   - 仅当 `max(rank_moe_us) - median(rank_moe_us)` 持续超阈值才触发异步 EPLB 重排（对接 vLLM/SGLang 异步迁移执行器），装箱目标升级为 **`eplb_capacity_weights()` 加权 + Tile（`sort_block_m`）代价感知**。
3. **预编译 Kernel 图桶查表（零运行时重编译）**：
   - P/D 节点各自启动时预编译 3–4 套 CUDA Graph 桶，按 `(batch_size, avg_kv_len, stage_us)` 查表切换：
     - **P 节点**：按实际路由稀疏度与 `combine` 耗时切换 `(sort_block_m=64/128, pad_skip, inv_pipe)`。
     - **D 节点**：按并发度与 KV 长度切换 Attention `num_splits` / Cascade Prefix、MoE `tile_n(256/512)` + `sbm(32/64)` + 权重流式 L2 hint、Dense GEMM Split-K。

### 5.4 阻尼与自动回滚
- 单次调整幅度乘以阻尼系数 `0.5–0.7` 防超调振荡；更新后对比下一窗口实测 `stage_us` 与 `max(rank_dp_us / rank_moe_us)`，若不降反升则自动回退均分。

---

## 6. 8×MI355X 实机验证与关键发现

所有实验均在 `smci355` 8×MI355X（ROCm 7.14 / PyTorch 2.12 / FlyDSL 0.5.0）完成：

| 验证项 | 条件 | 实测结果 |
|---|---|---|
| **单元测试** | CPU 10 项（遥测环形回绕、XCD 降频、空载/热点/链路、5 阶段、同层多步热点 `route_state`） | **10 / 10 通过** |
| **采样热路径开销** | 8×MI355X A/B（`telemetry=True` vs `False`） | **-0.33%**（噪声带内，零可测退化） |
| **CUDA Graph 兼容性** | 4 层入图，连续 100 次 replay（400 次调用） | 8 卡游标精确 `[400]×8`，稳态 `{"stragglers": []}` |
| **大负载自然物理慢卡识别** | `8192 tok/rank`（总 65,536），DeepSeek-R1 形状，均匀路由 | 零干扰自然检出 **rank 4**（`+55 µs`, XCD `-9.9%`）与 **rank 7**（`+64 µs`, XCD `-9.2%`） |
| **混合长度 Prefill DP 均衡** | 单 kernel `varlen_attn` + SE + `MegaMoeOp`，`49,152` 总 tok | 慢卡减量均分正常卡：单层 **`5.857 → 5.568 ms`（+4.94%）** |
| **纯物理微弱降频（~3%）** | 同负载 `[2048×3]` A-B-A 校验 | 64 对齐 DP 调 token 因 hipBLASLt 跳变反降 **`-5.76%`**；EPLB 调载稳定提升 **`+1.73%`**（折算整层稳态 ~`0.8%–1.2%`） |
| **hipBLASLt M 跳变实测** | GPU 0 独立扫 4 个 BF16 GEMM（`M=3840..7680`） | `6144`（`2306 µs`）→ `6208` 暴涨 `+126.5 µs`（反慢于 `6272` 的 `2372 µs`）；平滑线性区 `5120..5888` |
| **ROCm Event 插桩验证** | GPU 1 60 层 GEMM（0 vs 120 Events） | Eager 开销 **`+3.5 µs/Event`（+13%）**；HIP Graph 内 `elapsed_time` 抛 `hipErrorInvalidHandle` |

### 6.1 `MegaMoeOp` 内置同层多步热点拉平（`route_state`）`[实测]`
- **架构（零外部控制器、零超参、纯 FlyDSL、可入 CUDA Graph）**：
  1. 每层仅维护一个静态一维 `int32` GPU 张量 `state = op.make_route_state(log2phy, replica_count)`（含 `lut[E_log, 16]`、基线 `log2phy/rep_cnt`、多步历史热度 `ema[E_log]` 与 8 步窗口计数器 `step_cnt`），前向直接传 `op(x, wts, logical_ids, route_state=state)`。
  2. `dispatch.py` `prepare_phase` 复用 `p_trace` 完成 16 槽确定性哈希查表（0 新增内核参数），并在 Pass 2 按 `1/8` 分层块采样（`(bid & 7) == 1`）经空闲 LDS 聚合逻辑专家计数写入 `step_hist`。
  3. `MegaMoeOp.__call__` 末尾同流追加 1-CTA FlyDSL 内核 `compile_route_state_update`（避免给 GEMM1/GEMM2 引入 VGPR 压力）：第 0 步立即生效、此后每 8 步更新一次多步 EMA（`alpha = 1/4`），将单副本专家计入各卡基线负载，再对多副本专家做两级 LDS 水填充（热专家优先，2 副本 O(1) 闭式分配 + 256 线程并行写回 16 槽 `lut`）。
- **DeepSeek-V4.1-Flash 形状 4×MI355X 实测**（`H=5120, I=2304, K=6, swiglu_limit=10.0, 2048 tok/rank`，4 层 CUDA Graph；EP4 按单卡等价 EP8 `384+32=416` [`epr=52`, +8.3% 冗余] 与 `384+64=448` [`epr=56`, +16.7% 冗余]，单卡 48 主专家 + 4/8 冗余副本，比特一致性 `max_diff = 0.000000`）：

| 冗余配置 | 场景 | Static EPLB 50/50（host / kernel） | `route_state`（host / kernel） | 核内提速 | 端到端提速 | 卡间负载 `rank%` 变化 |
|---|---|---:|---:|---:|---:|---|
| **+8.3%（等价 `384+32`）** | 均匀 Zipf（无突发） | `744.5 / 737.7 µs` | `779.9 / 767.3 µs` | `-4.01%` | `-4.76%` | `[24.7..25.7]` → `[23.5..26.4]` |
| **+8.3%（等价 `384+32`）** | 中等突发（R1 `34.2%`） | `1053.2 / 916.9 µs` | **`793.7 / 780.2 µs`** | **`+14.91%`** | **`+24.64%`** | `[21.5, 34.2, 21.9, 22.3]` → **`[25.8, 26.9, 22.7, 24.6]`** |
| **+8.3%（等价 `384+32`）** | 重度突发（R1 `44.3%`） | `1192.9 / 1123.3 µs` | **`1051.7 / 990.8 µs`** | **`+11.80%`** | **`+11.83%`** | `[18.2, 44.3, 18.5, 19.0]` → **`[22.4, 38.0, 19.0, 20.6]`** |
| **+16.7%（等价 `384+64`）** | 均匀 Zipf（无突发） | `752.7 / 745.7 µs` | `770.3 / 754.7 µs` | `-1.21%` | `-2.33%` | `[24.6..26.0]` → `[22.8..26.4]` |
| **+16.7%（等价 `384+64`）** | 中等突发（R1 `33.0%`） | `902.1 / 893.6 µs` | **`776.5 / 759.2 µs`** | **`+15.04%`** | **`+13.93%`** | `[22.1, 33.0, 21.7, 23.2]` → **`[26.7, 25.8, 23.0, 24.4]`** |
| **+16.7%（等价 `384+64`）** | 重度突发（R1 `42.2%`） | `1072.0 / 1061.5 µs` | **`895.8 / 880.7 µs`** | **`+17.03%`** | **`+16.43%`** | `[19.1, 42.2, 18.8, 20.0]` → **`[24.4, 32.8, 20.8, 22.0]`** |

### 6.2 SGLang 端到端 Serving 实测（`DeepSeek-V4-Flash`，6×MI355X）`[实测]`
- **接入方式**（完整补丁见 `docs/sglang-megamoe-route-state.patch`）：
  - `SGLANG_MORI_MEGAMOE=1` 将 SGLang `--moe-a2a-backend megamoe` 切换到 `mori.ops.mega_moe.MegaMoeOp`（含零拷贝原位 `preshuffle_weights`、`-1` padding sentinel、全层 CUDA Graph 捕获）。
  - `SGLANG_MORI_MEGAMOE_ROUTE_STATE=1` 在 `topk` 中透传原始逻辑专家 ID（`ep_dispatch_algorithm="passthrough"`），从全局未折叠的 `ExpertLocationMetadata.physical_to_logical_map` 构建每层 `route_state`（并在慢环 EPLB 重排时原位刷新 `update_route_state_placement`），消除 SGLang 本地副本折叠与 `dynamic` 每层 4 个 PyTorch 重映射 kernel 开销。
- **测试条件**：`DeepSeek-V4-Flash`（43 层，256 逻辑专家，MXFP4 权重，`K=6`），6×MI355X（EP6 + 32 冗余物理专家，总计 288 物理专家、`epr=48`），`--disable-radix-cache`，`chunked_prefill_size=2048/卡`，真实 EPLB 热点布局，全部预热后稳态测量：

| 真实长文本负载（~2K tokens/req） | `static (rs=0)` | `dynamic (rs=0)` | **快环 (`rs=1`)** | vs `static` | vs `dynamic` |
|---|---:|---:|---:|---:|---:|
| **Python 源码 Mega-Prefill** `c=12`（Input tok/s / Med TTFT） | 93,304 / 267.9 ms | 88,607 / 275.0 ms | **98,632 / 252.6 ms** | **+5.7% / -5.7%** | **+11.3% / -8.2%** |
| **Python 源码 Mega-Prefill** `c=36`（Mean / Med TTFT） | 631.3 / 556.9 ms | 685.8 / 612.1 ms | **600.5 / 516.0 ms** | **-4.9% / -7.3%** | **-12.4% / -15.7%** |
| **突发切文档 Mega-Prefill** `c=36`（Input tok/s / Med TTFT） | 92,275 / 569.3 ms | 81,009 / 569.6 ms | **98,470 / 529.4 ms** | **+6.7% / -7.0%** | **+21.6% / -7.1%** |
| **2K 代码+文档混合推理** `64out, c=96`（Out tok/s / Med ITL） | 1,853 / 20.12 ms | 1,387 / 20.85 ms | **1,945 / 19.27 ms** | **+4.9% / -4.2%** | **+40.2% / -7.6%** |
| **OpenAI GSM8K 2K Mega-Prefill** `c=12`（Input tok/s / Med TTFT） | 41,943 / 535.9 ms | 58,783 / 314.8 ms | **62,942 / 283.7 ms** | **+50.1% / -47.1%** | **+7.1% / -9.9%** |
| **OpenAI GSM8K 2K Mega-Prefill** `c=36`（Input tok/s / Med TTFT） | 70,726 / 584.9 ms | 85,590 / 579.8 ms | **91,658 / 552.0 ms** | **+29.6% / -5.6%** | **+7.1% / -4.8%** |
| **OpenAI GSM8K 2K→128 推理** `c=96`（Out tok/s / P99 TTFT） | 2,827 / 1890.3 ms | 2,780 / 1873.7 ms | **2,982 / 1660.5 ms** | **+5.5% / -12.2%** | **+7.2% / -11.4%** |

- **内核快环实测特征**：2K 代码/文档下 43 层真实 EMA 偏斜中位数 `15.2x`（24/43 层触发 LUT 动态倾斜）；2K OpenAI GSM8K 下偏斜中位数 `21.1x`（最高 `33.9x`），**40/43 层**触发非均匀 LUT 注水分流。

### 量化收益预期（5% 物理降频 / 真实线上不均）
- **纯物理 5% 降频（1–2 张慢卡）**：仅配 EPLB 整层预计 **`+1.2%–1.6%`**；叠加无跳变 DP 减载整层预计 **`+2.5%–3.8%`**。
- **真实 AgentX 长短 Prefill 混排 / 专家热点 / 重度降频（>10%）**：DP + EPLB 联合闭环整层预计 **`+5%–25%`**。

---

## 7. 后续演进计划（可选）

1. **透出 `rank_tokens`（`TEL_TOKENS`）**：数据已在 ring buffer，补齐后可支持上层在线自动构建 `M → dp_us` 甜点表、实时标黑 hipBLASLt 坑点。
2. **预编译 Profile 扩展**：在 `MegaMoeOp._builds` 开放可选 `(tile_n, pad_skip, inv_pipe)` 档位参数，方便 D 节点小并发图桶直接选用 `tile_n=256`。
3. **跨节点 RDMA EP 扩展**：在 EP16/EP32 场景将 `all_gather` 扩展至全 EP 组，复用 `LINK_SLOW` 识别 RoCE/AINIC 拥塞慢卡。
