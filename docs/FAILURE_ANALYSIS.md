# 失败、异常与根因分析（Failure Analysis）

本文档完整记录本次 InfraRSI（`512f8ea`）Qwen3.5-9B 8×H100 复现过程中出现的**基础设施故障、LLM 静默降级、自动化调度缺陷及搜索候选失败模式**，保留全部原始历史记录与修复闭环，不做隐藏或事后筛选。

---

## 1. 关键系统与基础设施事件（按时间线）

| 事件编号 | 时间（CST） | 涉及任务 / 模块 | 现象 | 根因 | 修复措施与结果 |
|---|---|---|---|---|---|
| **F1** | 2026-12-17 上午 | `gate3-smoke`（`h100-node-1`） | InfraRSI 报告 `outcome=improved`，看似通过 Gate 3，但实际搜索未获得真实 LLM 先验。 | `openai-compat-llm` 为推理模型，默认 `max_tokens=8000` 且未设 `reasoning_effort`；单次 `prior` 调用在 4 次尝试中共消耗 `24,000` completion tokens（其中 `23,991` 为 `reasoning_tokens`），JSON 输出被截断并在 `300 s` 超时；InfraRSI 捕获异常后**静默回退至 `flat` 先验**（`fallback_count=3`）。 | 1）在 `infrarsi.yaml` 显式设置 `max_tokens: 32768`、`timeout_s: 600` 与 `extra_body: {reasoning_effort: low}`；2）实现 `scripts/validate_llm.py` 严格审计器，将任何 `fallback > 0` 视为硬失败；3）原 `gate3-smoke` 标记为无效保留存档，后续重跑 `gate3-smoke-205407` 以 `3/3` 成功、`0 fallback` 通过严格 Gate 3。 |
| **F2** | 2026-12-17 15:45 | `gate3-smoke-154507`（`h100-node-1`） | 首次 `prior` LLM 调用成功（`9,511` tokens，`prior_source='model'`，`fallback=0`），但随后 `outcome=infrastructure_failure` 中断；前期手动实验阶段另因空挂 Holder 累计空烧约 28 GPU-h。 | 抢占式（Spot）GPU 池回收节点，且早期无双侧防空跑保护与自动断点续跑。 | 建立 Phase 1 可靠性框架：`reproduction/watchdog.py`（双侧空闲检测 + 自动释放集群任务）与 `reproduction/supervisor.py`（独立 `PPID=1` 进程、Pod 重调度等待、SSH 配置刷新、checkpoint 校验与 `infrarsi run --resume` 自动续跑）。 |
| **F3** | 2026-12-17 22:28 – 23:07 | `bcomp-s42`（`h100-node-1`） | 正式跑期间经历多次 SSH 中断与 Spot 抢占（该 Holder 累计 `preemption count: 5`），在 `c15` screen 与 `c15` rescore 阶段出现 `grpc/_channel.py` 传输失败与 `Broken pipe`。 | Spot 节点抢占及 GPU 集群 隧道瞬时断开。 | `supervisor.py` 按设计触发 **2 次自动 checkpoint resume**（第 1 次从 `12/16` screens 续跑，第 2 次在 `16/16` screens 后完成 promotion 复测），保留完整 16 full screens 与 `11/11` LLM 调用（`0 fallback`），最终 `outcome=improved`，完跑后自动释放 `h100-node-1`（`CANCELED`）。 |
| **F4** | 2026-12-17 23:12 | `supervisor_daemon.log`（`bcomp-s43` 启动） | `bcomp-s42` 完跑释放 `h100-node-1` 后，串行拉起 `bcomp-s43` 抛出 `TypeError: expected str, bytes or os.PathLike object, not bool`。 | `experiments.yaml` 中 YAML 未加引号的 `experience: off` 被 PyYAML 解析为布尔值 `False`，直接拼入 `subprocess.Popen` 参数列表。 | 修复 `supervisor.py` 将 `experience` 规范化为字符串 `'off'`/`'on'`，并新增独立隔离的 `s43`/`s44` 种子副本（不修改 `upstream/`）。 |
| **F5** | 2026-12-18 14:10 – 14:14 | `bcomp-s43`（`h100-node-2`）与 `bcomp-s44`（`h100-node-3`） | 两路并行运行的 `bcomp` 同时遭遇 `ssh tunnel ERROR: Unable to connect to proxy: [Errno 60] Operation timed out` 与 `[Errno 8] nodename nor servname provided`，两路均触发 `infrastructure_failure`；随后 `supervisor.py` 调用 集群状态查询 / 任务取消命令 时 `subprocess.run(..., timeout=30)` 抛出未捕获的 `TimeoutExpired` 而退出。 | 本机发生约 3–5 分钟的瞬时外网/DNS 中断，导致 SSH 隧道与集群调度 CLI 同时超时，而 `watchdog.py` 未捕获 `subprocess.TimeoutExpired`。 | 1）修补 `watchdog.py` 对 `query_cluster_task` / `cancel_cluster_task` 捕获 `TimeoutExpired` 并安全降级重试；2）网络恢复后核实两台 Pod 均保持 `RUNNING`（`preemption count: 0`）且 checkpoint 完整，以独立后台进程重启两路 supervisor 自动执行 **resume #1**（`bcomp-s43` 从 `12/16` 续跑并于 14:36:09 完跑自动 `CANCELED`；`bcomp-s44` 从 `10/16` 续跑）。 |
| **F6** | 2026-12-18 14:26 – 14:59 | `bcomp-s44`（`h100-node-3`，`c19` / `c21` probe） | 候选代码补丁在 `GatedDeltaNet` 的 63 步分块循环上叠加 `torch.compile(mode="max-autotune-no-cudagraphs")`，输出 `6,228` 行 `SingleProcess AUTOTUNE bmm` 日志；Attempt 1 运行 16m39s 后触发 SSH `Broken pipe` 并自动重试，重试再次陷入 `AUTOTUNE` 且本机 `infrarsi_cli.py` CPU 占满 100%。 | 1）`runner.py` 以 6h `wall_cap` 覆盖 `launch.timeout_s: 900`，单次 probe 不会在 15 分钟自动超时；2）`executor.py` 的 `stream()` 在读取每一行 stdout 时均对全部历史行执行 `stop(remote_stamped(list(n)))`（**$O(N^2)$ 复杂度**），日志超 6,000 行后本机读取退化至 ~16 行/秒，反向塞满 SSH 管道导致 `Broken pipe`，显著拉高 `bcomp-s44` 搜索阶段 GPU-h（`13.72 GPU-h`）。 | 14:53 人工终止远端停滞的 `c21-probe` 并于 14:57 终止挂起本地 SSH 子进程（保持 `supervisor.py` / `infrarsi_cli.py` 不中断），待 64 KB 管道余量排空后，InfraRSI 于 14:59:21 干净将 `c21` 判为 `infeasible (exit=255)` 跳过（无 `InfrastructureError` 重试）；后续 `c23–c30`（16/16 screens）及 promotion 复测均顺利完跑，于 15:16:12 自动释放 `h100-node-3`（`CANCELED`）。 |

---

## 2. 搜索候选失败模式分类（全 11 组主实验）

所有对照组（`random × 5`、`tpe × 3`）与实验组（`bcomp × 3`）在 16-screen 搜索预算内的全部无效/失败尝试均来自真实训练执行，分为以下 6 类技术根因：

### 2.1 `torch_compile=True` 与 FSDP2 / Liger / Transformers 5.13 兼容性崩溃（最主要旋钮失败）
在当前软件栈（`torch==2.6.0+cu124` + `transformers==5.13.1` + `liger_kernel==0.8.6` + FSDP2）下，全局开启 `--torch_compile true` 会稳定触发两类致命错误：
1. **配对 `use_liger_kernel=True` 时**：抛出 `torch._dynamo.exc.InternalTorchDynamoError: AttributeError: 'SymNodeVariable' object has no attribute 'value'`（`0/30 updates` 立即退出）。
2. **配对 `use_liger_kernel=False` 时**：抛出 `TypeError: 'NoneType' object is not subscriptable`（`0/30 updates` 立即退出）。

**影响**：
- 在 `random × 5`（共 80 次 full screens）中，失败 43 次，其中 **33 次（76.7%）** 直接来自 `torch_compile=True` 崩溃；
- 在 `tpe × 3`（共 48 次 full screens）中，失败 20 次，其中 **10 次（50.0%）** 来自 `torch_compile=True`；
- 在 `bcomp × 3` 中，LLM 初期先验同样将 `torch_compile=True` 视为高收益候选（`c1/c2`），但在 1–2 次失败反馈后即迅速学会关闭全局 `torch_compile=False`，转而通过 `train_patches.py` 对特定子模块（`GatedDeltaNet`、`RMSNorm`、`Attention`/`MLP`）做局部 `torch.compile(..., dynamic=False)`，成功绕开了全局 Dynamo/FSDP2 崩溃！**但也因此产生了一个重要副作用**：`bcomp-s43` 与 `bcomp-s44` 在 `c2` 将 `per_device_train_batch_size=2, gradient_accumulation_steps=1` 与 `torch_compile=True` 捆绑尝试并崩溃，导致后续迭代未再单独探索无 `torch_compile` 的 `bs=2, ga=1` 甜蜜点（而 `random-s43` 与 `tpe-s43` 正是凭借该组合达到 `1.103 s/step`）。

### 2.2 CUDA / Triton 显存溢出（OOM）
- 在 8×H100 80GB（显存上限 `79.6 GiB`）上，当关闭 `gradient_checkpointing=False` 且未开启 `use_liger_kernel=True`（或开启 `bs=2, ga=1` 而未配置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）时，激活值峰值突破 79.18 GiB 触发 `torch.OutOfMemoryError`（常见分配失败 `1.89 GiB` 或 `3.79 GiB`）或 `RuntimeError: Triton Error [CUDA]: out of memory`（如 `tpe-s44` `c6`）。
- 仅当同时开启 `use_liger_kernel=True`（大幅削减 LM Head 交叉熵与 RMSNorm 激活显存）时，`gradient_checkpointing=False` 才可稳定运行；进一步提升至 `bs=2, ga=1` 时，还需配合 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 避免显存碎片 OOM。

### 2.3 代码补丁特有失败模式（仅 `bcomp`）
由于 `bcomp` 允许 LLM 编辑 `train_patches.py`，其 3-step probe 与 full screen 暴露了 5 类代码级失败模式（多数被 3-step probe 低成本拦截，不消耗 16 个 full screen 预算）：
1. **CUDAGraphs 张量覆写冲突**：`bcomp-s43`（`c18`、`c21` probe）尝试对 `GatedDeltaNet.forward` 开启 `torch.compile(mode='reduce-overhead')`，在梯度累积/多层复用下抛出 `RuntimeError: Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run`。
2. **补丁未激活（No-op Probe 拦截）**：InfraRSI 要求补丁打印 `[infrarsi-patch] <site>: active` 以防虚假加速。`bcomp-s42`（`c11` `gc.set_threshold`）与 `bcomp-s43`（`c16/c17/c22/c23/c24` 尝试修补 `torch_chunk_gated_delta_rule` 但未命中实际调用路径）均被 probe 自动判定 `infeasible (no active line)`。
3. **数值发散（NaN/Inf 守卫拦截）**：`bcomp-s44`（`c6` probe）逐层编译 `DecoderLayer.forward` 触发第 2–7 步 `NaN/Inf loss or gradient norm`，被 `no_errors` 校验拦截。
4. **上游函数签名不匹配**：`bcomp-s44`（`c18` probe）重写 `_fast_chunk_gated_delta_rule` 时遗漏 `cu_seqlens` 关键字参数，抛出 `TypeError: got an unexpected keyword argument 'cu_seqlens'`。
5. **编译超时 / 空退出与 EarlyAbort**：`bcomp-s43`（`c5` probe）与 `bcomp-s44`（`c5` probe）出现 `exit code None, 0/30 updates`；另有明显慢于当前 incumbent 的候选被 InfraRSI 提前终止（`EarlyAbort`，`exit=255`，如 `bcomp-s42` `c14`、`bcomp-s43` `c26/c30`、`bcomp-s44` `c4`）。

---

## 3. 各组失败统计汇总表

> 注：本表由 `results/screen_history.csv` 与各运行目录 `search/trace.json`、`run.log` 逐条核对汇总（全部 11 组主实验已完跑定稿）。

| 实验组 | Full Screens（有效 / 失败） | Probes（总数 / 失败或未激活） | 主要失败构成 |
|---|---|---|---|
| `random-s42` | 16（9 / 7） | 0 | 1× OOM，6× `torch_compile` 崩溃 |
| `random-s43` | 16（4 / 12） | 0 | 4× OOM，8× `torch_compile` 崩溃 |
| `random-s44` | 16（9 / 7） | 0 | 2× OOM，5× `torch_compile` 崩溃 |
| `random-s45` | 16（9 / 7） | 0 | 0× OOM，7× `torch_compile` 崩溃 |
| `random-s46` | 16（6 / 10） | 0 | 2× OOM，8× `torch_compile` 崩溃 |
| `tpe-s42` | 16（11 / 5） | 0 | 2× OOM，3× `torch_compile` 崩溃 |
| `tpe-s43` | 16（7 / 9） | 0 | 5× OOM，4× `torch_compile` 崩溃 |
| `tpe-s44` | 16（10 / 6） | 0 | 3× OOM（含 1× Triton OOM），3× `torch_compile` 崩溃 |
| `bcomp-s42` | 16（11 / 5） | 13（2） | Full: 3× `torch_compile`，1× OOM，1× EarlyAbort；Probe: 1× `torch_compile`，1× no-active |
| `bcomp-s43` | 16（13 / 3） | 17（10） | Full: 1× OOM，2× EarlyAbort；Probe: 2× `torch_compile`，2× CUDAGraphs，1× timeout/None，5× no-active |
| `bcomp-s44` | 16（14 / 2） | 14（7） | Full: 1× `torch_compile`，1× EarlyAbort；Probe: 2× `torch_compile`，1× timeout/None，1× NaN/Inf，1× OOM，1× 签名 TypeError，1× max-autotune 编译超时（exit=255） |

---

## 4. 噪声与口径说明（对复现判定的影响）

1. **单次 `c0` 参考基线波动**：各组独立测得的 `c0` 参考步时介于 `1.6245 s` – `1.6965 s`（例如 `bcomp-s43` 首次 `c0=1.6965 s`，promotion 复测 `c0=1.6442 s`，`-3.1%`；`bcomp-s44` `c0=1.6854 s`），主要由 GPU 集群 共享物理机环境噪声与冷启动抖动引起。因此，主对照表采用 `baseline-ref` 3 次均值 `orig=1.6337 s`（极差 `0.29%`）和 `convfix=1.4976 s`（极差 `1.00%`）作为统一分母，同时并行报告 InfraRSI 内部 `paired` 复测加速比，确保跨组比较公平无偏。
2. **Collector Rescore 去重修补**：`bcomp-s43` 在连续两次 EarlyAbort（`c26`、`c30`）后，InfraRSI 自动执行了一次不计入预算的 incumbent 噪声复核（`c15 rescore`，`1.244 s vs 1.243 s`，`+0.04%`）。已修正 `reproduction/collect_results.py` 过滤规则（仅计 `fidelity=='full' and steps!=3` 且排除 `kind=='rescore'` 或按预算截断），避免 16-screen 曲线出现第 17 个伪节点。
