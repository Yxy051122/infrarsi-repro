# InfraRSI（arXiv 2611.11558）Qwen3.5-9B 8×H100 复现报告

**完成日期**：2026-12-18  
**上游版本**：`upstream/` 固定于 commit `512f8ea784054f4ca3331d03cc6589267a4cbdf5`（全程只读未改动）  
**实验规模**：11 组主实验（`random × 5`、`tpe × 3`、`bcomp × 3`）+ 2 组 3 次基线（`orig`、`convfix`）+ Gate 1–3 门槛验证（8× NVIDIA H100 80GB HBM3）  
**核心声明**：本次 `bcomp` 实验使用OpenAI 兼容推理 LLM 后端（非 Claude Opus）（`--capability 0.9`，`reasoning_effort=low`）替代原论文的 Claude Opus，仅覆盖 Qwen3.5-9B（Q9）单任务与还原脚本/公开 UltraChat 数据集。**本次复现检验的是论文核心结论（C1–C4 现象），而非逐数字复现 Table 4（不能当作 Claude Opus Table 4 的复现或否定）。**

---

## 1. 执行摘要（Executive Summary）

我们在 8×H100 GPU 集群上完成了 InfraRSI Qwen3.5-9B SFT 任务的全套对照与 LLM 驱动搜索实验（共 11 组 16-screen 主矩阵实验，全部完跑且通过独立 promotion 复测；3 组 `bcomp` 累计 `39/39` 次 LLM 调用成功、`0 fallback`、`529,504` tokens；所有 GPU 集群 GPU 任务均已释放并核验归零）。

| 策略 | 有效组数 (`n`) | 复测步时均值 (s) | 相对 `orig` 加速比<br>均值 ± 标准差 [最小 – 最大] | 相对 `convfix` 净加速<br>均值 ± 标准差 [最小 – 最大] | 配对复测 (`paired`)<br>均值 [最小 – 最大] | Full Screen 有效率 | 总 GPU-h | 总 LLM Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig` 基线（`baseline-ref`） | 3 | 1.6337 | 1.0000×（极差 0.29%） | — | — | — | — | 0 |
| `convfix` 基线（仅补 `causal_conv1d`） | 3 | 1.4976 | 1.0909×（极差 1.00%） | 1.0000× | — | — | — | 0 |
| **`random`**（无 LLM, s42–s46） | 5 | 1.2460 | **1.3159× ± 0.0923×**<br>[1.2646× – 1.4805×] | 1.2062× ± 0.0846×<br>[1.1592× – 1.3572×] | 1.3191×<br>[1.2608× – 1.4831×] | 46.3%（37/80） | 17.17 | 0 |
| **`tpe`**（无 LLM, s42–s44） | 3 | 1.2236 | **1.3421× ± 0.1207×**<br>[1.2652× – 1.4812×] | 1.2303× ± 0.1107×<br>[1.1598× – 1.3578×] | 1.3423×<br>[1.2553× – 1.4856×] | 58.3%（28/48） | 10.79 | 0 |
| **`bcomp`**（`openai-compat-llm`, SSH 驱动, s42–s44） | 3 | 1.2747 | **1.2834× ± 0.0584×**<br>[1.2161× – 1.3205×] | 1.1765× ± 0.0535×<br>[1.1148× – 1.2105×] | 1.2938×<br>[1.2302× – 1.3292×] | **79.2%**（38/48） | 27.31 | 529,504 |

### 论文核心结论（C1–C4）最终判定

所有判据在正式 `bcomp` 实验启动前锁定（见 `PLAN-bcomp-mac-driver.md` 与 `docs/EXPERIMENT_PROTOCOL.md`），统一归入 **复现成功 / 部分复现 / 未复现 / 证据不足 / 尚未验证** 五类：

| 结论 | 论文论断 | 预先锁定判据 | 最终判定 | 核心依据 |
|---|---|---|---|---|
| **C1** | Qwen3.5-9B 8×H100 基线步时 ≈ 1.62 s | `orig` 3 次均值接近 1.62 s 且波动小；拆分 `convfix` 贡献 | **复现成功** | `orig` 均值 `1.6337 s`（较 1.62 s 差 `+0.85%`，3 次极差 `0.29%`）；Gate 2 SSH 复测 `1.6245 s`（偏差 `-0.56%`，极差 `0.075%`）；单补 `causal_conv1d`（`convfix` `1.4976 s`）仅加速 `1.0909×`。 |
| **C2** | `bcomp` 冷启动 16 screens 可实现显著加速（论文 H100 1.70×） | 3 独立种子相对 `orig` ≥ 1.50× 算方向复现；同时报相对 `convfix` 与代码修改 | **部分复现** | 3 组全部稳定优于 `orig` 与 `convfix`（`vs orig` 均值 `1.2834×`，区间 `1.2161×–1.3205×`；`vs convfix` 均值 `1.1765×`），且 3/3 均生成有效 `train_patches.py` 代码补丁；但**均未达到 ≥ 1.50× 门槛**，亦未自行安装 `causal_conv1d`。 |
| **C3** | 加速来自 LLM 推理而非搜索框架本身 | `bcomp` 最小值 > `random` 最大值才可判有效；区间重叠则报“无法稳定区分”；代码收益单列 | **未复现** | 端到端加速比：`bcomp` 区间 `[1.2161×, 1.3205×]` 与 `random` `[1.2646×, 1.4805×]`、`tpe` `[1.2652×, 1.4812×]` **完全重叠且均值偏低**，在本任务、16-screen 预算及 `openai-compat-llm` 后端下无法证实端到端收益优于无 LLM 对照。**但单列拆解显示**：在 `bs=1, ga=2` 同旋钮子空间内，`bcomp-s43/s44` 依靠代码补丁实现 `1.237–1.244 s`（较纯旋钮平台 `1.272–1.292 s` 额外快 `2.3%–3.5%`），且候选有效率（`79.2%`）远高于 `random`（`46.3%`）和 `tpe`（`58.3%`）。 |
| **C4** | 跨 GPU 经验迁移（`bcomp-xfer`）有助于加速收敛 | 须具备真实跨 GPU 源经验并运行 `bcomp-xfer` | **尚未验证** | 未构建真实跨 GPU 源经验池且未运行 `bcomp-xfer`，不以同机 checkpoint resume 替代。 |

---

## 2. 研究问题与原始实验协议回顾

原论文 InfraRSI（arXiv 2611.11558）提出结合 LLM 先验、代码级 patch 编辑、3-step 快速 probe 与 Bayesian 组合搜索（`bcomp`）的自动化训练系统优化框架，在 Qwen3.5-9B（Q9）8×H100 SFT 任务上报告：
- 基线步时 `1.62 s/update`；
- 冷启动 16 screens（使用 Claude Opus）加速约 `1.70×`（Table 4 含跨 GPU 迁移等配置达 `1.73×`）；
- 并主张加速主要源自 LLM 的系统推理与代码修改能力，而非纯超参搜索框架本身。

由于官方仓库（`512f8ea`）未公开四个任务的原始训练脚本、内部数据集及最终 B-Comp 运行日志，且本次复现无法使用 Claude Opus 账号，我们在实验启动前明确将研究问题锁定为：
> 在同一套不可变上游 InfraRSI 代码（`512f8ea`）、同一模型架构（Qwen3.5-9B）、同规格 8×H100 节点与同预算（16 full screens）下，当 LLM 后端替换为 `openai-compat-llm`（`--capability 0.9`）时，论文核心结论 C1–C4 在多大程度上成立？`bcomp` 与无 LLM 对照组（`random`、`tpe`）的真实差异来自哪里？

完整实验变量与公平性核验见 [`docs/EXPERIMENT_PROTOCOL.md`](./EXPERIMENT_PROTOCOL.md)。

---

## 3. 实际运行环境与架构设计

### 3.1 硬件与软件栈（全部 11 组完全一致）
- **计算节点**：8×H100 抢占式（Spot）GPU 节点（8× NVIDIA H100 80GB HBM3，NVLink 互联，208/192 vCPU，1800 GB RAM）。
- **基础镜像**：`CUDA 12.8.1 / Python 3.10.11 / Ubuntu 22.04 容器镜像`。
- **核心依赖**：`torch==2.6.0+cu124`、`transformers==5.13.1`、`accelerate==1.15.0`、`triton==3.2.0`、`liger_kernel==0.8.6`、`flash-linear-attention==0.5.1`。
- **模型与数据**：`Qwen/Qwen3.5-9B`（8.95B 参数，32 层混合 GatedDeltaNet + Attention 架构），UltraChat 公开数据经 `make_data.py` 打包（8192 行，`seq_len=4096`）。
- **单机 8 卡 NCCL 修复**：所有实验统一注入 `NCCL_NET_PLUGIN=none NCCL_TUNER_PLUGIN=none NCCL_NET=Socket NCCL_SOCKET_IFNAME=eth0`，禁用外部多机网络插件，避免在单机容器内启动崩溃，单机通信正常走 NVLink。
- **训练不变量**：`global_batch = 16`（`per_device_train_batch_size × gradient_accumulation_steps × 8`）、`bf16=true`、`lr=1e-5`、`fsdp="full_shard auto_wrap"`、30 步训练窗口 `[11, 30]`、`verify.tolerance=0.03`。

### 3.2 本地 Driver + 远端 SSHExecutor 架构与前置门槛（Gates 1–3）
因 远端 GPU 节点不直接暴露本地 LLM API 网关，`bcomp` 采用 **本地 Driver（运行 `infrarsi run` + 调用本地 OpenAI 兼容 LLM 端点）+ `SSHExecutor` → 远端 8×H100 节点** 拆分架构，并由独立 `PPID=1` 进程 `reproduction/supervisor.py` 负责双侧防空跑、Spot 抢占自动 `infrarsi run --resume` 与完跑自动释放 GPU（详见 [`docs/EXPERIMENT_PROTOCOL.md`](./INFRASTRUCTURE.md)）。

正式 `bcomp` 启动前依次通过三道硬门槛：
1. **Gate 1（SSH 非交互打通）**：非交互 SSH（`ssh -o BatchMode=yes`） 实测看到 8×H100 与 `/tmp/model`、`/tmp/data`、`/tmp/venv`，**PASS**。
2. **Gate 2（SSH 路径测量一致性）**：在 `h100-node-1/gate2-baseline` 通过 SSH 连续测 3 次 `orig`，均值 `1.6245 s/step`（相对本地 `baseline-ref` 均值 `1.6337 s` 偏差 `-0.56%`，3 次极差 `0.075%`），满足 ±1% 门槛，**PASS**。
3. **Gate 3（严格 LLM 非降级验收）**：
   - 首次 `gate3-smoke` 暴露 `max_tokens=8000` 截断导致 `openai-compat-llm` 推理 token 耗尽并静默回退 `flat` 先验（`0/1` ok，`fallback=3`，见 `docs/FAILURE_ANALYSIS.md` F1），标记为无效存档；
   - 将 `max_tokens` 提至 `32768`、`timeout_s=600` 并设 `extra_body: {reasoning_effort: low}` 后，`gate3-smoke-154507` 首次验证 `1/1` ok、`prior=model`、`0 fallback`（中途 Spot 抢占中断）；
   - `gate3-smoke-205407` 以 **`3/3` LLM 调用成功、`fallback=0`、`prior_source='model'`、`17,942` tokens** 严格通过，**PASS**。

---

## 4. 完整实验矩阵与结果明细

数据由 [`reproduction/collect_results.py`](../reproduction/collect_results.py) 自动扫描全部原始 `result.json`、`search/trace.json` 与 `llm_calls/*.json` 生成（对应标准表：[`results/experiments.csv`](../results/experiments.csv)、[`results/summary.csv`](../results/summary.csv)、[`results/screen_history.csv`](../results/screen_history.csv)、[`results/llm_usage.csv`](../results/llm_usage.csv)、[`results/gpu_usage.csv`](../results/gpu_usage.csv)）。

### 4.1 全部 11 组主实验 + 3 组 Gate 3 审计明细

| 实验 ID | 策略 | Seed | Run Node | 状态 | Paired `c0` (s) | 最终复测步时 (s) | `vs orig` (1.6337s) | `vs convfix` (1.4976s) | `paired` 加速 | Best Screen | Valid / Full | Probes | 改代码 | GPU-h | LLM OK/总 | Fallback | LLM Tokens | Resumes |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `random-s42` | random | 42 | `run-rand-s42` | improved | 1.6684 | 1.2832 | 1.2731× | 1.1670× | 1.2879× | 10 | 9/16 | 0 | 否 | 3.65 | 0/0 | 0 | 0 | 0 |
| **`random-s43`** | random | 43 | `run-rand-s43` | improved | 1.6971 | **1.1035** | **1.4805×** | **1.3572×** | **1.4831×** | 2 | 4/16 | 0 | 否 | 3.04 | 0/0 | 0 | 0 | 0 |
| `random-s44` | random | 44 | `run-rand-s44` | improved | 1.6715 | 1.2919 | 1.2646× | 1.1592× | 1.2608× | 1 | 9/16 | 0 | 否 | 3.65 | 0/0 | 0 | 0 | 0 |
| `random-s45` | random | 45 | `run-rand-s45` | improved | 1.6511 | 1.2793 | 1.2770× | 1.1706× | 1.2749× | 1 | 9/16 | 0 | 否 | 3.58 | 0/0 | 0 | 0 | 0 |
| `random-s46` | random | 46 | `run-rand-s46` | improved | 1.6496 | 1.2722 | 1.2841× | 1.1771× | 1.2888× | 7 | 6/16 | 0 | 否 | 3.24 | 0/0 | 0 | 0 | 0 |
| `tpe-s42` | tpe | 42 | `run-tpe-s42` | improved | 1.6875 | 1.2913 | 1.2652× | 1.1598× | 1.2553× | 16 | 11/16 | 0 | 否 | 3.82 | 0/0 | 0 | 0 | 0 |
| **`tpe-s43`** | tpe | 43 | `run-tpe-s43` | improved | 1.6680 | **1.1030** | **1.4812×** | **1.3578×** | **1.4856×** | 8 | 7/16 | 0 | 否 | 3.29 | 0/0 | 0 | 0 | 0 |
| `tpe-s44` | tpe | 44 | `run-tpe-s44` | improved | 1.6814 | 1.2765 | 1.2799× | 1.1732× | 1.2860× | 13 | 10/16 | 0 | 否 | 3.68 | 0/0 | 0 | 0 | 0 |
| `bcomp-s42` | bcomp | 42 | `h100-node-1` | improved | 1.6559 | 1.3434 | 1.2161× | 1.1148× | 1.2302× | 13 | 11/16 | 13 | **是** | 6.13 | 11/11 | **0** | 122,165 | 2 |
| `bcomp-s43` | bcomp | 43 | `h100-node-2` | improved | 1.6965 | 1.2437 | 1.3136× | 1.2042× | 1.3221× | 11 | 13/16 | 17 | **是** | 7.46 | 16/16 | **0** | 243,026 | 1 |
| **`bcomp-s44`** | bcomp | 44 | `h100-node-3` | improved | 1.6854 | **1.2371** | **1.3205×** | **1.2105×** | **1.3292×** | 13 | **14/16** | 14 | **是** | 13.72 | 12/12 | **0** | 164,313 | 1 |
| *`gate3-smoke`* *(无效存档)* | bcomp (gate) | 42 | `h100-node-1` | improved | 1.6220 | 1.5191 | 1.0755× | 0.9859× | 1.0657× | 2 | 1/2 | 0 | 否 | 1.03 | 0/1 | **3** | 33,327 | 0 |
| *`gate3-smoke-154507`* | bcomp (gate) | 42 | `h100-node-1` | infra_fail | 1.6339 | 1.6339 | 0.9999× | 0.9166× | — | — | 0/0 | 0 | 否 | 0.42 | 1/1 | 0 | 9,511 | 0 |
| *`gate3-smoke-205407`* *(严格通过)* | bcomp (gate) | 42 | `h100-node-1` | no_change | 1.6691 | 1.6270 | 1.0041× | 0.9205× | — | 2 | 1/2 | 2 | 否 | 1.52 | 3/3 | **0** | 17,942 | 0 |

### 4.2 严格 LLM 审计汇总（`bcomp × 3`）

经 `scripts/validate_llm.py` 对全部 `llm_calls/*.json` 与 `search/trace.json` 逐文件审计：
- **`bcomp-s42`**：`11/11` 成功，`fallback=0`，`prior_source='model'`，Prompt `64,790` + Completion `57,375`（含 Reasoning `38,681`）= **`122,165` tokens**。
- **`bcomp-s43`**：`16/16` 成功，`fallback=0`，`prior_source='model'`，Prompt `132,240` + Completion `110,786`（含 Reasoning `79,585`）= **`243,026` tokens**。
- **`bcomp-s44`**：`12/12` 成功，`fallback=0`，`prior_source='model'`，Prompt `85,527` + Completion `78,786`（含 Reasoning `54,696`）= **`164,313` tokens**。
- **主矩阵 `bcomp` 合计**：**`39/39` 次调用成功、`0` 次降级回退、`529,504` 总 tokens**（Prompt `282,557` + Completion `246,947`，其中 Reasoning `172,962` 占输出 token 的 `70.0%`）。

---

## 5. 可视化分析（5 张核心图表）

全部图表由 [`scripts/generate_figures.py`](../scripts/generate_figures.py) 自动生成，完整展示每个独立种子（不隐藏小样本方差）：

### 图 1：16-Screen 收敛曲线（Best-so-Far Speedup）
![Search Convergence](../results/figures/convergence.png)
- `random` 与 `tpe` 在早中期（第 1–8 轮）即由 `s43` 命中 `bs=2, ga=1` 跃升至 `1.48×`，其余种子快速收敛至 `1.26×–1.28×` 平台后停滞；
- `bcomp` 在第 1–4 轮完成对全局 `torch_compile=True` 崩溃的规避后，第 5–13 轮通过迭代编辑 `train_patches.py` 持续稳步爬升（`s43` 在 screen 11 达 `1.314×`，`s44` 在 screen 13 达 `1.321×`）。

### 图 2：最终复测加速比分布（相对 `orig` 与相对 `convfix`）
![Speedup Distribution](../results/figures/speedup_distribution.png)
- 清楚呈现 `random` 与 `tpe` 的**双峰分化**：命中 `bs=2, ga=1` 的种子（`random-s43`, `tpe-s43`）位于 `1.48×`，未命中的 6 组紧密聚集在 `1.265×–1.284×`；
- `bcomp-s43`（`1.314×`）与 `bcomp-s44`（`1.321×`）稳定高于所有未命中 `bs=2, ga=1` 的 `random`/`tpe` 种子，但 3 组整体区间 `[1.216×, 1.321×]` 仍被 `random`/`tpe` 的 `[1.265×, 1.481×]` 所覆盖，且全部低于 C2 的 `1.50×` 门槛。

### 图 3：基线复现与端到端步时对比
![Baseline Comparison](../results/figures/baseline_comparison.png)
- 直观展示 `Repro orig (1.6337 s)` 与论文 Table 4 `1.620 s` 的高度贴合（C1），以及 `convfix (1.4976 s, 1.09×)` 在总加速中的有限占比。

### 图 4：搜索效率（候选有效率与最优发现轮次）
![Search Efficiency](../results/figures/search_efficiency.png)
- `bcomp` 凭借 LLM 对失败堆栈的即时诊断，full screen 有效率达到 **`79.2%`**（`s42: 69%`、`s43: 81%`、`s44: 88%`），显著高于 `tpe`（`58.3%`）与 `random`（`46.3%`）；后两者将 40%–75% 的预算耗费在 `torch_compile=True` 崩溃与 OOM 上。

### 图 5：算力成本（GPU-h）与加速比权衡
![Cost vs Speedup](../results/figures/cost_vs_speedup.png)
- `random`（均值 `3.43 GPU-h/组`）与 `tpe`（均值 `3.60 GPU-h/组`）仅运行 16 次 full screens + promotion，耗时紧凑；
- `bcomp` 额外运行 13–17 次 3-step probe 及代码编译（尤其 `bcomp-s44` 探索 `max-autotune-no-cudagraphs` 触发长时 Triton autotune），单组 GPU-h 升至 `6.13–13.72 GPU-h`（均值 `9.10 GPU-h`，为无 LLM 对照组的 `2.6×`），外加每组 `122k–243k` LLM tokens。

---

## 6. 胜出配置拆解与机制洞察：为何 `bcomp` 输给了 `s43` 却赢了同旋钮代码优化？

所有导出配置见 [`results/best_configs/`](../results/best_configs/)，全部代码补丁见 [`results/patches/`](../results/patches/)。

### 6.1 全场最快的旋钮甜蜜点（`1.103 s/step`，`1.481×` vs `orig`）
`random-s43`（`c2`, `1.1035 s`）与 `tpe-s43`（`c8`, `1.1030 s`）独立发现了完全一致的高收益组合：
- `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 1`（保持 `global_batch = 16` 不变，但将每步 micro-batch 数减半，直接削减一半 FSDP all-gather / reduce-scatter 与前反向 kernel 启动开销）；
- `gradient_checkpointing = False`（消除重计算）；
- `use_liger_kernel = True`（融合 CrossEntropy 与 RMSNorm，大幅削减 248k 词表 logits 峰值显存，使 `gc=False` 在 80GB H100 上不 OOM）；
- `PYTORCH_CUDA_ALLOC_CONF = expandable_segments:True`（缓解 `bs=2, gc=False` 下的显存碎片 OOM）；
- `optim = adamw_torch_fused`（融合优化器步进）+ `torch_compile = False`（规避全局 Dynamo/FSDP2 崩溃）。

### 6.2 `bcomp` 错失 `bs=2, ga=1` 的直接根因（耦合失败偏置）
检查 `bcomp-s43` 与 `bcomp-s44` 的早期探索轨迹可以明确看到原因：
- 两组都在第 2 个候选（`c2`）就**同时开启了** `per_device_train_batch_size=2, gradient_accumulation_steps=1` **与** `torch_compile=True`；
- 该候选因 `torch_compile=True` 在当前软件栈下必然触发 Dynamo/TypeError 崩溃（`0/30 updates`）；
- 搜索算法与 LLM 在收到 `c2` 失败反馈后，虽然学会了关闭 `torch_compile=False`，却将随后 14 轮预算集中投放在已经验证稳定有效的 `bs=1, ga=2` 基底上做增量代码补丁微调，**再未单独测试 `bs=2, ga=1 + torch_compile=False + expandable_segments:True`**；
- 而 `bcomp-s42` 甚至始终停留在 `use_liger_kernel=False, gradient_checkpointing=True` 的配置上，纯靠代码补丁做局部改进。

### 6.3 `bcomp` 真实产出的 `train_patches.py` 代码级收益（`random`/`tpe` 无法实现）
尽管未能命中 `bs=2, ga=1`，3 组 `bcomp` 均在 `train_patches.py` 中生成了语法正确、经 `[infrarsi-patch] ... active` 探针实证激活、并通过 30-step 精度与 promotion 复测校验的真实 PyTorch/Inductor 代码优化：

| 实验组 | 胜出配置基底 | `train_patches.py` 核心机制 | 复测步时 | 相对同基底纯旋钮平台收益 |
|---|---|---|---:|---|
| `bcomp-s42` (`c15`) | `bs=1, ga=2, liger=False, gc=True, adamw_torch` | **40% 选择性重计算**（覆写 `torch.utils.checkpoint.checkpoint` 跳过 60% 层重计算）+ 挂钩 `from_pretrained` 对全部 `RMSNorm` 局部 `torch.compile` | `1.3434 s` (`1.216×`) | 相对 `orig`（同旋钮配置）纯靠代码提速 **`+21.6%`** |
| `bcomp-s43` (`c20`) | `bs=1, ga=2, liger=True, gc=False, fused, tf32=True` | 扫描 `transformers.models` 定位 `GatedDeltaNet.forward`，局部应用 `torch.compile(dynamic=False)` + 开启 Inductor `aggressive_fusion / shape_padding / permute_fusion = True`，成功绕开全局 `torch_compile` 崩溃 | `1.2437 s` (`1.314×`) | 较同基底最佳无 LLM 结果（`1.2722–1.2793 s`）额外提速 **`+2.3% ~ +2.9%`** |
| `bcomp-s44` (`c25`) | `bs=1, ga=2, liger=True, gc=False, adamw_torch, tf32=True, expandable_segments` | 挂钩 `from_pretrained` 对全部 `GatedDeltaNet`、`RMSNormGated`、`Attention` 及非 Liger `MLP` 应用 `torch.compile(dynamic=False, mode="max-autotune-no-cudagraphs")` + 覆写 `torch.optim.AdamW.__init__` 强制 `fused=True, foreach=False` | **`1.2371 s`** (`1.321×`) | 较同基底最佳无 LLM 结果（`1.2722–1.2793 s`）额外提速 **`+2.8% ~ +3.4%`** |

> **关键推论**：如果将 `bcomp-s44` 的局部子模块编译补丁叠加在 `random-s43/tpe-s43` 的 `bs=2, ga=1` 旋钮组合上，理论上步时有望逼近 ~`1.06 s`（~`1.54×` vs `orig`），但 `bcomp` 在 16-screen 冷启动预算内未能同时完成“解耦探索 `bs=2, ga=1`”与“代码补丁优化”两项任务。这揭示了当前 LLM 搜索脚手架的一个真实短板：**多旋钮打包试错导致的失败归因混淆（credit-assignment entanglement）**。

---

## 7. 算力、Token 成本与失败异常汇总

- **主矩阵有效计算耗时**：`55.27 GPU-h`（`random`: `17.17`、`tpe`: `10.79`、`bcomp`: `27.31`），加上 Gate 3 验证（`2.97 GPU-h`）与基线测量，全部运行均在结束后核验释放，**集群剩余 GPU 占用 = 0**（`h100-node-3`、`h100-node-2`、`h100-node-1` 均已验证 `CANCELED`）。
- **主要基础设施与候选失败事件（F1–F6）**：完整记录于 [`docs/FAILURE_ANALYSIS.md`](./FAILURE_ANALYSIS.md)，涵盖：
  - F1：`openai-compat-llm` 推理 token 在 `max_tokens=8000` 截断导致静默 `flat` 降级（已修复并严格零容忍校验）；
  - F2/F3：Spot 节点抢占（`h100-node-1` 累计抢占 5 次，触发 2 次自动 checkpoint resume 完整收官）；
  - F4：`experiments.yaml` 布尔值解析缺陷（已修复）；
  - F5：本机瞬时外网/DNS 中断导致 `bcomp-s43`/`s44` 同时断连与 集群状态查询/释放命令 超时（已加固 `watchdog.py` 超时捕获并各触发 1 次自动 resume 完整收官）；
  - F6：`bcomp-s44` `c19/c21` `max-autotune` 编译超时拉高 GPU-h（最终安全跳过并顺利完跑）。

---

## 8. 局限性（Explicit Limitations）

为防止过度解读本复现结果，必须明确以下六项局限：
1. **LLM 后端不同（替代推理模型 ≠ Opus）**：本次使用OpenAI 兼容推理 LLM 后端（非 Claude Opus）（`reasoning_effort=low`）替代原论文的 Claude Opus。模型先验知识、代码生成质量与对失败归因的敏感度存在本质差异，因此**不可将本次 C2/C3 结论直接等同于否定原论文使用 Claude Opus 的 Table 4 结果**。
2. **单任务范围**：仅复现 Qwen3.5-9B（Q9）单机 8×H100 任务，未覆盖论文其余 3 个不同架构/规模的训练任务。
3. **训练脚本与数据集还原**：`job/train_hf.py` 按上游公开夹具还原，数据采用公开 UltraChat 而非论文内部数据；虽基线步时高度一致（`1.6337 s` vs `1.62 s`），但软件栈版本差异（如 `torch 2.6 + transformers 5.13 + liger 0.8.6` 下全局 `torch_compile=True` 100% 崩溃）显著改变了搜索地形。
4. **样本量较小**：`bcomp` 与 `tpe` 各 `n=3`、`random` `n=5`，在双峰分布（`1.27×` vs `1.48×`）下个体种子方差较大，故本文展示全部单点而非依赖参数检验。
5. **Spot 抢占与网络恢复噪声**：3 组 `bcomp` 均经历 1–2 次 checkpoint resume，且各组单次 `c0` 基线在 `1.625–1.697 s` 之间存在约 2%–4% 节点噪声（已通过统一 `orig=1.6337 s` / `convfix=1.4976 s` 与内部 `paired` 三口径并行汇报对冲）。
6. **C4 尚未验证**：未执行跨 GPU 迁移实验（`bcomp-xfer`）。

---

## 9. 产物索引与复现步骤

- **实验协议与公平性核验**：[`docs/EXPERIMENT_PROTOCOL.md`](./EXPERIMENT_PROTOCOL.md)
- **架构设计与可靠性自检**：[`docs/EXPERIMENT_PROTOCOL.md`](./INFRASTRUCTURE.md)
- **失败根因全记录（F1–F6）**：[`docs/FAILURE_ANALYSIS.md`](./FAILURE_ANALYSIS.md)
- **可重复执行操作手册**：[`README.md`](./REPRODUCTION_GUIDE.md)
- **标准化数据表**：[`results/experiments.csv`](../results/experiments.csv)、[`results/summary.csv`](../results/summary.csv)、[`results/screen_history.csv`](../results/screen_history.csv)、[`results/llm_usage.csv`](../results/llm_usage.csv)、[`results/gpu_usage.csv`](../results/gpu_usage.csv)
- **导出的最优配置与代码补丁**：[`results/best_configs/`](../results/best_configs/)、[`results/patches/`](../results/patches/)
- **全部 5 张图表**：[`results/figures/`](../results/figures/)

一键重算全部数据表与图表（0 GPU，约 10 秒）：
```bash
cd /path/to/infrarsi-repro
python3 reproduction/collect_results.py
python3 scripts/generate_figures.py
```
