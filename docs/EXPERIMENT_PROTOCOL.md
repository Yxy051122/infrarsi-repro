# 实验协议与公平性核验（Experiment Protocol）

本文档固定本次 InfraRSI（arXiv 2611.11558，上游代码锁定在提交 `512f8ea`）Qwen3.5-9B 8×H100 复现的实验变量、基线口径、预算定义、种子隔离规则与论文核心结论（C1–C4）的预先判定标准。所有判据在正式 `bcomp` 实验启动前锁定（见 `PLAN-bcomp-mac-driver.md`），不随最终实验结果事后调整。

---

## 1. 复现目标与论文核心结论（C1–C4）

由于原论文未公开四个任务的原始训练脚本、内部数据与最终 B-Comp 运行日志，且本次使用OpenAI 兼容推理 LLM 后端（非 Claude Opus） 替代论文中的 Claude Opus，本次复现检验的是**论文核心结论（现象）而非逐字复现 Table 4 数字**：

| 结论编号 | 论文核心论断 | 预先锁定的检验方法与判据 |
|---|---|---|
| **C1** | Qwen3.5-9B 8×H100 基线步时 ≈ 1.62 s | 原始配置（`orig`）实测 3 次，均值接近论文 1.62 s 且波动小；同时跑 3 次仅补 `causal_conv1d` 的 `convfix` 基线，拆出“仅补缺失依赖”的贡献。 |
| **C2** | LLM 驱动搜索（`bcomp` 冷启动，16 screens）可带来显著加速（论文 H100 1.70×） | 3 个独立种子（s42/s43/s44）运行 `bcomp` 冷启动（`--experience off`，`--capability 0.9`）；方向复现判据为最终复测相对 `orig` ≥ 1.50×（同时报告相对 `convfix` 净加速，并检查是否发现超出已知修复的代码/旋钮优化）。 |
| **C3** | 加速收益来自 LLM 推理而非搜索框架本身 | 在同模型、同硬件、同预算（16 screens）下对比 `bcomp × 3`、`random × 5`（s42–s46）与 `tpe × 3`（s42–s44）。**判定规则**：若 `bcomp` 最小值 > `random` 最大值，可判定 LLM 有效；若区间重叠，如实报告“在该任务与预算下无法稳定区分”；若 `bcomp` 产生了 `random/tpe` 无法实现的代码修改收益，单独拆解报告。 |
| **C4** | 跨 GPU 经验迁移有助于加速收敛 | 需具备原论文定义的“源 GPU 经验 → 目标 GPU”跨硬件迁移流程（`bcomp-xfer`）；缺少真实跨 GPU 源经验或未执行时明确标为“尚未验证”，不得用同机 checkpoint resume 替代。 |

每项结论统一归入以下五类之一：**复现成功 / 部分复现 / 未复现 / 证据不足 / 尚未验证**。

---

## 2. 实验变量与跨组公平性核验

所有对照组（`random`、`tpe`）与实验组（`bcomp`）均在严格一致的硬件、镜像、模型、数据、搜索预算与测量窗口下运行：

| 变量 | 统一设置 | 核验状态 |
|---|---|---|
| 上游代码版本 | `upstream/` 固定于 commit `512f8ea784054f4ca3331d03cc6589267a4cbdf5`（只读不改） | 一致 |
| 模型 | `Qwen/Qwen3.5-9B`（8.95B 参数，32 层，hidden=4096，FFN=12288，vocab=248320） | 一致 |
| 硬件 | 8×H100 GPU 集群节点（8× NVIDIA H100 80GB HBM3） | 一致 |
| 容器镜像 | `CUDA 12.8.1 / Python 3.10.11 / Ubuntu 22.04 容器镜像` | 一致 |
| 软件栈核心版本 | `torch==2.6.0+cu124`、`transformers==5.13.1`、`accelerate==1.15.0`、`triton==3.2.0`、`liger_kernel==0.8.6`、`flash-linear-attention==0.5.1` | 一致 |
| 数据集与打包 | UltraChat 公开数据经 `make_data.py` 打包（8192 行，固定 `seq_len=4096`） | 一致 |
| 单机 8 卡 NCCL | `NCCL_NET_PLUGIN=none NCCL_TUNER_PLUGIN=none NCCL_NET=Socket NCCL_SOCKET_IFNAME=eth0`（禁用外部多机网络插件，确保单机 8 卡走 NVLink） | 一致 |
| 搜索预算 | `screens: 16`（完整 30-step screen 次数；3-step 快速 probe 不计入 16 个 full screen 预算） | 一致 |
| 测量窗口 | `steps: 30`，计时窗口 `window: [11, 30]`（前 10 步 warmup，后 20 步稳态平均） | 一致 |
| 训练不变量 | `global_batch = per_device_train_batch_size * gradient_accumulation_steps * gpus = 16`、`bf16=true`、`lr=1e-5`、`seq_len=4096`、`fsdp="full_shard auto_wrap"` | 一致 |
| 校验容差 | `verify.tolerance: 0.03`（检查完整性、无 NaN/Inf、loss/grad 一致性、promotion 复测一致性） | 一致 |
| 搜索空间（11 旋钮） | `optim`、`use_liger_kernel`、`torch_compile`、`gradient_checkpointing`、`tf32`、`dataloader_num_workers`、`dataloader_pin_memory`、`per_device_train_batch_size`、`gradient_accumulation_steps`、`fsdp_config`、`PYTORCH_CUDA_ALLOC_CONF` | 一致 |
| 代码可修改范围 | `mutable: [train_patches.py]`；`frozen: [train_hf.py, fsdp_v2.json, fsdp_v2_noreshard.json]`（仅 `bcomp` 具备 LLM 代码修改能力，符合原论文定义） | 一致 |
| LLM 能力参数 | `bcomp` 统一显式固定 `--capability 0.9`（对齐论文 Opus 默认档位，避免未知模型名落回 0.6 导致搜索脚手架变化） | 一致 |

---

## 3. 三种加速比统计口径

为兼顾“跨组统一基准”与“InfraRSI 内部配对复测”，所有结果表同时保留三种口径：

1. **相对 `orig` 统一基线（主对照口径）**：
   $$\text{speedup}_{\text{orig}} = \frac{1.6337\text{ s}}{\text{best\_step\_time}}$$
   其中 `1.6337 s` 为 `baseline-ref` 实测 3 次 `orig` 均值（3 次极差 0.29%，loss=1.10970）。
2. **相对 `convfix` 统一基线（扣减缺失内核修复后的净加速）**：
   $$\text{speedup}_{\text{convfix}} = \frac{1.4976\text{ s}}{\text{best\_step\_time}}$$
   其中 `1.4976 s` 为 `baseline-ref` 实测 3 次 `convfix` 均值（仅补 `causal_conv1d`，相对 `orig` 加速 `1.091×`，loss=1.10957）。
3. **配对复测加速比（`paired`，InfraRSI Promotion 口径）**：
   $$\text{speedup}_{\text{paired}} = \frac{\text{ref\_step\_time}_{\text{paired}}}{\text{promoted\_rerun\_step\_time}}$$
   即每次实验内部先跑一次 `c0` 参考基线，再在 promotion 阶段对胜出方案做一次独立复测所得的加速比。

---

## 4. 种子隔离与冷启动保证

- **不修改 `upstream/`**：seed 43 / 44 的随机种子通过在独立副本（独立任务目录 `setup.sh` 或 `reproduction/seeds/s{43,44}/infrarsi_src/`）中覆写 `project/flow.py` 的默认 `seed` 字段实现，`upstream/` 保持纯净。
- **独立 `INFRARSI_HOME` 与工作目录**：每次正式运行拥有专属的 `INFRARSI_HOME`、`work_dir`、`run_dir` 与 SSH Host 别名（`h100-node-1` / `h100-node-2` / `h100-node-3`），并显式传入 `--experience off`，确保：
  - Gate 3 历史绝不泄漏至正式 `bcomp` 实验；
  - `bcomp-s42` 的经验绝不泄漏至 `bcomp-s43` 与 `bcomp-s44`；
  - 所有失败、OOM、NaN 与异常退出记录全部保留在 `results/` 与 `screen_history.csv` 中，不事后删减或挑选种子。

---

## 5. 与原论文实验协议的主要差异

1. **LLM 后端替换**：使用OpenAI 兼容推理 LLM 后端（非 Claude Opus）（`reasoning_effort=low`，`max_tokens=32768`，`--capability 0.9`）替代原论文的 Claude Opus。
2. **单任务复现**：仅复现 Qwen3.5-9B（Q9）单机 8×H100 任务，未覆盖论文其余 3 个任务。
3. **训练脚本与数据集还原**：`job/train_hf.py` 按上游夹具命令与旋钮还原，数据集使用公开 UltraChat 替代原论文内部数据集。
4. **执行架构拆分**：由于 远端 GPU 节点无法直接访问本地 LLM API 网关，`bcomp` 采用“本地 Driver（LLM + 搜索状态）+ SSHExecutor → 远端 8×H100”架构；已通过 Gate 2 测量一致性门槛验证（SSH 路径 3 次 `orig` 均值 `1.6245 s`，相对 `1.6337 s` 偏差 `-0.56%`，3 次波动 `0.075%`，均满足 ±1% 门槛）。
