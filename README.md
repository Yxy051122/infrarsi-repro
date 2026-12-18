# InfraRSI Reproduction & Empirical Study (Qwen3.5-9B on 8×H100)

An independent, protocol-locked reproduction and systems analysis of **InfraRSI** (*arXiv:2611.11558*, upstream pinned at `512f8ea`) on **Qwen3.5-9B SFT (FSDP2, 8× NVIDIA H100 80GB HBM3)** across **11 full 16-screen runs** (`random` × 5, `tpe` × 3, `bcomp` × 3) with strict zero-fallback LLM auditing.

> **Scope & Disclaimer**: Because the original paper did not release training scripts, datasets, or final B-Comp logs, `job/` reconstructs the workload from upstream fixtures using the public UltraChat dataset. In our `bcomp` runs (`--capability 0.9`, `reasoning_effort=low`, `--experience off`), we used an OpenAI-compatible reasoning LLM endpoint rather than the paper's Claude Opus. Therefore, our `bcomp` numbers should be read as an empirical evaluation of InfraRSI under an alternative LLM backend—not a direct falsification of Table 4 with Opus.

---

## Key Results (Qwen3.5-9B, 8×H100, 16 Full Screens)

All speedups are reported against both the verified 3-repeat `orig` baseline (`1.6337 s/step`, spread `0.29%`; paper reports `1.62 s/step`) and the `convfix` baseline (`1.4976 s/step`, `1.0909×`, only adding `causal_conv1d`), alongside InfraRSI's internal paired rescore (`paired`).

| Method / Baseline | Runs | Verified Step Time (s) | Speedup vs. `orig` (`mean [min, max]`) | Speedup vs. `convfix` | Paired Speedup | Valid Screen Rate | Total GPU-h | LLM Audit |
|---|---:|---|---|---|---|---:|---:|---|
| `orig` baseline | 3 repeats | `1.6337` (paper `1.62`) | `1.0000×` (range `0.29%`) | `0.9167×` | — | — | — | N/A |
| `convfix` (`causal_conv1d` only) | 3 repeats | `1.4976` | `1.0909×` (range `1.00%`) | `1.0000×` | — | — | — | N/A |
| **`random`** (s42–s46) | 5 | `1.1035 – 1.2919` | **`1.3159×`** `[1.2646, 1.4805]` | `1.2062×` | `1.3191×` | `46.3%` (37/80) | `17.17` | N/A |
| **`tpe`** (s42–s44) | 3 | `1.1030 – 1.2913` | **`1.3421×`** `[1.2652, 1.4812]` | `1.2303×` | `1.3423×` | `58.3%` (28/48) | `10.79` | N/A |
| **`bcomp`** (cold-start, s42–s44) | 3 | `1.2371 – 1.3434` | **`1.2834×`** `[1.2161, 1.3205]` | `1.1765×` | `1.2938×` | **`79.2%`** (38/48) | `27.31` | **`39/39 PASS, 0 fallback`** (`529,504` tokens) |

### Pre-Locked Verdict on Claims C1–C4

| Claim | Verdict | Evidence |
|---|---|---|
| **C1**: Baseline ≈ `1.62 s/step` on 8×H100 | **Reproduced** | `orig = 1.6337 s/step` (`+0.85%` vs. paper, `0.29%` spread); adding `causal_conv1d` alone gives only `1.0909×`. |
| **C2**: Cold-start `bcomp` ≥ `1.50×` vs. `orig` | **Partially Reproduced** | All 3 seeds beat both `orig` and `convfix` with valid code patches (`1.2161×`, `1.3136×`, `1.3205×`), but none reached `1.50×`. |
| **C3**: End-to-end speedup comes from LLM reasoning | **Not Reproduced (End-to-End)** / **Positive in Code Subspace** | End-to-end `bcomp` trails `random`/`tpe` because `bcomp-s43/s44` bundled `bs=2, ga=1` with `torch_compile=True` on `c2`, crashed on Dynamo/FSDP2, and never revisited uncompiled `bs=2, ga=1` (`1.103 s`, `1.48×`). **Code-patch subspace**: among all `bs=1, ga=2` runs, `bcomp-s43/s44` (`1.237–1.244 s`) outperform all 6 non-LLM `bs=1, ga=2` runs (`1.272–1.292 s`) by **`+2.3%–4.5%`** via real code patches, with much higher screen validity (`79.2%` vs. `46.3% / 58.3%`). |
| **C4**: Cross-GPU transfer (`bcomp-xfer`) | **Not Tested** | All `bcomp` runs were strictly cold-start (`--experience off`). |

---

## Visual Summary

![Baseline Comparison](results/figures/baseline_comparison.png)

![Search Convergence](results/figures/convergence.png)

<details>
<summary>More Figures (Speedup Distribution, Search Efficiency, Cost vs. Speedup)</summary>

![Speedup Distribution](results/figures/speedup_distribution.png)
![Search Efficiency](results/figures/search_efficiency.png)
![Cost vs. Speedup](results/figures/cost_vs_speedup.png)

</details>

---

## Core Engineering & Research Findings

1. **Premature Abandonment via Coupled Probing (`c2` Crash)**:
   `random-s43` (`1.1035 s`) and `tpe-s43` (`1.1030 s`) discovered that `per_device_train_batch_size=2, gradient_accumulation_steps=1` without `torch.compile` unlocks a `1.48×` sweet spot. In contrast, `bcomp-s43` and `bcomp-s44` proposed `bs=2, ga=1` simultaneously with `torch_compile=True` on candidate `c2`, hit an FSDP2/Dynamo failure, and never retried `bs=2, ga=1` uncompiled—suggesting that decoupling L0 hyperparameter search from L1+ code patching could unlock significantly higher speedups.
2. **Real Code-Patch Gains in the `bs=1, ga=2` Subspace**:
   All 3 `bcomp` seeds synthesized working `train_patches.py` optimizations (see [`results/patches/`](./results/patches/)):
   - `bcomp-s42` (`1.3434 s`): selective 40% activation checkpointing + RMSNorm `torch.compile`.
   - `bcomp-s43` (`1.2437 s`): targeted `torch.compile(GatedDeltaNet.forward, dynamic=False)` + Inductor fusion flags.
   - `bcomp-s44` (`1.2371 s`): `torch.compile(dynamic=False, mode="max-autotune-no-cudagraphs")` on `GatedDeltaNet` / `RMSNormGated` / `Attention` / non-Liger `MLP` + monkey-patched `AdamW(fused=True)`.
3. **Upstream Long-Run Hang Root Cause (`F6`)**:
   Documented in [`docs/FAILURE_ANALYSIS.md`](./docs/FAILURE_ANALYSIS.md): when a candidate emits thousands of `torch.compile` autotune stdout lines, upstream `runner.py` overrides per-launch `timeout_s` with the 6-hour `wall_cap`, while `executor.py`'s `stream()` runs an $O(N^2)$ stop check on every stdout line—driving local CPU to 100%, backpressuring the SSH pipe to ~16 lines/s, and causing `Broken pipe` retries.

---

## Repository Structure

```text
.
├── README.md
├── setup_env.sh                    # Install pinned PyTorch / transformers / fla / InfraRSI (512f8ea)
├── run_repro.sh                    # Standard 8×GPU runner (data / baseline / random / bcomp / bcomp-xfer)
├── job/                            # Reconstructed Qwen3.5-9B FSDP2 training workload & configs
├── analysis/                       # Baseline summarizer & upstream trace utilities
├── scripts/
│   ├── generate_figures.py         # Regenerates all 5 figures from results/*.csv
│   └── validate_llm.py             # Strict zero-fallback LLM call auditor
├── docs/
│   ├── EXPERIMENT_PROTOCOL.md      # Pre-locked C1–C4 evaluation protocol
│   ├── REPRODUCTION_REPORT.md      # Full quantitative report & per-seed breakdown
│   └── FAILURE_ANALYSIS.md         # Root-cause analysis of F1–F6 (incl. upstream executor.py bug)
└── results/
    ├── summary.csv                 # Strategy-level aggregated statistics
    ├── experiments.csv             # Per-run metrics (11 main + 3 gate runs)
    ├── screen_history.csv          # Full 16-screen convergence trajectories
    ├── llm_usage.csv               # Token & latency audit per LLM call
    ├── gpu_usage.csv               # GPU-hour breakdown (ref / search / promotion)
    ├── best_configs/               # Best knob configuration per seed
    ├── patches/                    # Verified LLM-generated train_patches.py (s42–s44)
    └── figures/                    # 5 publication-quality PNG figures
```

---

## Quickstart

### 1. Regenerate All Figures Locally (No GPU Needed)

```bash
pip install matplotlib numpy
python3 scripts/generate_figures.py
```

### 2. Run on Any 8×H100 / 8×A100 Node

```bash
./setup_env.sh
export MODEL_PATH=/path/to/Qwen3.5-9B
export PACKED=/path/to/sft-8k-s4096

./run_repro.sh data
./run_repro.sh baseline                                    # 3× orig + 3× convfix
./run_repro.sh random                                      # 16-screen random search
LLM_ARGS="--llm claude-cli:opus" ./run_repro.sh bcomp      # 16-screen cold-start bcomp
```

Each arm runs with an isolated `INFRARSI_HOME` so prior runs never leak experience across arms.

---

## Documentation Index

- **Full Reproduction Report**: [`docs/REPRODUCTION_REPORT.md`](./docs/REPRODUCTION_REPORT.md)
- **Pre-Locked Experiment Protocol**: [`docs/EXPERIMENT_PROTOCOL.md`](./docs/EXPERIMENT_PROTOCOL.md)
- **Failure & Root-Cause Analysis (F1–F6)**: [`docs/FAILURE_ANALYSIS.md`](./docs/FAILURE_ANALYSIS.md)
