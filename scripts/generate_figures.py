#!/usr/bin/env python3
"""Generate the 5 publication-quality figures for the InfraRSI Qwen3.5-9B reproduction report.

Reads `results/experiments.csv`, `results/summary.csv`, `results/screen_history.csv`, and
`results/llm_usage.csv`, and writes:
  1. results/figures/convergence.png
  2. results/figures/speedup_distribution.png
  3. results/figures/baseline_comparison.png
  4. results/figures/search_efficiency.png
  5. results/figures/cost_vs_speedup.png

Palette validated via dataviz skill (`--mode light --pairs all`):
  - bcomp  : #257de0 (blue)
  - tpe    : #f47230 (orange)
  - random : #00b894 (aqua)
"""
from __future__ import annotations

import csv
import math
import statistics as st
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / 'results'
FIG_DIR = RESULTS_DIR / 'figures'

ORIG_S = 1.6337
CONVFIX_S = 1.4976
CONVFIX_SPEEDUP = ORIG_S / CONVFIX_S  # 1.0909x
PAPER_COLD_SPEEDUP = 1.70
SUCCESS_THRESHOLD = 1.50

# Validated categorical colors (blue, orange, aqua) + neutral text/grid inks
COLORS = {
    'bcomp': '#257de0',
    'tpe': '#f47230',
    'random': '#00b894',
    'bcomp-xfer': '#6a4ce2',
}
MARKERS = {
    'bcomp': 'o',
    'tpe': 's',
    'random': '^',
    'bcomp-xfer': 'D',
}
LABELS = {
    'bcomp': 'bcomp (OpenAI-compat LLM)',
    'tpe': 'TPE (no LLM)',
    'random': 'Random (no LLM)',
    'bcomp-xfer': 'bcomp-xfer (OpenAI-compat LLM)',
}
TEXT_PRIMARY = '#191919'
TEXT_SECONDARY = '#595959'
GRID_COLOR = '#e5e5e5'
SPINE_COLOR = '#cccccc'


def _configure_style() -> None:
    plt.rcParams.update({
        'figure.facecolor': '#ffffff',
        'axes.facecolor': '#ffffff',
        'axes.edgecolor': SPINE_COLOR,
        'axes.linewidth': 0.8,
        'axes.labelcolor': TEXT_PRIMARY,
        'axes.titlecolor': TEXT_PRIMARY,
        'xtick.color': TEXT_SECONDARY,
        'ytick.color': TEXT_SECONDARY,
        'text.color': TEXT_PRIMARY,
        'font.size': 10,
        'axes.titlesize': 12.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10.5,
        'legend.frameon': True,
        'legend.facecolor': '#ffffff',
        'legend.edgecolor': '#e0e0e0',
        'legend.fontsize': 9.2,
        'savefig.dpi': 220,
        'savefig.bbox': 'tight',
    })


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', color=GRID_COLOR, linewidth=0.7, linestyle='-')
    ax.set_axisbelow(True)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _valid_main_runs(exps: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for r in exps:
        if r.get('is_gate', '').lower() == 'true':
            continue
        if r.get('outcome') not in ('improved', 'no_improvement', 'completed'):
            continue
        out.append(r)
    return out


def plot_convergence(exps: list[dict[str, str]], screens: list[dict[str, str]]) -> None:
    """Figure 1: Best-so-far speedup vs full screen (1..16) across all strategies."""
    valid_ids = {r['experiment_id'] for r in _valid_main_runs(exps)}
    by_exp: dict[str, list[dict[str, str]]] = {}
    for row in screens:
        eid = row['experiment_id']
        if eid in valid_ids:
            by_exp.setdefault(eid, []).append(row)

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    _clean_axes(ax)

    # Reference horizontal lines
    ax.axhline(1.0, color='#8c8c8c', linestyle=':', linewidth=1.1, zorder=1)
    ax.text(16.15, 1.0, 'orig (1.00×)', color=TEXT_SECONDARY, fontsize=8.5, va='center')

    ax.axhline(CONVFIX_SPEEDUP, color='#8c8c8c', linestyle='--', linewidth=1.1, zorder=1)
    ax.text(16.15, CONVFIX_SPEEDUP, f'convfix ({CONVFIX_SPEEDUP:.2f}×)', color=TEXT_SECONDARY, fontsize=8.5, va='center')

    ax.axhline(SUCCESS_THRESHOLD, color='#b03a2e', linestyle='-.', linewidth=1.0, alpha=0.7, zorder=1)
    ax.text(16.15, SUCCESS_THRESHOLD, 'C2 target (1.50×)', color='#b03a2e', fontsize=8.5, va='center')

    by_strat: dict[str, list[list[float]]] = {}
    for eid, rows in sorted(by_exp.items()):
        rows.sort(key=lambda r: int(r['screen']))
        strat = rows[0]['strategy']
        xs = [int(r['screen']) for r in rows if int(r['screen']) <= 16]
        ys = [float(r['best_so_far_speedup_orig']) for r in rows if int(r['screen']) <= 16]
        if not xs:
            continue
        # Individual seed trajectory (faint thin line)
        ax.plot(xs, ys, color=COLORS.get(strat, '#666666'), linewidth=1.1, alpha=0.35, zorder=2)
        if len(ys) == 16:
            by_strat.setdefault(strat, []).append(ys)

    # Strategy mean curves (bold 2.2pt line with markers)
    xs_full = list(range(1, 17))
    for strat in ('bcomp', 'tpe', 'random', 'bcomp-xfer'):
        curves = by_strat.get(strat, [])
        if not curves:
            continue
        arr = np.array(curves, dtype=float)
        mean_y = arr.mean(axis=0)
        color = COLORS[strat]
        ax.plot(
            xs_full, mean_y,
            color=color, linewidth=2.3, marker=MARKERS[strat], markersize=5.2,
            markeredgecolor='#ffffff', markeredgewidth=0.9,
            label=f"{LABELS[strat]} (n={len(curves)}, final {mean_y[-1]:.2f}×)",
            zorder=4,
        )
        if len(curves) > 1:
            ax.fill_between(xs_full, arr.min(axis=0), arr.max(axis=0), color=color, alpha=0.10, zorder=1.5)

    all_ys = [y for curves in by_strat.values() for c in curves for y in c]
    ymax = max(1.62, (max(all_ys) + 0.08) if all_ys else 1.62)
    ax.set_xlim(0.8, 18.8)
    ax.set_xticks(range(1, 17))
    ax.set_ylim(0.95, ymax)
    ax.set_xlabel('Full Screen Index (30-step training runs; 16-screen budget)')
    ax.set_ylabel('Best-so-Far Speedup vs. orig Baseline (1.6337 s/step)')
    ax.set_title('Search Convergence: Best-so-Far Speedup Across 16 Full Screens (8×H100)')
    ax.legend(loc='upper left')

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / 'convergence.png')
    plt.close(fig)


def plot_speedup_distribution(exps: list[dict[str, str]]) -> None:
    """Figure 2: Individual seed speedup scatter + mean/min-max bars (no hiding small-n variance)."""
    valid = _valid_main_runs(exps)
    strats = [s for s in ('random', 'tpe', 'bcomp', 'bcomp-xfer') if any(r['strategy'] == s for r in valid)]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), sharey=False)
    specs = [
        ('best_speedup_orig', 'Verified Speedup vs. orig (1.6337 s/step)', 1.0, CONVFIX_SPEEDUP, 'convfix (1.09×)'),
        ('best_speedup_convfix', 'Verified Speedup vs. convfix (1.4976 s/step)', 1.0, None, None),
    ]

    for ax, (col, ylabel, base_y, extra_y, extra_lbl) in zip(axes, specs):
        _clean_axes(ax)
        ax.axhline(base_y, color='#8c8c8c', linestyle=':', linewidth=1.0, zorder=1)
        if extra_y is not None:
            ax.axhline(extra_y, color='#8c8c8c', linestyle='--', linewidth=1.0, zorder=1)
            ax.text(len(strats) - 0.52, extra_y + 0.012, extra_lbl, color=TEXT_SECONDARY, fontsize=8.5, ha='right')
        if col == 'best_speedup_orig':
            ax.axhline(SUCCESS_THRESHOLD, color='#b03a2e', linestyle='-.', linewidth=1.0, alpha=0.75, zorder=1)
            ax.text(len(strats) - 0.52, SUCCESS_THRESHOLD + 0.012, 'C2 target (1.50×)', color='#b03a2e', fontsize=8.5, ha='right')

        rng = np.random.default_rng(7)
        for xi, strat in enumerate(strats):
            rows = sorted([r for r in valid if r['strategy'] == strat and r.get(col)], key=lambda r: int(r['seed']))
            vals = [float(r[col]) for r in rows]
            if not vals:
                continue
            color = COLORS[strat]
            mean_v = st.mean(vals)
            # Range whisker (min to max) + mean tick
            ax.vlines(xi, min(vals), max(vals), color=color, linewidth=2.0, alpha=0.55, zorder=2)
            ax.hlines(mean_v, xi - 0.18, xi + 0.18, color=TEXT_PRIMARY, linewidth=2.2, zorder=4)

            # Every single seed plotted explicitly (sorted by value for staggered labels)
            paired = sorted(zip(rows, vals), key=lambda rv: rv[1])
            offsets = np.linspace(-0.18, 0.18, len(paired)) if len(paired) > 1 else [0.0]
            for idx_pt, (dx, (r, v)) in enumerate(zip(offsets, paired)):
                ax.scatter(
                    xi + dx, v,
                    s=68, color=color, marker=MARKERS[strat],
                    edgecolors='#ffffff', linewidths=1.3, zorder=5,
                )
                # Alternate vertical nudge when adjacent points are close
                dy = 0.016 if (idx_pt % 2 == 0) else 0.046
                if idx_pt > 0 and abs(v - paired[idx_pt - 1][1]) > 0.06:
                    dy = 0.016
                ax.text(
                    xi + dx, v + dy, f"s{r['seed']}\n{v:.2f}×",
                    fontsize=7.4, color=TEXT_SECONDARY, ha='center', va='bottom',
                )
            ax.text(
                xi, min(vals) - 0.036, f"mean {mean_v:.3f}×",
                fontsize=8.6, fontweight='bold', color=TEXT_PRIMARY, ha='center', va='top',
            )

        col_vals = [float(r[col]) for r in valid if r.get(col)]
        base_top = 1.62 if col == 'best_speedup_orig' else 1.48
        ymax_d = max(base_top, (max(col_vals) + 0.12) if col_vals else base_top)
        ax.set_xticks(range(len(strats)))
        ax.set_xticklabels([LABELS[s] for s in strats], fontsize=9.2)
        ax.set_xlim(-0.55, len(strats) - 0.45)
        ax.set_ylim(0.92, ymax_d)
        ax.set_ylabel(ylabel)
        ax.set_title('Speedup vs. orig Baseline' if col == 'best_speedup_orig' else 'Net Speedup Beyond convfix')

    fig.suptitle('Final Verified Speedup Distribution by Search Strategy (All Seeds Shown)', fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'speedup_distribution.png')
    plt.close(fig)


def plot_baseline_comparison(exps: list[dict[str, str]]) -> None:
    """Figure 3: Step time (s/update) comparison across baselines and best/mean per strategy."""
    valid = _valid_main_runs(exps)

    bars: list[tuple[str, float, str, str]] = [
        ('Paper Q9 orig\n(Table 4 ref)', 1.6200, '#9e9e9e', '1.620 s'),
        ('Repro orig\n(8×H100, n=3)', ORIG_S, '#7a7a7a', f'{ORIG_S:.4f} s\n(1.00×)'),
        ('Repro convfix\n(causal_conv1d)', CONVFIX_S, '#595959', f'{CONVFIX_S:.4f} s\n({CONVFIX_SPEEDUP:.2f}×)'),
    ]
    for strat in ('random', 'tpe', 'bcomp', 'bcomp-xfer'):
        rows = [r for r in valid if r['strategy'] == strat and r.get('best_step_time')]
        if not rows:
            continue
        mean_t = st.mean(float(r['best_step_time']) for r in rows)
        best_t = min(float(r['best_step_time']) for r in rows)
        bars.append((f"{LABELS[strat]}\nmean (n={len(rows)})", mean_t, COLORS[strat], f'{mean_t:.3f} s\n({ORIG_S/mean_t:.2f}×)'))
        if len(rows) > 1:
            bars.append((f"{LABELS[strat]}\nbest seed", best_t, COLORS[strat], f'{best_t:.3f} s\n({ORIG_S/best_t:.2f}×)'))

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    _clean_axes(ax)
    xs = np.arange(len(bars))
    heights = [b[1] for b in bars]
    colors = [b[2] for b in bars]
    alphas = [0.75 if 'best seed' in b[0] else 0.95 for b in bars]

    for x, h, c, a, b in zip(xs, heights, colors, alphas, bars):
        hatch = '//' if 'best seed' in b[0] else None
        ax.bar(x, h, width=0.58, color=c, alpha=a, edgecolor='#ffffff', linewidth=1.2, hatch=hatch, zorder=3)
        ax.text(x, h + 0.03, b[3], ha='center', va='bottom', fontsize=8.3, color=TEXT_PRIMARY)

    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.4)
    ax.set_ylim(0, 1.92)
    ax.set_ylabel('Verified Step Time (s / optimizer update, lower is faster)')
    ax.set_title('Baseline Reproduction & End-to-End Step Time Comparison (Qwen3.5-9B, 8×H100)')

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'baseline_comparison.png')
    plt.close(fig)


def plot_search_efficiency(exps: list[dict[str, str]]) -> None:
    """Figure 4: Valid screen rate & screen index of best discovery across strategies."""
    valid = _valid_main_runs(exps)
    strats = [s for s in ('random', 'tpe', 'bcomp', 'bcomp-xfer') if any(r['strategy'] == s for r in valid)]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))

    # Left: Valid vs failed full screens per run (grouped bars)
    ax = axes[0]
    _clean_axes(ax)
    run_rows = sorted(valid, key=lambda r: (strats.index(r['strategy']), int(r['seed'])))
    xs = np.arange(len(run_rows))
    succ = [int(r['successful_screens']) for r in run_rows]
    fail = [int(r['failed_screens']) for r in run_rows]
    bar_colors = [COLORS[r['strategy']] for r in run_rows]

    ax.bar(xs, succ, width=0.62, color=bar_colors, edgecolor='#ffffff', linewidth=1.2, label='Valid screens', zorder=3)
    ax.bar(xs, fail, bottom=succ, width=0.62, color='#d9d9d9', edgecolor='#ffffff', linewidth=1.2, label='Failed / OOM / aborted', zorder=3)
    for x, s_cnt, tot in zip(xs, succ, [a + b for a, b in zip(succ, fail)]):
        pct = 100.0 * s_cnt / max(tot, 1)
        ax.text(x, s_cnt / 2, f'{s_cnt}', ha='center', va='center', fontsize=8.3, color='#ffffff', fontweight='bold')
        ax.text(x, tot + 0.35, f'{pct:.0f}%', ha='center', va='bottom', fontsize=8.0, color=TEXT_SECONDARY)

    ax.set_xticks(xs)
    short = {'random': 'rand', 'tpe': 'tpe', 'bcomp': 'bcomp', 'bcomp-xfer': 'xfer'}
    ax.set_xticklabels([f"{short.get(r['strategy'], r['strategy'])}\ns{r['seed']}" for r in run_rows], fontsize=8.0)
    ax.set_ylim(0, 18.8)
    ax.set_ylabel('Full Screens (Budget = 16)')
    ax.set_title('Candidate Validity Rate per Run')
    ax.legend(loc='upper right')

    # Right: Screen index where best candidate was discovered vs final speedup
    ax2 = axes[1]
    _clean_axes(ax2)
    for strat in strats:
        rows = [r for r in valid if r['strategy'] == strat and r.get('best_screen') and r.get('best_speedup_orig')]
        if not rows:
            continue
        bx = [int(r['best_screen']) for r in rows]
        by = [float(r['best_speedup_orig']) for r in rows]
        ax2.scatter(
            bx, by, s=78, color=COLORS[strat], marker=MARKERS[strat],
            edgecolors='#ffffff', linewidths=1.3, label=LABELS[strat], zorder=4,
        )
        for r, x0, y0 in zip(rows, bx, by):
            ax2.annotate(
                f"s{r['seed']}", (x0, y0), xytext=(5, 4), textcoords='offset points',
                fontsize=8.2, color=TEXT_SECONDARY,
            )

    ax2.set_xlim(0.2, 17.2)
    ax2.set_xticks(range(1, 17, 2))
    eff_ys = [float(r['best_speedup_orig']) for r in valid if r.get('best_speedup_orig')]
    ax2.set_ylim(1.12, max(1.56, (max(eff_ys) + 0.08) if eff_ys else 1.56))
    ax2.set_xlabel('Screen Index of Best Discovery')
    ax2.set_ylabel('Final Verified Speedup vs. orig')
    ax2.set_title('Discovery Timing vs. Final Verified Speedup')
    ax2.legend(loc='lower right')

    fig.suptitle('Search Efficiency: Candidate Validity and Discovery Timing', fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'search_efficiency.png')
    plt.close(fig)


def plot_cost_vs_speedup(exps: list[dict[str, str]]) -> None:
    """Figure 5: GPU-hours cost vs verified speedup (with LLM token annotations for bcomp)."""
    valid = _valid_main_runs(exps)
    strats = [s for s in ('random', 'tpe', 'bcomp', 'bcomp-xfer') if any(r['strategy'] == s for r in valid)]

    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    _clean_axes(ax)
    ax.axhline(CONVFIX_SPEEDUP, color='#8c8c8c', linestyle='--', linewidth=1.0, zorder=1)
    ax.axhline(SUCCESS_THRESHOLD, color='#b03a2e', linestyle='-.', linewidth=1.0, alpha=0.75, zorder=1)

    for strat in strats:
        rows = [r for r in valid if r['strategy'] == strat and r.get('gpu_hours') and r.get('best_speedup_orig')]
        if not rows:
            continue
        gx = [float(r['gpu_hours']) for r in rows]
        gy = [float(r['best_speedup_orig']) for r in rows]
        ax.scatter(
            gx, gy, s=92, color=COLORS[strat], marker=MARKERS[strat],
            edgecolors='#ffffff', linewidths=1.3, label=LABELS[strat], zorder=4,
        )
        for r, x0, y0 in zip(rows, gx, gy):
            tok = int(r.get('prompt_tokens') or 0) + int(r.get('completion_tokens') or 0)
            tag = f"{r['strategy']}-s{r['seed']}" + (f" ({tok/1000:.0f}k tok)" if tok > 0 else "")
            ax.annotate(
                tag, (x0, y0), xytext=(6, 4), textcoords='offset points',
                fontsize=8.2, color=TEXT_SECONDARY,
            )

    cost_xs = [float(r['gpu_hours']) for r in valid if r.get('gpu_hours')]
    cost_ys = [float(r['best_speedup_orig']) for r in valid if r.get('best_speedup_orig')]
    if cost_xs:
        ax.set_xlim(max(0.0, min(cost_xs) - 0.6), max(cost_xs) + 1.8)
    ax.set_xlabel('Total Effective GPU-Hours per Run (ref + search + promotion, 8×H100)')
    ax.set_ylabel('Final Verified Speedup vs. orig Baseline (1.6337 s/step)')
    ax.set_ylim(1.05, max(1.58, (max(cost_ys) + 0.08) if cost_ys else 1.58))
    ax.set_title('Compute Cost vs. Verified Speedup Trade-Off (Qwen3.5-9B, 8×H100)')
    ax.legend(loc='upper right')

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'cost_vs_speedup.png')
    plt.close(fig)


def main() -> int:
    _configure_style()
    exps = _read_csv(RESULTS_DIR / 'experiments.csv')
    screens = _read_csv(RESULTS_DIR / 'screen_history.csv')
    if not exps:
        print('No experiments found in results/experiments.csv', file=sys.stderr)
        return 1
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_convergence(exps, screens)
    plot_speedup_distribution(exps)
    plot_baseline_comparison(exps)
    plot_search_efficiency(exps)
    plot_cost_vs_speedup(exps)
    print(f'Generated 5 figures in {FIG_DIR}')
    return 0


if __name__ == '__main__':
    import sys
    raise SystemExit(main())
