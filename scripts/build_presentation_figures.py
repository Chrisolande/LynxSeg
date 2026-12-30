#!/usr/bin/env python3
"""Generate presentation-ready PNG figures from the official 109-scan LynxSeg evaluation JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "tasks.yaml"
OUTPUTS_DIR = REPO_ROOT / "outputs"
ASSETS_DIR = REPO_ROOT / "assets"

BG_DARK = "#0f172a"
PANEL_BG = "#1e293b"
GRID_COLOR = "#334155"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
COLOR_LYNX = "#38bdf8"
COLOR_LYNX_ALT = "#22c55e"
COLOR_PAPER = "#64748b"
COLOR_RAW = "#f97316"
COLOR_GATE = "#22c55e"

TRAIN_HOURS_LYNX = {
    "abdomen14": 9.5,
    "thorax7": 3.5,
    "spine26": 6.0,
}

TRAIN_HOURS_PAPER = {
    "abdomen14": 36.8,
    "thorax7": 19.5,
    "spine26": 15.3,
}


def load_eval_json(task_name: str) -> dict[str, Any]:
    path = OUTPUTS_DIR / f"lynxseg_{task_name}_test_eval_109.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_benchmarks() -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    tasks = data.get("tasks", {})
    return {name: dict(spec.get("benchmarks", {})) for name, spec in tasks.items()}


def style_axis(ax: plt.Axes, title: str, ylabel: str | None = None) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=12.5, fontweight="bold", pad=12, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=10)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID_COLOR)


def extract_absent_fp(payload: dict[str, Any]) -> tuple[int, int]:
    raw_fp = payload.get("absent_fp_raw", payload.get("raw_absent_fp_cases", 0))
    gate_fp = payload.get("absent_fp_gate", payload.get("gate_absent_fp_cases", 0))
    return int(raw_fp), int(gate_fp)


def build_scoreboard_figure(evals: dict[str, dict[str, Any]], benchmarks: dict[str, dict[str, Any]]) -> Path:
    tasks = ["abdomen14", "thorax7", "spine26"]
    labels = ["abdomen14\n(14 org)", "thorax7\n(7 org)", "spine26\n(25 eval)", "3-Task\nMacro Avg"]
    x = np.arange(len(labels))
    width = 0.36

    lynx_dice = [float(evals[t]["gate"]["overall"]["dice"]) for t in tasks]
    paper_dice = [float(benchmarks[t]["dice"]) for t in tasks]
    lynx_dice.append(float(np.mean(lynx_dice)))
    paper_dice.append(float(np.mean(paper_dice)))

    lynx_nsd2 = [float(evals[t]["gate"]["overall"]["nsd_2mm"]) for t in tasks]
    paper_nsd2 = [float(benchmarks[t]["nsd_2mm"]) for t in tasks]
    lynx_nsd2.append(float(np.mean(lynx_nsd2)))
    paper_nsd2.append(float(np.mean(paper_nsd2)))

    lynx_hrs = [TRAIN_HOURS_LYNX[t] for t in tasks]
    paper_hrs = [TRAIN_HOURS_PAPER[t] for t in tasks]
    lynx_hrs.append(sum(lynx_hrs))
    paper_hrs.append(sum(paper_hrs))

    raw_fps = [extract_absent_fp(evals[t])[0] for t in tasks]
    gate_fps = [extract_absent_fp(evals[t])[1] for t in tasks]
    raw_fps.append(sum(raw_fps))
    gate_fps.append(sum(gate_fps))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), facecolor=BG_DARK)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.84, bottom=0.09, wspace=0.22, hspace=0.34)

    fig.text(
        0.07,
        0.935,
        "LynxSeg3D (12.03M) vs. Published Paper Baseline — TotalSegmentator v3.0.0",
        color=TEXT_PRIMARY,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.895,
        "109 held-out test scans per task  •  3.77× less training time (19.0h free Kaggle 2×T4 vs. 71.6h RTX 4070)  •  -72% absent-organ FPs",
        color=TEXT_MUTED,
        fontsize=11,
    )

    # Panel A: Dice
    ax = axes[0, 0]
    style_axis(ax, "A. Test Dice Score (higher is better)", "Dice")
    b1 = ax.bar(x - width / 2, lynx_dice, width, color=COLOR_LYNX, label="LynxSeg (gated 0.5)")
    b2 = ax.bar(x + width / 2, paper_dice, width, color=COLOR_PAPER, label="Paper baseline")
    ax.set_ylim(0.82, 0.965)
    ax.set_xticks(x, labels)
    for rect, lv, pv in zip(b1, lynx_dice, paper_dice):
        delta = lv - pv
        col = COLOR_LYNX_ALT if delta >= 0 else "#f8fafc"
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            lv + 0.003,
            f"{lv:.3f}\n({delta:+.3f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )
    for rect, pv in zip(b2, paper_dice):
        ax.text(rect.get_x() + rect.get_width() / 2, pv + 0.003, f"{pv:.3f}", ha="center", va="bottom", fontsize=8.0, color=TEXT_MUTED)
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_PRIMARY, fontsize=8.8, loc="upper right")

    # Panel B: NSD 2mm
    ax = axes[0, 1]
    style_axis(ax, "B. Boundary Accuracy — NSD @ 2mm (higher is better)", "NSD 2mm")
    b1 = ax.bar(x - width / 2, lynx_nsd2, width, color=COLOR_LYNX, label="LynxSeg (gated 0.5)")
    b2 = ax.bar(x + width / 2, paper_nsd2, width, color=COLOR_PAPER, label="Paper baseline")
    ax.set_ylim(0.84, 0.965)
    ax.set_xticks(x, labels)
    for rect, lv, pv in zip(b1, lynx_nsd2, paper_nsd2):
        delta = lv - pv
        col = COLOR_LYNX_ALT if delta >= 0 else "#f8fafc"
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            lv + 0.0025,
            f"{lv:.3f}\n({delta:+.3f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )
    for rect, pv in zip(b2, paper_nsd2):
        ax.text(rect.get_x() + rect.get_width() / 2, pv + 0.0025, f"{pv:.3f}", ha="center", va="bottom", fontsize=8.0, color=TEXT_MUTED)
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_PRIMARY, fontsize=8.8, loc="upper left")

    # Panel C: Training time
    ax = axes[1, 0]
    hr_labels = ["abdomen14", "thorax7", "spine26", "Total"]
    style_axis(ax, "C. Training Wall-Clock Time (lower is better)", "Hours")
    b1 = ax.bar(x - width / 2, lynx_hrs, width, color=COLOR_LYNX_ALT, label="LynxSeg (Kaggle 2×T4)")
    b2 = ax.bar(x + width / 2, paper_hrs, width, color=COLOR_PAPER, label="Paper (RTX 4070)")
    ax.set_ylim(0, 86)
    ax.set_xticks(x, hr_labels)
    for rect, lv, pv in zip(b1, lynx_hrs, paper_hrs):
        speedup = pv / max(lv, 1e-6)
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            lv + 1.5,
            f"{lv:.1f}h\n({speedup:.1f}×)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=COLOR_LYNX_ALT,
        )
    for rect, pv in zip(b2, paper_hrs):
        ax.text(rect.get_x() + rect.get_width() / 2, pv + 1.5, f"{pv:.1f}h", ha="center", va="bottom", fontsize=8.2, color=TEXT_MUTED)
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_PRIMARY, fontsize=8.8, loc="upper left")

    # Panel D: Absent-organ FPs
    ax = axes[1, 1]
    style_axis(ax, "D. Absent-Organ False Positives (lower is better)", "FP Count")
    b1 = ax.bar(x - width / 2, raw_fps, width, color=COLOR_RAW, label="Raw (no gate)")
    b2 = ax.bar(x + width / 2, gate_fps, width, color=COLOR_GATE, label="Presence Gate (0.5)")
    ax.set_ylim(0, 85)
    ax.set_xticks(x, hr_labels)
    for rect, rv in zip(b1, raw_fps):
        ax.text(rect.get_x() + rect.get_width() / 2, rv + 1.4, f"{rv}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COLOR_RAW)
    for rect, rv, gv in zip(b2, raw_fps, gate_fps):
        pct = 100.0 * (rv - gv) / max(rv, 1)
        ax.text(rect.get_x() + rect.get_width() / 2, gv + 1.4, f"{gv}\n(-{pct:.0f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=COLOR_GATE)
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_PRIMARY, fontsize=8.8, loc="upper left")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / "lynxseg_scoreboard.png"
    fig.savefig(out_path, dpi=220, facecolor=BG_DARK)
    plt.close(fig)
    return out_path


def build_per_structure_figure(evals: dict[str, dict[str, Any]], benchmarks: dict[str, dict[str, Any]]) -> Path:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.5, 9.2),
        facecolor=BG_DARK,
        gridspec_kw={"width_ratios": [1.0, 0.85, 1.2]},
    )
    fig.subplots_adjust(left=0.11, right=0.97, top=0.84, bottom=0.07, wspace=0.58)

    fig.text(
        0.04,
        0.94,
        "LynxSeg3D — Per-Structure Test Dice Across All 46 Evaluated Structures",
        color=TEXT_PRIMARY,
        fontsize=16.5,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.90,
        "Gated (presence_threshold = 0.5) on 109 held-out TotalSegmentator v3.0.0 test scans  •  White diamonds mark published paper per-structure Dice",
        color=TEXT_MUTED,
        fontsize=10.5,
    )

    specs = [
        ("abdomen14", "abdomen14 (14 structures)"),
        ("thorax7", "thorax7 (7 structures)"),
        ("spine26", "spine26 (25 evaluated; L6 excluded)"),
    ]

    for ax, (task_name, title) in zip(axes, specs):
        ax.set_facecolor(PANEL_BG)
        per_s = evals[task_name]["gate"]["per_structure"]
        bench_s = benchmarks[task_name].get("per_structure_dice", {}) or {}

        rows = [
            (name, float(info["dice"]), bench_s.get(name))
            for name, info in per_s.items()
            if info.get("included_in_mean", True) and info.get("dice") is not None
        ]
        rows.sort(key=lambda r: r[1])

        names = [r[0].replace("vertebrae_", "").replace("_", " ") for r in rows]
        vals = [r[1] for r in rows]
        refs = [r[2] for r in rows]
        y = np.arange(len(rows))

        bar_colors = [
            COLOR_LYNX_ALT if (ref is not None and val >= ref) else COLOR_LYNX
            for val, ref in zip(vals, refs)
        ]
        ax.barh(y, vals, height=0.68, color=bar_colors, alpha=0.92)
        for yi, val, ref in zip(y, vals, refs):
            label_x = max(val, float(ref)) + 0.016 if ref is not None else val + 0.008
            ax.text(label_x, yi, f"{val:.3f}", va="center", ha="left", fontsize=7.8, color=TEXT_PRIMARY)
            if ref is not None:
                ax.scatter([float(ref)], [yi], marker="D", s=26, color="#f8fafc", edgecolor=BG_DARK, linewidth=0.5, zorder=4)

        overall_mean = float(evals[task_name]["gate"]["overall"]["dice"])
        ax.axvline(overall_mean, color="#fbbf24", linestyle="--", linewidth=1.1, alpha=0.9, label=f"Mean: {overall_mean:.3f}")
        ax.set_xlim(0.55, 1.07)
        ax.set_yticks(y, names, fontsize=8.3, color=TEXT_PRIMARY)
        ax.set_xlabel("Dice", color=TEXT_MUTED, fontsize=9.5)
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", pad=10, loc="left")
        ax.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8.5)
        ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(GRID_COLOR)
        ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_PRIMARY, fontsize=8.2, loc="lower right")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / "lynxseg_per_structure.png"
    fig.savefig(out_path, dpi=220, facecolor=BG_DARK)
    plt.close(fig)
    return out_path


def main() -> None:
    evals = {t: load_eval_json(t) for t in ("abdomen14", "thorax7", "spine26")}
    benchmarks = load_benchmarks()
    p1 = build_scoreboard_figure(evals, benchmarks)
    p2 = build_per_structure_figure(evals, benchmarks)
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")


if __name__ == "__main__":
    main()
