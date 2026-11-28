#!/usr/bin/env python3
"""Create Figure 2 with CLAM, DSMIL and ABMIL.

Uses saved held-out test AUC summaries.
Does not overwrite the original Figure 2.
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "paper_figures" / "exports"

SOURCES = [
    ROOT / "final_results" / "three_way_summary.csv",
    ROOT / "final_results" / "abmil_three_way_summary.csv",
]

ARCHITECTURES = ["CLAM", "DSMIL", "ABMIL"]
METHODS = ["Standalone", "Baseline", "Stability-aware"]

COLORS = {
    "Standalone": "#2B7EA4",
    "Baseline": "#248D85",
    "Stability-aware": "#D17E4D",
}

LABELS = {
    "Standalone": "Standalone",
    "Baseline": "Baseline TIES",
    "Stability-aware": "Stability-aware",
}

# Read verified results
data = {}

for source in SOURCES:
    if not source.is_file():
        raise FileNotFoundError(source)

    with source.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):

            key = (
                row["architecture"].upper(),
                row["method"]
            )

            if key in data:
                raise ValueError(f"Duplicate result: {key}")

            if int(row["n_seeds"]) != 3:
                raise ValueError(f"Wrong seed count: {key}")

            mean = float(row["test_mean"])
            sd = float(row["test_sample_sd"])

            if not (
                np.isfinite(mean)
                and np.isfinite(sd)
                and 0 <= mean <= 1
                and sd >= 0
            ):
                raise ValueError(f"Invalid results: {key}")

            data[key] = (mean, sd)

expected = {
    (arch, method)
    for arch in ARCHITECTURES
    for method in METHODS
}

if set(data) != expected:
    raise ValueError(
        f"Missing or unexpected results: {set(data) ^ expected}"
    )

print("PASS: All nine architecture/method results verified")

# Check output paths before generating files
OUTPUT.mkdir(parents=True, exist_ok=True)

base = "figure_02_heldout_methods_with_abmil"

paths = {
    ext: OUTPUT / f"{base}.{ext}"
    for ext in ("png", "pdf", "svg")
}

for path in paths.values():
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing figure: {path}"
        )

# Figure layout
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

fig = plt.figure(
    figsize=(12.8, 7.2),
    facecolor="white"
)

ax = fig.add_axes([0.105, 0.205, 0.845, 0.59])

x = np.arange(len(ARCHITECTURES), dtype=float)
width = 0.20

for j, method in enumerate(METHODS):

    means = [
        data[(arch, method)][0]
        for arch in ARCHITECTURES
    ]

    sds = [
        data[(arch, method)][1]
        for arch in ARCHITECTURES
    ]

    positions = x + (j - 1) * width * 1.15

    ax.bar(
        positions,
        means,
        width=width,
        color=COLORS[method],
        label=LABELS[method],
        zorder=3
    )

    ax.errorbar(
        positions,
        means,
        yerr=sds,
        fmt="none",
        ecolor="#29404F",
        capsize=5,
        elinewidth=1.5,
        capthick=1.5,
        zorder=4
    )

# Axes
ax.set_ylim(0, 0.92)
ax.set_xlim(-0.52, 2.52)

ax.set_xticks(x)
ax.set_xticklabels(
    ARCHITECTURES,
    fontsize=15,
    fontweight="bold",
    color="#183247"
)

ax.set_yticks(np.arange(0, 1, 0.1))

ax.tick_params(
    axis="x",
    length=0,
    pad=9
)

ax.tick_params(
    axis="y",
    length=0,
    labelsize=11,
    colors="#596673",
    pad=8
)

ax.yaxis.grid(
    True,
    color="#E0E5E8",
    linewidth=0.8
)

ax.set_axisbelow(True)

for side in ("top", "right"):
    ax.spines[side].set_visible(False)

for side in ("bottom", "left"):
    ax.spines[side].set_color("#243B4A")
    ax.spines[side].set_linewidth(1.0)

# Titles and legend
fig.text(
    0.055, 0.926,
    "Figure 2. Held-out model performance",
    fontweight="bold",
    fontsize=21,
    color="#183247"
)

fig.text(
    0.055, 0.883,
    "Mean ROC AUC ± sample SD across 3 seeds; 128 test slides",
    fontsize=11.3,
    color="#5F6D78"
)

fig.legend(
    *ax.get_legend_handles_labels(),
    ncol=3,
    loc="lower center",
    bbox_to_anchor=(0.52, 0.079),
    frameon=False,
    fontsize=11.5,
    columnspacing=4.0,
    handlelength=1.25
)

fig.text(
    0.055, 0.035,
    "Note: ABMIL used a separate three-seed continuation/evaluation protocol; compare architectures descriptively.",
    fontsize=9.4,
    color="#62707C"
)

# Save publication-quality exports
for ext, path in paths.items():
    fig.savefig(
        path,
        dpi=240,
        facecolor="white"
    )
    print("SAVED:", path)

plt.close(fig)

print("\nSUCCESS: Figure 2 with ABMIL generated.")
