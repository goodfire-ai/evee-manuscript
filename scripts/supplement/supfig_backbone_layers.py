#!/usr/bin/env python3
"""
Supplementary Figure: layer selection for the cross-model probe comparison.

Inner-CV AUROC (training genes only) of the mean-pooled and covariance probes per extracted
layer of NTv3, AlphaGenome and GPN-Star. Line = mean over the 5 outer folds, band = range.
Port of evee-revision/item1_backbones/select_layers.py::plot_curves.

Input:  artifacts/backbone_layer_curves.csv
Output: figures/supplement/supfig_backbone_layers.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from theme.theme import apply_theme, save_figure

ARTIFACTS = ROOT / "artifacts"
OUT_STEM = ROOT / "figures" / "supplement" / "supfig_backbone_layers"

LAYER_ORDER = {
    "ntv3": ["t03", "t06", "t09", "t12", "out"],
    "alphagenome": ["tower3", "tower6", "tower9", "emb128", "out"],
    "gpnstar": ["l04", "l08", "l12", "l16"],
}
LAYER_LABEL = {"t03": "T3", "t06": "T6", "t09": "T9", "t12": "T12", "out": "Output 1 bp", "tower3": "Tower 3",
               "tower6": "Tower 6", "tower9": "Tower 9", "emb128": "Output 128 bp", "l04": "L4", "l08": "L8",
               "l12": "L12", "l16": "L16"}
MODEL_LABEL = {"ntv3": "NTv3 650M", "alphagenome": "AlphaGenome", "gpnstar": "GPN-Star M447"}
COLORS = {"mean": "#4c78a8", "covariance": "#e45756"}
READOUT_LABEL = {"mean": "Mean", "covariance": "Covariance"}

apply_theme()


def main():
    curves = pd.read_csv(ARTIFACTS / "backbone_layer_curves.csv")
    models = [m for m in LAYER_ORDER if m in set(curves["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models), 2.8), squeeze=False)
    for ax, m in zip(axes[0], models):
        c = curves[curves["model"] == m]
        for r in ("mean", "covariance"):
            s = (c[c["readout"] == r].groupby(["layer", "depth"])["inner_auroc"]
                 .agg(["mean", "min", "max"]).reset_index().sort_values("depth"))
            if s.empty:
                continue
            x = s["depth"].tolist()
            ax.plot(x, s["mean"], marker="o", color=COLORS[r], label=READOUT_LABEL[r])
            ax.fill_between(x, s["min"], s["max"], color=COLORS[r], alpha=0.15, linewidth=0)
        ax.set_xticks(range(len(LAYER_ORDER[m])))
        ax.set_xticklabels([LAYER_LABEL[l] for l in LAYER_ORDER[m]], rotation=35, ha="right")
        ax.set_title(MODEL_LABEL[m])
        ax.set_ylabel("Inner-CV AUROC")
    axes[0][-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Layer sweep: inner-CV AUROC (training genes only; line = mean over 5 outer folds, band = range)",
                 fontsize=8)
    fig.tight_layout()
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, OUT_STEM)
    print(f"Saved: {OUT_STEM}.png / .pdf")


if __name__ == "__main__":
    main()
