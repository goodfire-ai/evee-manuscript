#!/usr/bin/env python3
"""
Supplementary Figure: the same probes applied to other genomic foundation models.

Heatmap of out-of-fold AUROC by consequence type (rows) for native zero-shot score,
mean-pooled probe and covariance probe (columns) of Evo 2 7B, NTv3 650M, AlphaGenome
and GPN-Star M447, on a separately rebalanced ClinVar benchmark of 49,729 SNVs with five-fold gene holdout.
Port of evee-revision/item1_backbones/evaluate.py::heatmap.

Input:  artifacts/backbone_probe_metrics.csv
Output: figures/supplement/supfig_backbone_probes.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from theme.theme import FONT_SIZE_CELL, FONT_SIZE_TICK, HEATMAP_CMAP, apply_theme, save_figure

ARTIFACTS = ROOT / "artifacts"
OUT_STEM = ROOT / "figures" / "supplement" / "supfig_backbone_probes"

GROUPS = ["Overall", "Missense", "Synonymous", "Nonsense", "Splice", "UTR", "Intronic",
          "Non-coding Transcript", "Other"]
MODEL_ORDER = ["evo2", "ntv3", "alphagenome", "gpnstar"]
READOUTS = ["native", "mean", "covariance"]
MODEL_LABEL = {"evo2": "Evo2 7B", "ntv3": "NTv3 650M", "alphagenome": "AlphaGenome", "gpnstar": "GPN-Star M447"}
READOUT_LABEL = {"native": "Native", "mean": "Mean", "covariance": "Covariance"}
METRIC = "auroc"

apply_theme()


def main():
    met = pd.read_csv(ARTIFACTS / "backbone_probe_metrics.csv")
    cols = [(m, r) for m in MODEL_ORDER for r in READOUTS
            if ((met["model"] == m) & (met["readout"] == r)).any()]
    groups = [g for g in GROUPS if g in set(met["group"])]
    idx = met.set_index(["model", "readout", "group"])
    M = np.full((len(groups), len(cols)), np.nan)
    for j, (m, r) in enumerate(cols):
        for i, g in enumerate(groups):
            if (m, r, g) in idx.index:
                M[i, j] = idx.loc[(m, r, g), METRIC]
    n_common = int(met["n_common"].iloc[0])
    ref = idx.loc[cols[0][0], cols[0][1]]
    seps = [j - 0.5 for j in range(1, len(cols)) if cols[j][0] != cols[j - 1][0]]

    fig, ax = plt.subplots(figsize=(0.62 * len(cols) + 3.2, 0.55 * len(groups) + 2.2))
    ax.imshow(M, aspect="equal", cmap=HEATMAP_CMAP, vmin=0.5, vmax=1.0)
    for x in seps:
        ax.axvline(x, color="white", linewidth=2.5)
    ax.axhline(0.5, color="white", linewidth=2.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{MODEL_LABEL[m]}\n{READOUT_LABEL[r]}" for m, r in cols], fontsize=FONT_SIZE_TICK,
                       fontweight="semibold", rotation=45, ha="right")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([])
    for i, g in enumerate(groups):
        st = f"(n={int(ref.loc[g, 'n']):,}, {100 * ref.loc[g, 'n_path'] / ref.loc[g, 'n']:.1f}%P)" if g in ref.index else ""
        ax.text(-0.02, i - 0.01, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=FONT_SIZE_TICK, fontweight="semibold")
        ax.text(-0.02, i + 0.23, st, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=FONT_SIZE_TICK - 1, color="#444444")
    for i in range(len(groups)):
        for j in range(len(cols)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=FONT_SIZE_CELL - 1,
                        fontweight="semibold", color="#222222")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(0.8)
    ax.set_title(f"bench50k SNVs, 5-fold gene holdout ({n_common:,} variants), {METRIC.upper()}", pad=8)
    fig.tight_layout()
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, OUT_STEM)
    print(f"Saved: {OUT_STEM}.png / .pdf")


if __name__ == "__main__":
    main()
