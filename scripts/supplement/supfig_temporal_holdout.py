#!/usr/bin/env python3
"""
Supplementary Figure S7 — Temporal holdout of the frozen probe.

Left, ROC curve; middle, precision-recall curve (dotted line = pathogenic fraction);
right, AUROC and AUPRC by consequence with 95% bootstrap CIs (groups with n >= 100).

Input:  artifacts/temporal_holdout_curves.csv, artifacts/temporal_holdout_by_consequence.csv
Output: figures/supplement/supfig_temporal_holdout.{png,pdf}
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
from theme.theme import apply_theme, save_figure, COLORS

ARTIFACTS = ROOT / "artifacts"
OUT_STEM = ROOT / "figures" / "supplement" / "supfig_temporal_holdout"
MIN_N = 100

apply_theme()


def main():
    cur = pd.read_csv(ARTIFACTS / "temporal_holdout_curves.csv")
    m = pd.read_csv(ARTIFACTS / "temporal_holdout_by_consequence.csv")
    ov = m[m["group"] == "Overall"].iloc[0]
    g = m[(m["group"] != "Overall") & m["auroc"].notna() & (m["n"] >= MIN_N)].reset_index(drop=True)
    c_au, c_ap = COLORS["gf_orange"], COLORS["steel"]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.6]})

    roc = cur[cur["curve"] == "roc"]
    ax[0].plot(roc["x"], roc["y"], color=c_au, lw=2)
    ax[0].plot([0, 1], [0, 1], ls=":", color=COLORS["gray"])
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate",
              title=f"ROC, all {int(ov['n']):,} new SNVs\n"
                    f"AUROC {ov['auroc']:.3f} [{ov['auroc_lo']:.3f}, {ov['auroc_hi']:.3f}]")

    pr = cur[cur["curve"] == "pr"]
    ax[1].plot(pr["x"], pr["y"], color=c_au, lw=2)
    ax[1].axhline(ov["base_rate"], ls=":", color=COLORS["gray"])
    ax[1].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
              title=f"Precision-recall (prevalence {ov['base_rate']:.2f})\n"
                    f"AUPRC {ov['auprc']:.3f} [{ov['auprc_lo']:.3f}, {ov['auprc_hi']:.3f}]")

    x, w = np.arange(len(g)), 0.38
    for off, col, lab, c in [(-w / 2, "auroc", "AUROC", c_au), (w / 2, "auprc", "AUPRC", c_ap)]:
        val = g[col].to_numpy()
        ax[2].bar(x + off, val, w, color=c, label=lab,
                  yerr=[val - g[f"{col}_lo"].to_numpy(), g[f"{col}_hi"].to_numpy() - val], capsize=2)
    ax[2].set_xticks(x, [f"{r.group}\n{int(r.n_path):,}/{int(r.n):,}" for r in g.itertuples()], fontsize=8)
    ax[2].set(ylim=(0, 1.2), ylabel="Score (95% bootstrap CI)", title="By consequence (pathogenic / n)")
    ax[2].legend(frameon=False, loc="upper center", ncol=2)

    fig.suptitle("Temporal holdout: frozen EVEE probe on ClinVar SNVs first seen "
                 "2026-03-21 to 2026-10-11 (no retraining)", fontsize=12)
    fig.tight_layout()
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, OUT_STEM)
    print(f"Saved: {OUT_STEM}.png / .pdf")


if __name__ == "__main__":
    main()
