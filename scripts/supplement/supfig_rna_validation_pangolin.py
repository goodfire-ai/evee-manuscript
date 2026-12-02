#!/usr/bin/env python3
"""
Supplementary Figure S17: RNA-seq validation of pathogenic splice variants selected by
EVEE or by Pangolin (score >= 0.5), using the Fig 4c validation rule.

Bars give the percentage of validated variants per category; labels give validated/tested.
Zygosity bars pool the canonical and intronic splice tiers.

Input:  artifacts/rna_validation_pangolin.csv
Output: figures/supplement/supfig_rna_validation_pangolin.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from theme.theme import apply_theme, save_figure, COLORS

ARTIFACTS = ROOT / "artifacts"
OUT_STEM = ROOT / "figures" / "supplement" / "supfig_rna_validation_pangolin"

apply_theme()

CATS = ["Canonical\nsplice", "Intronic", "Hom/LOH\n(splice)", "Het\n(splice)"]
SELECTORS = {"EVEE": "selected_evee", "Pangolin": "selected_pangolin"}
COLOR = {"EVEE": COLORS["gf_orange"], "Pangolin": "#2966a3"}


def groups(v, sel_col):
    x = v[v[sel_col]]
    return dict(zip(CATS, (x[x.category == "Canonical splice"], x[x.category == "Intronic"],
                           x[x.zygosity == "Hom/LOH"], x[x.zygosity == "Het"])))


def main():
    v = pd.read_csv(ARTIFACTS / "rna_validation_pangolin.csv")
    res = {p: groups(v, c) for p, c in SELECTORS.items()}

    xs = np.arange(len(CATS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for p, off in (("EVEE", -w / 2), ("Pangolin", w / 2)):
        for i, cat in enumerate(CATS):
            x = res[p][cat]
            n, d = int(x.validated.sum()), len(x)
            pct = 100 * n / d
            ax.bar(xs[i] + off, pct, w, color=COLOR[p], alpha=0.9, edgecolor="white", lw=0.5)
            ax.text(xs[i] + off, pct + 2, f"{n}/{d}", ha="center", va="bottom", fontsize=6.5,
                    fontweight="bold", color=COLOR[p])
    ax.axvline(1.5, color="#cccccc", lw=0.5, ls=":")
    ax.text(0.5, 112, "By mechanism", ha="center", fontsize=7, color="#666666", style="italic")
    ax.text(2.5, 112, "By zygosity (splice tiers)", ha="center", fontsize=7, color="#666666", style="italic")
    ax.axhline(100, color="#bbbbbb", lw=0.5, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels(CATS, fontsize=8)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Validated (%)", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(handles=[Patch(color=COLOR["EVEE"], label="EVEE ≥ 0.5"),
                       Patch(color=COLOR["Pangolin"], label="Pangolin ≥ 0.5")],
              fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.86), ncol=1)
    ax.set_title("RNA-seq validation of pathogenic splice variants selected by EVEE or Pangolin",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, OUT_STEM)
    print(f"Saved {OUT_STEM}.png/.pdf")

    for p in res:
        print(p, {k.replace("\n", " "): f"{int(x.validated.sum())}/{len(x)}" for k, x in res[p].items()})
    e = set(res["EVEE"]["Canonical\nsplice"].variant_id)
    q = set(res["Pangolin"]["Canonical\nsplice"].variant_id)
    print(f"canonical overlap: both {len(e & q)}, EVEE only {len(e - q)}, Pangolin only {len(q - e)}")


if __name__ == "__main__":
    main()
