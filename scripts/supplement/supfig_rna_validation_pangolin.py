#!/usr/bin/env python3
"""
Supplementary Figure S17: RNA-seq validation of pathogenic splice variants selected by
EVEE or by Pangolin (score >= 0.5), using the Fig 4c validation rule.

Bars use variant counts from the corrected junction assignments; labels give validated/tested.
Zygosity bars pool the canonical and intronic splice tiers.

Inputs: artifacts/rna_validation_controls.csv (bar counts)
        artifacts/rna_validation_pangolin.csv (canonical variant overlap)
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

GROUPS = {
    "Canonical\nsplice": ["canonical"],
    "Intronic": ["intronic"],
    "Hom/LOH\n(splice)": ["canonical, Hom/LOH", "intronic, Hom/LOH"],
    "Het\n(splice)": ["canonical, Het", "intronic, Het"],
}
COLOR = {"EVEE": COLORS["gf_orange"], "Pangolin": "#2966a3"}


def variant_counts(controls, method):
    sets = [f"Set 1 pathogenic {tier}, {method} >= 0.5" for tier in ("canonical", "intronic")]
    rows = controls.loc[
        (controls["analysis"] == "noncarrier_control")
        & (controls["tooling"] == "anchoring-fixed")
        & controls["set"].isin(sets)
    ].set_index("category")
    if not rows.index.is_unique:
        raise ValueError(f"Duplicate corrected variant counts for {method}")
    counts = rows[["validated", "n"]]
    return {label: counts.loc[categories].sum() for label, categories in GROUPS.items()}


def main():
    controls = pd.read_csv(ARTIFACTS / "rna_validation_controls.csv")
    res = {method: variant_counts(controls, method) for method in COLOR}

    xs = np.arange(len(GROUPS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for p, off in (("EVEE", -w / 2), ("Pangolin", w / 2)):
        for i, counts in enumerate(res[p].values()):
            n, d = counts["validated"], counts["n"]
            pct = 100 * n / d
            ax.bar(xs[i] + off, pct, w, color=COLOR[p], alpha=0.9, edgecolor="white", lw=0.5)
            ax.text(xs[i] + off, pct + 2, f"{n}/{d}", ha="center", va="bottom", fontsize=6.5,
                    fontweight="bold", color=COLOR[p])
    ax.axvline(1.5, color="#cccccc", lw=0.5, ls=":")
    ax.text(0.5, 112, "By mechanism", ha="center", fontsize=7, color="#666666", style="italic")
    ax.text(2.5, 112, "By zygosity (splice tiers)", ha="center", fontsize=7, color="#666666", style="italic")
    ax.axhline(100, color="#bbbbbb", lw=0.5, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels(list(GROUPS), fontsize=8)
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

    for p, grouped in res.items():
        print(p, {k.replace("\n", " "): f"{x['validated']}/{x['n']}" for k, x in grouped.items()})
    variants = pd.read_csv(ARTIFACTS / "rna_validation_pangolin.csv")
    canonical = variants.loc[variants["category"] == "Canonical splice"]
    e = set(canonical.loc[canonical["selected_evee"], "variant_id"])
    q = set(canonical.loc[canonical["selected_pangolin"], "variant_id"])
    print(f"canonical overlap: both {len(e & q)}, EVEE only {len(e - q)}, Pangolin only {len(q - e)}")


if __name__ == "__main__":
    main()
