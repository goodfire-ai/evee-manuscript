#!/usr/bin/env python3
"""
Supplementary Figure S14: fixed-prompt ablation of interpretation context.

Rows: judge (GPT-6 Astra, Claude Opus 4.6). Columns: mechanism, biological
accuracy, specificity, composite. Bars: mean over variants of the per-variant
average over Haiku 4.5, Sonnet 4.6 and Opus 4.6 interpretations, for eight
conditions; error bars are 95% bootstrap CIs over variants.

Input:  artifacts/autointerp_fixed_prompt_ablation.csv
Output: figures/supplement/supfig_autointerp_ablation.{png,pdf}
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
OUT_STEM = ROOT / "figures" / "supplement" / "supfig_autointerp_ablation"

apply_theme()

JUDGES = ["GPT-6 Astra", "Claude Opus 4.6"]
AXES = [
    ("mechanism_score", "Mechanism"),
    ("biological_accuracy", "Biological accuracy"),
    ("specificity", "Specificity"),
    ("composite", "Composite"),
]
COLORS = {
    "arm_meta": "#7f7f7f",
    "arm_shuf_rand": "#bdbdbd",
    "arm_shuf": "#9ecae1",
    "arm_profile": "#2b8cbe",
    "arm_score": "#fdd0a2",
    "arm_score_shuf_rand": "#fdae6b",
    "arm_score_shuf": "#e6550d",
    "arm_both": "#a63603",
}


def main():
    df = pd.read_csv(ARTIFACTS / "autointerp_fixed_prompt_ablation.csv")
    fig, axs = plt.subplots(len(JUDGES), len(AXES), figsize=(18.2, 8.1), squeeze=False)
    for r, judge in enumerate(JUDGES):
        for c, (axis, title) in enumerate(AXES):
            a = axs[r, c]
            sub = df[(df.judge == judge) & (df.axis == axis)].sort_values("order")
            for k, row in enumerate(sub.itertuples()):
                a.bar(k, row.mean, 0.75, color=COLORS[row.condition], label=row.label)
                a.errorbar(k, row.mean, yerr=[[row.mean - row.ci_lo], [row.ci_hi - row.mean]],
                           color="k", lw=0.9, capsize=2)
                a.text(k, row.ci_hi + 0.04, f"{row.mean:.2f}", ha="center", fontsize=7.5)
            a.set_ylim(1.5, 5)
            a.set_xticks([])
            a.tick_params(labelsize=10)
            if r == 0:
                a.set_title(title, fontsize=12)
            if c == 0:
                a.set_ylabel(f"{judge} judge", fontsize=10)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    save_figure(fig, OUT_STEM, dpi=200)
    print(f"Saved: {OUT_STEM}.png / .pdf")


if __name__ == "__main__":
    main()
