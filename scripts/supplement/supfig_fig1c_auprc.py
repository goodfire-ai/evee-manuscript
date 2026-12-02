#!/usr/bin/env python3
"""
Supplementary Figure S6 — AUPRC companion to Figure 1c.

Same methods, column order and consequence groups as Figure 1c, AUPRC instead of AUROC,
color scale 0 to 1.

Input:  artifacts/deconf_benchmark.feather, artifacts/new_methods_benchmark.feather
Output: figures/supplement/supfig_fig1c_auprc.{png,pdf}
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from theme.theme import apply_theme, save_figure

sys.path.insert(0, str(ROOT / "scripts" / "figure1"))
from _heatmap_common import add_new_methods, prepare, plot_heatmap

ARTIFACTS = ROOT / "artifacts"
OUT_STEM = ROOT / "figures" / "supplement" / "supfig_fig1c_auprc"

apply_theme()


def main():
    strat_df = pl.read_ipc(ARTIFACTS / "deconf_benchmark.feather")
    df = prepare(add_new_methods(strat_df, ARTIFACTS, "fig1c_deconf_test"))
    fig, ax = plt.subplots(figsize=(11 * 0.55 + 2.5, 8 * 0.55 + 2.0))
    plot_heatmap(ax, df, "auprc", vmin=0.0)
    fig.tight_layout()
    save_figure(fig, OUT_STEM)
    print(f"Saved: {OUT_STEM}.png / .pdf")


if __name__ == "__main__":
    main()
