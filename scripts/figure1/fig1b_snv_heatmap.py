#!/usr/bin/env python3
"""
SNV heatmap — ClinVar pathogenicity prediction across SNV consequence types.

AUROC heatmap for Evo2 covariance probe, Evo2 mean probe, Evo2 loss,
CADD v1.7, GPN-Star M447/P243, GPN-MSA, NTv3, AlphaMissense, Pangolin and AlphaGenome
on 833,970 variants from genes <= 100 kb with >= 1 star review status.
GPN-Star and Pangolin were scored on a rebuilt version of this set (839,307 variants);
Pangolin covers splice variants only, so its Overall cell repeats its Splice value.

Input:  artifacts/snv_benchmark.feather, artifacts/new_methods_benchmark.feather
Output: figures/figure1/fig1b_snv_heatmap.{png,pdf}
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
OUT_STEM = ROOT / "figures" / "figure1" / "fig1b_snv_heatmap"

apply_theme()


def plot(ax, aspect="equal"):
    """Plot Figure 1B onto given axes."""
    strat_df = pl.read_ipc(ARTIFACTS / "snv_benchmark.feather")
    df = prepare(add_new_methods(strat_df, ARTIFACTS, "fig1b_snv"))
    plot_heatmap(ax, df, "auroc", aspect=aspect)


# ── Shared cell sizing (must match indel heatmap) ─────────────────
CELL_SIZE = 0.55          # inches per cell edge
H_PAD     = 2.0           # extra height for x-tick labels + margins
W_PAD     = 2.5           # extra width  for y-tick labels + margins
N_ROWS    = 8             # consequence types
N_COLS    = 11            # methods (may shrink if some missing)


def main():
    fig_h = N_ROWS * CELL_SIZE + H_PAD
    fig_w = N_COLS * CELL_SIZE + W_PAD
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    plot(ax)
    fig.tight_layout()
    save_figure(fig, OUT_STEM)
    print(f"Saved: {OUT_STEM}.png / .pdf")


if __name__ == "__main__":
    main()
