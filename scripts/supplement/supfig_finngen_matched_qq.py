#!/usr/bin/env python3
"""
Supplementary Figure S19 — FinnGen R12 enrichment under additional matching.

Per-variant QQ plots of the minimum association p-value over 2,489 endpoints (Sidak-corrected) for
FinnGen R12 and ClinVar overlap SNVs with EVEE >= 0.95 or >= 0.80, against lower-scoring controls matched
5:1 on allele frequency (left), allele frequency and consequence (middle), and allele frequency,
consequence and imputation quality (right). Legends give lambda_GC per group and the ratio to its
controls with 95% 1 Mb block-bootstrap CIs.

Input:  artifacts/finngen_matched_qq_points.csv, artifacts/finngen_matched_lambda.csv
Output: figures/supplement/supfig_finngen_matched_qq.{png,pdf}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
OUT_STEM = ROOT / "figures" / "supplement" / "supfig_finngen_matched_qq"

MATCHINGS = ["AF", "AF x consequence", "AF x consequence x INFO"]
GROUPS = [">= 0.95", ">= 0.80"]
COLORS = {">= 0.95": "#b2182b", ">= 0.80": "#db8a48"}
CTRL = {">= 0.95": "#4d4d4d", ">= 0.80": "#999999"}


def main():
    pts = pl.read_csv(ARTIFACTS / "finngen_matched_qq_points.csv")
    lam = pl.read_csv(ARTIFACTS / "finngen_matched_lambda.csv").filter(pl.col("block") == "matched")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, mname in zip(axes, MATCHINGS):
        for g in GROUPS:
            row = lam.filter((pl.col("group") == g) & (pl.col("matching") == mname)).row(0, named=True)
            gl = g.replace(">=", "≥")
            hi = pts.filter((pl.col("matching") == mname) & (pl.col("group") == g) & (pl.col("arm") == "high"))
            ct = pts.filter((pl.col("matching") == mname) & (pl.col("group") == g) & (pl.col("arm") == "control"))
            ax.scatter(hi["expected"], hi["observed"], s=6, color=COLORS[g],
                       label=f"EVEE {gl}  λ={row['lambda_hi']:.2f}  n={row['n_hi_matched']:,}")
            ax.scatter(ct["expected"], ct["observed"], s=6, color=CTRL[g],
                       label=f"Matched controls for {gl}  λ={row['lambda_ctrl']:.2f}\n"
                             f"  ratio {row['ratio']:.2f} [{row['ratio_lo']:.2f}, {row['ratio_hi']:.2f}]")
        lim = ax.get_xlim()[1]
        ax.plot([0, lim], [0, lim], ls="--", color="0.6", lw=1)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(f"Matched on {mname.replace(' x ', ' × ')}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Expected −log10 p")
        ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    axes[0].set_ylabel("Observed −log10 p (min over 2,489 endpoints, Šidák)")
    fig.suptitle("FinnGen R12, ClinVar-overlap SNVs (production EVEE): high-EVEE vs matched EVEE-low controls", fontsize=12)
    fig.tight_layout()
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{OUT_STEM}.png", dpi=200)
    fig.savefig(f"{OUT_STEM}.pdf")
    print(f"Saved: {OUT_STEM}.png / .pdf")


if __name__ == "__main__":
    main()
