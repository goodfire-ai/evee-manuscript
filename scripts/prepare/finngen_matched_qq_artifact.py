#!/usr/bin/env python3
"""
Supplementary Figure S19 and reviewer 2.6 — FinnGen R12 enrichment under additional matching.

Internal: needs the FinnGen R12 revision outputs on the cluster. Reuses the load, strata and
matching code of the revision analysis (10_expanded_analysis.py) so the plotted control draws are
the same procedure as the reported ratios (5:1 within strata, seed 0).

Inputs:
  /mnt/home/ryo/evee-revision/item7_finngen/r12_full/10_expanded_analysis.py (load, strata, Pool)
  /mnt/data/artifacts/ryo/evee_revision/item7_finngen/r12_full/{per_variant_r12,lambda_r12,...}.parquet
Outputs:
  artifacts/finngen_matched_qq_points.csv   QQ points per matching scheme, EVEE group and arm
                                            (points with expected -log10 p < 1 thinned to 400 per series)
  artifacts/finngen_matched_lambda.csv      lambda_GC, matched-control lambda (median of 100 draws) and
                                            ratio with 95% 1 Mb block-bootstrap CIs: EVEE by matching
                                            scheme, and EVEE vs CADD at equal top fractions
                                            (AF x consequence x INFO matching)
"""
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
CODE = Path("/mnt/home/ryo/evee-revision/item7_finngen/r12_full/10_expanded_analysis.py")
MATCHINGS = ["AF", "AF x consequence", "AF x consequence x INFO"]
GROUPS = [(">= 0.95", 0.95), (">= 0.80", 0.80)]
N_THIN = 400


def qq(p):
    p = np.sort(np.clip(p, 1e-300, 1))
    e = (np.arange(1, p.size + 1) - 0.5) / p.size
    return -np.log10(e), -np.log10(p)


def thin(x, y, rng):
    low = np.flatnonzero(x < 1)
    keep = np.flatnonzero(x >= 1)
    if low.size > N_THIN:
        low = np.sort(rng.choice(low, N_THIN, replace=False))
    i = np.sort(np.concatenate([keep, low]))
    return x[i], y[i]


def main():
    spec = importlib.util.spec_from_file_location("ea", CODE)
    ea = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ea)

    v = ea.load()
    t = v.filter((pl.col("src") == "clinvar_overlap") & pl.col("evee_prod").is_not_null())
    pc = ea.sidak_from_mlogp(t["max_mlogp"].to_numpy())
    ab, cs, _, ib = ea.strata_arrays(t)
    S = {"AF": ab, "AF x consequence": ab * 100 + cs, "AF x consequence x INFO": (ab * 100 + cs) * 10 + ib}
    sc = t["evee_prod"].to_numpy().astype(float)

    rows, thin_rng = [], np.random.default_rng(0)
    for mname in MATCHINGS:
        for gname, th in GROUPS:
            hi = sc >= th
            pool_mask = ~hi
            pool = ea.Pool(S[mname][pool_mask])
            kept, ctrl = pool.draw(S[mname][hi], np.random.default_rng(0))   # same draw as the published panel
            for arm, p in (("high", pc[hi][kept]), ("control", pc[pool_mask][ctrl])):
                x, y = thin(*qq(p), thin_rng)
                rows.append(pl.DataFrame({"matching": mname, "group": gname, "arm": arm,
                                          "expected": x, "observed": y}))
    pts = pl.concat(rows)
    pts.write_csv(ROOT / "artifacts" / "finngen_matched_qq_points.csv", float_precision=5)

    lt = pl.read_parquet(ea.D / "lambda_r12.parquet").filter((pl.col("panel") == "clinvar") & pl.col("consequence").is_null())
    keep = ["block", "method", "group", "matching", "top_fraction", "n_set", "n_hi", "n_hi_matched", "n_blocks",
            "lambda_hi", "lambda_hi_lo", "lambda_hi_hi", "lambda_ctrl", "lambda_ctrl_lo", "lambda_ctrl_hi",
            "ratio", "ratio_lo", "ratio_hi"]
    lam = lt.filter(((pl.col("block") == "matched") & (pl.col("method") == "EVEE")) | (pl.col("block") == "head_to_head")).select(keep)
    lam.write_csv(ROOT / "artifacts" / "finngen_matched_lambda.csv")
    print(f"Saved: finngen_matched_qq_points.csv ({pts.height} rows), finngen_matched_lambda.csv ({lam.height} rows)")


if __name__ == "__main__":
    main()
