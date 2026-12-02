#!/usr/bin/env python3
"""
Prepare artifacts for Supplementary Figure S7 (temporal holdout).

Inputs (saved outputs of the EVEE revision item 2 run, frozen v5 sequence probe):
    /mnt/data/artifacts/ryo/evee_revision/item2_temporal/manifest.csv         variant_id, label (pathogenic/benign)
    /mnt/data/artifacts/ryo/evee_revision/item2_temporal/manifest_retry.csv   same, retried variants
    /mnt/data/artifacts/ryo/evee_revision/item2_temporal/scores_v5.parquet        variant_id, eff_pathogenic
    /mnt/data/artifacts/ryo/evee_revision/item2_temporal/scores_v5_retry.parquet  same, retried variants
    /mnt/data/artifacts/ryo/evee_revision/item2_temporal/temporal_metrics_final.parquet
        AUROC/AUPRC with 1,000-resample bootstrap CIs, overall and by consequence
        (written by evee-revision/item2_temporal/evaluate.py --final)

Outputs:
    artifacts/temporal_holdout_curves.csv           ROC and PR curve points (PR downsampled)
    artifacts/temporal_holdout_by_consequence.csv   copy of temporal_metrics_final (Overall + groups)

Run:
    uv run python scripts/prepare/temporal_holdout_artifact.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
SRC = Path("/mnt/data/artifacts/ryo/evee_revision/item2_temporal")
OUT_CURVES = ROOT / "artifacts" / "temporal_holdout_curves.csv"
OUT_GROUPS = ROOT / "artifacts" / "temporal_holdout_by_consequence.csv"
N_PR = 2000  # PR points kept after downsampling on recall


def main():
    man = pl.concat([pl.read_csv(SRC / f) for f in ("manifest.csv", "manifest_retry.csv")]).unique("variant_id")
    sc = pl.concat([pl.read_parquet(SRC / f, columns=["variant_id", "eff_pathogenic"])
                    for f in ("scores_v5.parquet", "scores_v5_retry.parquet")]).unique("variant_id")
    d = man.join(sc, on="variant_id", how="inner").filter(pl.col("label").is_in(["pathogenic", "benign"]))
    y = (d["label"] == "pathogenic").cast(pl.Int8).to_numpy()
    s = d["eff_pathogenic"].to_numpy()

    m = pl.read_parquet(SRC / "temporal_metrics_final.parquet").to_pandas()
    ov = m[m["group"] == "Overall"].iloc[0]
    au, ap = roc_auc_score(y, s), average_precision_score(y, s)
    assert len(y) == ov["n"] and y.sum() == ov["n_path"], (len(y), y.sum())
    assert abs(au - ov["auroc"]) < 1e-9 and abs(ap - ov["auprc"]) < 1e-9, (au, ap)

    fpr, tpr, _ = roc_curve(y, s)  # drop_intermediate keeps the exact step shape
    prec, rec, _ = precision_recall_curve(y, s)
    # recall is decreasing; keep endpoints plus points nearest an even recall grid
    keep = np.unique(np.concatenate([[0, len(rec) - 1],
                                     np.searchsorted(-rec, -np.linspace(1, 0, N_PR), side="left").clip(0, len(rec) - 1)]))
    curves = pd.concat([
        pd.DataFrame({"curve": "roc", "x": fpr, "y": tpr}),
        pd.DataFrame({"curve": "pr", "x": rec[keep], "y": prec[keep]}),
    ])
    OUT_CURVES.parent.mkdir(parents=True, exist_ok=True)
    curves.to_csv(OUT_CURVES, index=False, float_format="%.6g")
    m.to_csv(OUT_GROUPS, index=False, float_format="%.6g")
    print(f"{len(y):,} SNVs ({y.sum():,} pathogenic), AUROC {au:.4f}, AUPRC {ap:.4f}; "
          f"ROC {len(fpr)} pts, PR {keep.size} pts -> {OUT_CURVES.name}, {OUT_GROUPS.name}")


if __name__ == "__main__":
    main()
