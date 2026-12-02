#!/usr/bin/env python3
"""
Build the cross-model probe comparison artifacts (Supplementary Figures S9, S10).

Inputs (internal, written by evee-revision/item1_backbones/evaluate.py and select_layers.py):
  /mnt/data/artifacts/ryo/evee_revision/item1_backbones/item1_metrics.parquet
      model, readout, group, n, n_path, auroc(+lo/hi), auprc(+lo/hi), n_common.
      Out-of-fold AUROC/AUPRC on the 49,729 SNVs scored by every (model, readout),
      5-fold gene holdout, 1000 variant-level bootstrap resamples (seed 0) for 95% CIs.
  /mnt/data/artifacts/ryo/evee_revision/item1_backbones/layer_curves.parquet
      model, readout, layer, depth, fold, inner_auroc (best hyperparameter per layer,
      inner gene-grouped CV on each outer fold's training genes).
  /mnt/data/artifacts/ryo/evee_revision/item1_backbones/selection.parquet
      model, readout, fold, layer, hyper, inner_auroc (configuration chosen per outer fold).

Outputs:
  artifacts/backbone_probe_metrics.csv
  artifacts/backbone_layer_curves.csv
  artifacts/backbone_layer_selection.csv
"""
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SRC = Path("/mnt/data/artifacts/ryo/evee_revision/item1_backbones")
OUT = ROOT / "artifacts"


def main():
    OUT.mkdir(exist_ok=True)
    met = pl.read_parquet(SRC / "item1_metrics.parquet").sort("model", "readout", "group")
    met.write_csv(OUT / "backbone_probe_metrics.csv")
    cur = pl.read_parquet(SRC / "layer_curves.parquet").select(
        "model", "readout", "layer", "depth", "fold", "inner_auroc").sort("model", "readout", "depth", "fold")
    cur.write_csv(OUT / "backbone_layer_curves.csv")
    sel = pl.read_parquet(SRC / "selection.parquet").sort("model", "readout", "fold")
    sel.write_csv(OUT / "backbone_layer_selection.csv")
    print(f"metrics {met.height} rows, curves {cur.height} rows, selection {sel.height} rows -> {OUT}")


if __name__ == "__main__":
    main()
