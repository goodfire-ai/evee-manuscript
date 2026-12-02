#!/usr/bin/env python3
"""
Build the artifacts for Supplementary Figure S17 (RNA-seq validation of pathogenic
splice variants selected by EVEE or by Pangolin) and its control summaries.

Inputs (internal, item 6 RNA-seq revision outputs):
  /mnt/data/artifacts/ryo/evee_revision/item6_rnaseq/fixed_sets/set1_rows.parquet
      Set 1 carrier rows (ClinVar P and B, stars >= 1, CCLE carrier, no score preselection)
  /mnt/data/artifacts/ryo/evee_revision/item6_rnaseq/original_vs_pangolin/pangolin_pool_scores.parquet
      Pangolin max |gain or loss| within 50 bp per variant
  /mnt/data/artifacts/ryo/evee_revision/item6_rnaseq/original_vs_pangolin/arm_rows.parquet
      Published Fig 4c carrier rows (for the median-over-carriers sensitivity)
  /mnt/data/artifacts/ryo/evee_revision/item6_rnaseq/negatives/partA_rates.csv
      Carrier and non-carrier rates with original and corrected junction assignments
      (negatives/53_analyze.py, 100 seeded non-carrier draws)

Outputs:
  artifacts/rna_validation_pangolin.csv   one row per Set 1 pathogenic splice variant passing the
                                          Fig 4c rule using the original junction assignments, with
                                          EVEE and Pangolin scores for the canonical overlap
  artifacts/rna_validation_controls.csv   carrier rates, non-carrier false rates and the
                                          median-over-carriers sensitivity

Fig 4c rule: no tissue mismatch, >= 5 junction reads, stars >= 2, VAF-corrected
PSI = clip((PSI - (1 - VAF)) / VAF, 0, 1); per variant the most disrupted carrier and the
maximum VAF; Hom/LOH VAF >= 0.8, Het 0.4 to 0.8, subclonal dropped; validated if PSI < 0.30.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = Path("/mnt/data/artifacts/ryo/evee_revision/item6_rnaseq")
OUT_VARIANTS = ROOT / "artifacts" / "rna_validation_pangolin.csv"
OUT_CONTROLS = ROOT / "artifacts" / "rna_validation_controls.csv"
CUTOFF = 0.5


def zygosity(vaf):
    return np.where(vaf >= 0.8, "Hom/LOH", np.where(vaf >= 0.4, "Het", "subclonal"))


def rule_rows(t):
    s = t[(t.tissue_mismatch.astype(int) == 0) & (t.carrier_total_reads >= 5) & (t.stars >= 2)].copy()
    s["psi_mut"] = ((s.carrier_psi_canon - (1 - s.vaf)) / s.vaf).clip(0, 1.0)
    return s


def per_variant(s, agg="min"):
    s = s.sort_values("psi_mut")
    best = s.drop_duplicates("variant_id").set_index("variant_id")
    g = s.groupby("variant_id").agg(psi_mut=("psi_mut", agg), vaf_max=("vaf", "max")).reset_index()
    g["zygosity"] = zygosity(g.vaf_max)
    g = g[g.zygosity != "subclonal"].copy()
    g["validated"] = g.psi_mut < 0.30
    for c in ("rs_id", "gene_name", "hgvsc", "stars", "pathogenicity", "pangolin", "bg_psi_median"):
        if c in best.columns:
            g[c] = g.variant_id.map(best[c])
    return g


def build_variants():
    s1 = pd.read_parquet(SRC / "fixed_sets" / "set1_rows.parquet")
    pang = pd.read_parquet(SRC / "original_vs_pangolin" / "pangolin_pool_scores.parquet")[["variant_id", "pangolin"]]
    s1 = s1.drop(columns=[c for c in ("pangolin",) if c in s1.columns]).merge(pang, on="variant_id", how="left")
    s1 = s1[s1.has_outcome.astype(bool) & (s1.label == "pathogenic")]
    parts = []
    for tier, cat in (("T1", "Canonical splice"), ("T2", "Intronic")):
        g = per_variant(rule_rows(s1[s1.tier == tier]))
        g.insert(1, "category", cat)
        parts.append(g)
    v = pd.concat(parts, ignore_index=True)
    v = v.rename(columns={"pathogenicity": "evee", "psi_mut": "min_vaf_corrected_psi",
                          "bg_psi_median": "noncarrier_median_psi"})
    v["selected_evee"] = v.evee >= CUTOFF
    v["selected_pangolin"] = v.pangolin >= CUTOFF
    v = v[v.selected_evee | v.selected_pangolin]
    cols = ["variant_id", "rs_id", "gene_name", "hgvsc", "category", "stars", "evee", "pangolin",
            "selected_evee", "selected_pangolin", "vaf_max", "zygosity", "min_vaf_corrected_psi",
            "validated", "noncarrier_median_psi"]
    return v[cols].sort_values(["category", "variant_id"]).reset_index(drop=True)


def build_controls():
    a = pd.read_csv(SRC / "negatives" / "partA_rates.csv")
    a = a.rename(columns={"real_validated": "validated", "real_n": "n"})
    a.insert(0, "analysis", "noncarrier_control")
    a["aggregation"] = "most disrupted carrier"
    # Median-over-carriers sensitivity on the published Fig 4c rows (paper_metrics/median_carrier.py)
    arm = pd.read_parquet(SRC / "original_vs_pangolin" / "arm_rows.parquet")
    rows = []
    for arm_name, cat, label in (("T1_EVEE", "canonical", "Published Fig 4c canonical (EVEE >= 0.99)"),
                                 ("T2_EVEE", "intronic", "Published Fig 4c intronic (EVEE >= 0.99)")):
        t = arm[arm.arm == arm_name]
        s = rule_rows(t[t.pathogenicity >= 0.99])
        for agg, name in (("min", "most disrupted carrier"), ("median", "median over carriers")):
            g = per_variant(s, agg)
            rows.append(dict(analysis="carrier_aggregation", tooling="original", set=label, category=cat,
                             validated=int(g.validated.sum()), n=len(g), real_rate=g.validated.mean(),
                             aggregation=name))
    return pd.concat([a, pd.DataFrame(rows)], ignore_index=True)


def main():
    v = build_variants()
    v.to_csv(OUT_VARIANTS, index=False)
    c = build_controls()
    c.to_csv(OUT_CONTROLS, index=False)
    print(f"Wrote {OUT_VARIANTS} ({len(v)} variants)")
    print(f"Wrote {OUT_CONTROLS} ({len(c)} rows)")


if __name__ == "__main__":
    main()
