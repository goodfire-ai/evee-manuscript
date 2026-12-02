#!/usr/bin/env python3
"""
Prepare the fixed-prompt interpretation-context ablation tables
(Supplementary Figure S14, suppfig:autointerp_ablation; main-text contrasts).

150 expert-reviewed ClinVar variants (broad + random_500 sets), eight
conditions under one system prompt (prompt P_prod_hyp3), interpretations from
Haiku 4.5, Sonnet 4.6 and Opus 4.6, scored with the v2 judge prompts by
GPT-6 Astra and Claude Opus 4.6.

Inputs (internal, restored from R2):
  /mnt/data/artifacts/ryo/evee_revision/item_llm_judge/code_a724680/eval/results/
      mechanism_judge_{broad,random_500}_pt_prod_hyp3_v2_{astra,opus}_final.csv
      bio_judge_{broad,random_500}_pt_prod_hyp3_v2_{astra,opus}_final.csv
  /mnt/data/artifacts/ryo/evee_revision/item_llm_judge/prompt_test/
      ids_{broad,random_500}.txt   (the 150 evaluated variant ids)

Method (matches the original analysis): mechanism and bio rows are inner-joined
on (variant, config, model); composite = mean of available axes; each variant's
score is averaged over the three models; per-condition means and paired
per-variant differences get 95% percentile CIs from 10,000 bootstrap resamples
of variants, with a fresh numpy default_rng(0) for every interval.

Outputs:
  artifacts/autointerp_fixed_prompt_ablation.csv   per judge x axis x condition
  artifacts/autointerp_fixed_prompt_contrasts.csv  paired differences
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"

BASE = Path("/mnt/data/artifacts/ryo/evee_revision/item_llm_judge")
RESULTS = BASE / "code_a724680" / "eval" / "results"
IDS = BASE / "prompt_test"
TAG = "pt_prod_hyp3_v2"
SETS = ["broad", "random_500"]
JUDGES = [("astra", "GPT-6 Astra"), ("opus", "Claude Opus 4.6")]

KEYS = ["variant_id", "config", "model"]
AXES = ["mechanism_score", "biological_accuracy", "specificity", "composite"]
CONDITIONS = [
    ("arm_meta", "Metadata"),
    ("arm_shuf_rand", "+Random profile"),
    ("arm_shuf", "+Matched profile"),
    ("arm_profile", "+Profile"),
    ("arm_score", "+Score"),
    ("arm_score_shuf_rand", "+Score +Random profile"),
    ("arm_score_shuf", "+Score +Matched profile"),
    ("arm_both", "+Score +Profile"),
]
# (name, a, b): mean over variants of (a - b)
CONTRASTS = [
    ("Score vs metadata", "arm_score", "arm_meta"),
    ("Profile vs metadata", "arm_profile", "arm_meta"),
    ("Both vs metadata", "arm_both", "arm_meta"),
    ("Both vs score", "arm_both", "arm_score"),
    ("Profile vs matched", "arm_profile", "arm_shuf"),
    ("Profile vs random", "arm_profile", "arm_shuf_rand"),
    ("Matched vs metadata", "arm_shuf", "arm_meta"),
    ("Random vs metadata", "arm_shuf_rand", "arm_meta"),
    ("Matched vs random", "arm_shuf", "arm_shuf_rand"),
    ("Both vs score+matched", "arm_both", "arm_score_shuf"),
    ("Both vs score+random", "arm_both", "arm_score_shuf_rand"),
    ("Score+matched vs score", "arm_score_shuf", "arm_score"),
    ("Score+random vs score", "arm_score_shuf_rand", "arm_score"),
]
N_BOOT = 10_000
SEED = 0


def load_set(judge: str, s: str) -> pd.DataFrame:
    m = pd.read_csv(RESULTS / f"mechanism_judge_{s}_{TAG}_{judge}_final.csv")
    b = pd.read_csv(RESULTS / f"bio_judge_{s}_{TAG}_{judge}_final.csv")
    x = m[KEYS + ["mechanism_score"]].merge(b[KEYS + AXES[1:3]], on=KEYS)
    for c in AXES[:3]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["composite"] = x[AXES[:3]].mean(axis=1)
    ids = set((IDS / f"ids_{s}.txt").read_text().split())
    x = x[x["variant_id"].isin(ids)].copy()
    x["variant_id"] = s + "|" + x["variant_id"]
    return x


def boot_ci(v) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    v = np.asarray(v, dtype=float)
    b = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def main():
    means, diffs = [], []
    for judge, jlabel in JUDGES:
        x = pd.concat([load_set(judge, s) for s in SETS])
        print(f"{jlabel}: {x.variant_id.nunique()} variants, {len(x)} rows")
        for ax in AXES:
            pv = x.groupby(["variant_id", "config"])[ax].mean().unstack()
            for k, (c, lab) in enumerate(CONDITIONS):
                v = pv[c].dropna()
                mu, lo, hi = boot_ci(v)
                means.append(dict(judge=jlabel, axis=ax, order=k, condition=c, label=lab,
                                  n_variants=len(v), mean=mu, ci_lo=lo, ci_hi=hi))
            for name, a, b in CONTRASTS:
                d = (pv[a] - pv[b]).dropna()
                mu, lo, hi = boot_ci(d)
                diffs.append(dict(judge=jlabel, axis=ax, contrast=name, arm_a=a, arm_b=b,
                                  n_variants=len(d), mean_diff=mu, ci_lo=lo, ci_hi=hi))
    ART.mkdir(exist_ok=True)
    m = pd.DataFrame(means)
    d = pd.DataFrame(diffs)
    m.to_csv(ART / "autointerp_fixed_prompt_ablation.csv", index=False, float_format="%.6f")
    d.to_csv(ART / "autointerp_fixed_prompt_contrasts.csv", index=False, float_format="%.6f")
    print(f"Wrote {len(m)} + {len(d)} rows to {ART}")


if __name__ == "__main__":
    main()
