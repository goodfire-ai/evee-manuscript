# EVEE Manuscript Figures

Reproducible figures for [Interpretable variant effect prediction from genomic foundation model representations](https://www.biorxiv.org/content/10.64898/2026.04.10.717844).

## Data availability

The full per-variant table backing the EVEE web app — one row per ClinVar variant (4.25 M total) with the Evo 2 pathogenicity score and ~4,900 probe outputs — is archived on Zenodo:

- **DOI**: [10.5281/zenodo.19701997](https://doi.org/10.5281/zenodo.19701997)
- **Record**: https://zenodo.org/records/19701997

Released as five chromosome-balanced Parquet shards (`clean_shard_0.parquet` … `clean_shard_4.parquet`, 6.8–7.3 GB each) plus a `manifest.json`. Read all shards as one logical table:

```python
import polars as pl
df = pl.scan_parquet("clean_shard_*.parquet")
```

## MCP server

EVEE is also available as an MCP (Model Context Protocol) server, allowing Claude and other LLM agents to query variant predictions, disruption profiles, and interpretations programmatically: [goodfire-ai/evee-mcp](https://github.com/goodfire-ai/evee-mcp).

## Quick Start

```bash
uv sync                    # install dependencies
uv run evee-ms figures     # generate selected main and supplementary figure panels
```

Individual figures:

```bash
uv run python scripts/figure1/fig1b_snv_heatmap.py
uv run python scripts/figure3/fig3d_interp_quality.py
```

All scripts produce `.png` (300 DPI) and `.pdf` (vector, TrueType 42).

## Structure

```
evee-manuscript/
├── pyproject.toml           # uv project (Python 3.12)
├── src/cli.py               # CLI entry point (evee-ms)
├── theme/theme.py           # Shared matplotlib theme (Goodfire palette)
├── artifacts/               # Pre-computed feather/csv/json data files
├── figures/                 # Generated output (png + pdf)
├── notebooks/               # Demo notebook (probe inference)
└── scripts/
    ├── figure1/             # Figure 1 — pathogenicity classification (b–d)
    ├── figure2/             # Figure 2 — representations & transfer (a–d)
    ├── figure3/             # Figure 3 — mechanism decoding (b–d)
    ├── figure4/             # Figure 4 — RNA-seq validation (a–c)
    ├── figure5/             # Figure 5 — clinical & population validation (a–d)
    ├── supplement/          # Supplementary figures
    └── prepare/             # Data generation (internal)
```

## Commands

| Command | Description |
|---------|-------------|
| `uv run evee-ms figures` | Generate the listed figure panels from the released caches |
| `uv run evee-ms prepare` | Run selected internal data-preparation scripts |

## Reproducing the analyses

| Task | Public resources and scope |
|------|----------------------------|
| Reproduce figures | `uv run evee-ms figures` uses the supplied cached artifacts; no internal infrastructure is needed for this step. |
| Run covariance-probe inference | [Inference notebook](notebooks/demo_probe_inference.ipynb), [probe weights](artifacts/samples/probe.safetensors), and [sample inputs](artifacts/samples/). See the [demo instructions](#covariance-probe-demo). |
| Prepare underlying data | `uv run evee-ms prepare` runs selected preparation scripts that require internal dependencies and source data; it is not a complete embedding-extraction or training pipeline. |

Bulk embedding extraction and probe training used internal infrastructure. The original training orchestration is not included in this release. Figure 1 caches contain aggregate metrics for plotting. The protocol below describes how benchmark predictions were generated, separately from the commands that reproduce figures from those caches.

### Covariance probe demo

The notebook runs on CPU using pre-extracted Evo 2 activations for eight ClinVar variants. We tested it on Apple silicon with macOS 26.6.2, Python 3.12.8 and uv 0.13.12. The project requires Python 3.12 or later. The [lockfile](uv.lock) records the tested dependency versions.

Run these commands from the repository root.

```bash
uv sync --locked
uv run jupyter lab notebooks/demo_probe_inference.ipynb
```

Select **Run All Cells**. On the test machine, installing dependencies with an empty cache took 23 seconds and running the notebook took about 10 seconds. Section 4 reports a pathogenicity probability and predicted class for each example. The final cell prints `Accuracy: 8/8 (100%)` for these eight variants.

For your own variants, prepare Evo 2 layer-27 activations as described in Methods, following the tensor layout in section 2 of the notebook. Pass the stacked tensors to `probe.predict` as in section 4.

## Figure 1 benchmark protocol

1. **Inputs and preprocessing.** Use ClinVar release 2026-03-21 on GRCh38 and GENCODE v49. Exclude multiallelic, MNV and unannotated entries, and validate gene boundaries and reference alleles. The pathogenicity benchmarks use P/LP versus B/LB variants with at least one review star in genes no longer than 100 kb. The deconfounded subset reduces label imbalance within consequence types while accounting for their prevalence, with variants selected round-robin over genes; Methods ("Clinical variant datasets") and Supplementary Figure S8 describe the sampling and composition.
2. **Representations.** Extract Evo 2-7B layer-27 embeddings in both sequence directions using the 65-kb context described in Methods. Retain the 256 positions per direction with greatest reference–alternate cosine divergence and form alternate-minus-reference features. For indels, align the sequences and discard unmatched positions before comparison.
3. **Training and held-out predictions.** For Figure 1b, both probes used five-fold gene-holdout cross-validation. Each fold trained on four partitions and predicted only the fifth, excluding the evaluated genes from that model's training. The 80/20 split describes each fold of this five-fold procedure. Covariance-probe hyperparameters were fixed without hyperparameter-based model selection. Mean-pooled features were standardized on the training fold, with logistic-regression regularization selected by inner five-fold cross-validation. Methods ("Covariance probe", Training) gives the training settings.
4. **Evaluation and figures.** Held-out predictions were evaluated by variant consequence for the SNV and deconfounded benchmarks. Figure 1d evaluates zero-shot transfer of the SNV-trained covariance probe to indels. The figure scripts read the resulting benchmark summaries listed below; comparator scoring procedures are described in Methods ("Baseline methods").

### Train/test assignments and held-out predictions

`scripts/prepare/clinvar_benchmark_splits_artifact.py` exports these from saved phase 13 outputs (no retraining).

| File | Figure | Contents | Checks it supports |
|------|--------|----------|--------------------|
| `clinvar_fig1b_heldout.parquet` | Fig 1b, S5 | 833,970 SNVs with gene, consequence, label, the archived full-gene mean-probe fold (0–4) and the held-out windowed mean-probe score | Gene-disjoint folds (no gene in more than one fold). Recomputing AUROC and AUPRC from this file reproduces every Fig 1b mean-pooled cell (max difference 1e-16). |
| `clinvar_fig1c_sets.parquet` | Fig 1c, S6 | Union of the two Fig 1c evaluation sets (171,924 SNVs): covariance-probe `train`/`test` split and membership of the 158,616-SNV mean-probe set | Covariance train and test genes are disjoint. Identifies the 32,437-SNV covariance test subset, 29,926 of which are in the mean-probe set. |
| `clinvar_split_summary.csv` | Fig 1b/c, S5/S6 | Train and test gene and variant counts per fold or split, with gene overlap | As above |
| `clinvar_fig1b_mean_probe_checks.csv` | Fig 1b, S5 | Reproduction check, AUROC/AUPRC grouped by the archived full-gene partitions, sensitivity at 90/95/99% specificity and calibration (mean predicted, observed rate, Brier, 10-bin ECE) by consequence, all for the mean-pooled probe | Mean-pooled performance across the reference gene groups and calibration by consequence |

Notes on what the saved outputs cover.

- **Fig 1b folds.** The `full_gene_mean_fold` field comes from the phase 13 full-gene mean-pooled run. The scores in `evo2_mean_probe` come from the windowed mean-pooled run plotted in Figure 1b. All phase 13 probes called `GroupKFold(n_splits=5)` on the same gene list. GroupKFold breaks ties between equal-sized genes with numpy's unstable sort, so the folds can be rebuilt only in the original environment (a rebuild here agrees for 60% of SNVs). The fold-specific counts and metrics in these exports use the archived full-gene partitions.
- **Fig 1b "Other" row.** Both probes are scored on the same 833,970 SNVs. The covariance "Other" cell (390 SNVs, 140 pathogenic) covers stop-lost and genic-upstream variants only. The mean-pooled and baseline "Other" cells (3,498 SNVs, 260 pathogenic) also include 3,050 SNVs without a consequence annotation and 58 genic-downstream SNVs. All other consequence cells have identical counts.
- **Fig 1c sets.** The covariance probe was trained on 139,113 SNVs and evaluated once on a gene-disjoint test split of 32,437 SNVs. The mean-pooled probe and the scalar baselines were evaluated by 5-fold gene-holdout CV on 158,616 SNVs. The two Fig 1c AUROCs therefore come from different variant sets. The GPN-Star and Pangolin rows in Fig 1c use the 32,437-SNV covariance test split.
- **Not saved.** Held-out predictions for the Fig 1b covariance probe (AUROC 0.99684), both Fig 1c probes, and the Fig 1c mean-probe fold index.

## Figures

### Figure 1 — Pathogenicity classification

| Panel | Script | Description |
|-------|--------|-------------|
| b | `figure1/fig1b_snv_heatmap.py` | ClinVar SNV AUROC heatmap by consequence type, including GPN-Star M447/P243 and Pangolin |
| c | `figure1/fig1c_deconf_heatmap.py` | Deconfounded ClinVar benchmark AUROC heatmap, including GPN-Star M447/P243 and Pangolin; merged Splice and UTR cells are sample-size-weighted averages of their sub-categories |
| d | `figure1/fig1d_indel_heatmap.py` | Zero-shot indel AUROC by consequence/size/direction |

### Figure 2 — Representations & transfer

| Panel | Script | Description |
|-------|--------|-------------|
| a | `figure2/fig2a_conservation_lineplot.py` | AUROC by phyloP100way conservation tier |
| b | `figure2/fig2b_umap_pathogenicity.py` | UMAP colored by pathogenicity label |
| c | `figure2/fig2c_umap_consequence.py` | UMAP colored by VEP consequence type |
| d | `figure2/fig2d_dms_spearman.py` | DMS Spearman correlation (BRCA1, BRCA2, TP53, LDLR) |

### Figure 3 — Mechanism decoding

| Panel | Script | Description |
|-------|--------|-------------|
| b | `figure3/fig3b_probe_auroc_boxplot.py` | Annotation probe AUROC by category |
| c | `figure3/fig3c_mechanism_recovery.py` | Within-gene mechanism-class recovery across four genes (5-fold CV balanced accuracy) |
| d | `figure3/fig3d_interp_quality.py` | Context ablation interpretation-quality composite bar chart |

### Figure 4 — RNA-seq validation

| Panel | Script | Description |
|-------|--------|-------------|
| a,b | `figure4/fig4ab_brca1_rna.py` | BRCA1 rs80358099 / JHOS-4 browser figure: EVEE disruption + RNA-seq sashimi |
| c | `figure4/fig4c_splice_nmd_headline.py` | Combined splice + NMD validation bar chart |

### Figure 5 — Clinical & population validation

| Panel | Script | Description |
|-------|--------|-------------|
| a | `figure5/fig5a_ldlr_roc.py` | LDLR severity ROC: any-FH vs presymptomatic carrier (EVEE / AlphaMissense / CADD) |
| b | `figure5/fig5b_ldlr_violin.py` | LDLR EVEE pathogenicity distribution by clinical tier |
| c | `figure5/fig5c_finngen_qq.py` | EVEE-score dose-response QQ in FinnGen R12: EVEE≥0.95 / ≥0.80 vs 5:1 AF-matched <0.80 control |
| d | `figure5/fig5d_acmg_stacked.py` | ACMG/AMP evidence points for 6 candidate FinnGen R12 ClinVar variants |

### Supplementary Figures

| Script | Description |
|--------|-------------|
| `supplement/supfig_layer_sweep.py` | Layer sweep across Evo 2-7B blocks |
| `supplement/supfig_context_window.py` | Context window sweep + gene clamping |
| `supplement/supfig_topk_vs_window.py` | Top-K divergent vs contiguous window |
| `supplement/supfig_dataset_characterization.py` | Dataset composition and pathogenic rates |
| `supplement/supfig_autointerp_ablation.py` | Interpretation quality by pathogenicity class, score distributions, per-axis line plots |
| `supplement/supfig_splice_vaf_validation.py` | VAF vs 1−PSI scatter: EVEE splice + branchpoint variant validation (n=66 observations) |
| `supplement/supfig_ra_cohort.py` | Mayo RA cohort: gene-level pathogenicity score distribution by pathway |
| (peraxis) | `figure3/fig3d_interp_quality.py` also writes `supfig_autointerp_peraxis_barchart` (per-axis breakdown) |

### Revision supplementary figures

Numbering follows the revised manuscript.

| Figure | Script | Description |
|--------|--------|-------------|
| S5 | `supplement/supfig_fig1b_auprc.py` | AUPRC companion to Figure 1b (same methods and order) |
| S6 | `supplement/supfig_fig1c_auprc.py` | AUPRC companion to Figure 1c (same methods and order) |
| S7 | `supplement/supfig_temporal_holdout.py` | Frozen-probe temporal holdout on 44,193 ClinVar SNVs added after the training release: ROC, PR, AUROC/AUPRC by consequence with 95% bootstrap CIs |
| S9 | `supplement/supfig_backbone_probes.py` | Native, mean-pooled and covariance probe AUROC by consequence for Evo 2, NTv3, AlphaGenome and GPN-Star (49,729 SNVs, 5-fold gene holdout) |
| S10 | `supplement/supfig_backbone_layers.py` | Inner-CV layer selection for the cross-model probe comparison |
| S14 | `supplement/supfig_autointerp_fixed_prompt.py` | Fixed-prompt ablation of interpretation context, GPT-6 Astra and Claude Opus 4.6 judges, 150 variants (Figure 3d keeps the original experiment) |
| S17 | `supplement/supfig_rna_validation_pangolin.py` | RNA-seq validation rates for ClinVar pathogenic splice variants selected by EVEE ≥ 0.5 or Pangolin ≥ 0.5, by mechanism and zygosity |
| S19 | `supplement/supfig_finngen_matched_qq.py` | FinnGen R12 QQ plots with controls matched on AF, AF × consequence, and AF × consequence × INFO |

Each figure has a matching `prepare/*_artifact.py` script that builds its small table from saved revision outputs on the internal cluster. These scripts read existing run outputs only; they do not retrain or rescore.

## Artifacts

Pre-computed data files in `artifacts/`, read via `polars.read_ipc()` (feather) or standard csv/json:

| File | Used by | Description |
|------|---------|-------------|
| `snv_benchmark.feather` | Fig 1b | SNV AUROC by consequence type and method |
| `deconf_benchmark.feather` | Fig 1c | Deconfounded benchmark AUROC |
| `indel_stratified.feather` | Fig 1d | Indel AUROC by consequence, size, direction |
| `conservation_benchmark.feather` | Fig 2a | AUROC by phyloP conservation tier |
| `umap_combined.feather` | Fig 2b, 2c | UMAP coordinates + pathogenicity/consequence labels |
| `dms_benchmark.feather` | Fig 2d | DMS Spearman correlations for 4 genes |
| `heads.feather` | Fig 3b | Annotation probe metadata (names, categories) |
| `token_eval.json` | Fig 3b | Per-head binary AUROC values (357 probes) |
| `mechanism_recovery.json` | Fig 3c | Per-gene 5-fold CV balanced accuracy for mechanism-class recovery (LDLR, LMNA, MYH7, TP53) |
| `context_ablation_eval.feather` | Fig 3d, supplement | LLM interpretation scores across context configs |
| `brca1_disruption_profile.feather` | Fig 4a,b | Per-1bp EVEE Δ profile for BRCA1 rs80358099 (512 rows: 256 fwd + 256 bwd positions) |
| `brca1_e22_data.json` | Fig 4a,b | Snaptron junction read counts + variant metadata for BRCA1 clinical exon 20 (legacy GENCODE-rank filename; JHOS-4, JHOS-2, A2780) |
| `splice_nmd_validation_per_variant.csv` | Fig 4c | 82 unique variant--carrier pairs: tier, gene, HGVSc, expected mechanism, CCLE carrier line, VAF, zygosity, RNA-seq readout, disruption, Validated, EVEE path |
| `ldlr_severity_per_variant.csv` | Fig 5a, 5b | LDLR clinical cohort per-variant table: tier3, EVEE/AlphaMissense/CADD scores, consequence |
| `finngen_r12_qq_pathogenicity.feather` | Fig 5c | Per-variant min(p) for FinnGen R12 QQ grouped by EVEE score (≥0.95 / ≥0.80 / 5:1 AF-matched <0.80 control); generated by `scripts/prepare/prepare_finngen_r12_qq_pathogenicity.py` |
| `finngen_acmg.feather` | Fig 5d | ACMG points for 6 candidate FinnGen R12 ClinVar variants (generated by `scripts/prepare/finngen_acmg_artifact.py`) |
| `splice_vaf_psi.feather` | supplement | 66 splice/branchpoint variant observations: VAF, 1−PSI, zygosity (from Sanger CMP + Snaptron) |
| `layer_sweep_evo2_7b.csv` | supplement | AUROC by Evo 2 transformer layer |
| `context_window_sweep.feather` | supplement | AUROC vs context window size |
| `topk_vs_window.feather` | supplement | Top-K vs contiguous window comparison |
| `dataset_characterization.feather` | supplement | Variant counts and pathogenic rates |
| `ra_cohort.feather` | supplement (RA cohort) | De-identified Mayo RA cohort: 299 rare variants (gene, EVEE pathogenicity, ClinVar candidate bin) |
| `new_methods_benchmark.feather` | Fig 1b, 1c, S5, S6 | GPN-Star M447/P243 (negated calibrated LLR) and Pangolin (splice only) AUROC/AUPRC by consequence; Fig 1b rows on the rebuilt SNV set (839,307), Fig 1c rows on the held-out split (32,437) |
| `temporal_holdout_curves.csv` | S7 | ROC and downsampled PR curve points for the temporal holdout |
| `temporal_holdout_by_consequence.csv` | S7 | n, pathogenic count, AUROC/AUPRC with 1,000-resample bootstrap CIs, overall and by consequence |
| `backbone_probe_metrics.csv` | S9 | AUROC/AUPRC with bootstrap 95% CIs per model, readout and consequence group |
| `backbone_layer_curves.csv` | S10 | Inner-CV AUROC per model, readout, layer and outer fold |
| `backbone_layer_selection.csv` | S10 (caption) | Layer and hyperparameter chosen per outer fold |
| `autointerp_fixed_prompt_ablation.csv` | S14 | Per-condition mean scores with 95% bootstrap CIs, by judge and axis |
| `autointerp_fixed_prompt_contrasts.csv` | S14 (text) | Paired per-variant condition differences with 95% bootstrap CIs, by judge and axis |
| `rna_validation_pangolin.csv` | S17 canonical overlap | EVEE and Pangolin scores and selection flags for 108 pathogenic splice variants, used to count the shared canonical variants. PSI and validation calls use the original junction assignments. |
| `rna_validation_controls.csv` | S17 bars and text | Validated and tested variant counts by splice tier and zygosity (Set 1, `anchoring-fixed`), non-carrier rates from 100 tissue-matched draws, and median-over-carriers sensitivity |
| `finngen_matched_qq_points.csv` | S19 | QQ points per matching scheme, EVEE group and arm (low-expected region thinned) |
| `finngen_matched_lambda.csv` | S19, reviewer 2.6 | λ_GC, matched-control λ (median of 100 draws) and ratio with 1 Mb block-bootstrap 95% CIs; EVEE by matching scheme and EVEE vs CADD at equal top fractions |
| `clinvar_fig1b_heldout.parquet` | Fig 1b, S5 | Per-SNV gene, consequence, label, archived full-gene mean-probe fold and held-out windowed mean-probe score |
| `clinvar_fig1c_sets.parquet` | Fig 1c, S6 | Covariance train/test split and mean-probe set membership for the deconfounded benchmark |
| `clinvar_split_summary.csv` | Fig 1b/c, S5/S6 | Gene and variant counts per fold or split, gene overlap |
| `clinvar_fig1b_mean_probe_checks.csv` | Fig 1b, S5 | Mean-pooled probe reproduction check, metrics grouped by the archived full-gene partitions, sensitivity at fixed specificity, calibration by consequence |

## Theme

`theme/theme.py` defines colors, fonts, and layout for all figures:

- **Goodfire palette**: warm orange for Evo 2, cool tones for baselines
- **Typography**: Helvetica, journal-standard sizing
- **Semantic colors**: pathogenic (orange), benign (steel blue), VUS (gray)
