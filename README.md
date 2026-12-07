# EVEE manuscript figures and probe inference

Code and figure data for [Interpretable variant effect prediction from genomic foundation model representations](https://www.biorxiv.org/content/10.64898/2026.04.10.717844). Explore individual ClinVar variants in the [EVEE web app](https://evee.goodfire.ai/) or download the [prediction dataset from Zenodo](https://doi.org/10.5281/zenodo.19701997).

## Quick start

The [figure scripts](#figures) and [CPU inference notebook](#covariance-probe-demo) use inputs included in this repository. From the repository root, install the locked dependencies with [uv](https://docs.astral.sh/uv/) and generate the main and supplementary panels listed below. The scripts write PNG and PDF files to [figures/](figures/).

```bash
uv sync --locked
uv run evee-ms figures
```

To generate a single panel, run its script directly. For example, to generate the Figure 1b SNV heatmap, run `uv run python scripts/figure1/fig1b_snv_heatmap.py`.

### Covariance probe demo

The [inference notebook](notebooks/demo_probe_inference.ipynb) applies the [covariance probe weights](artifacts/samples/probe.safetensors) to [pre-extracted Evo 2 activations](artifacts/samples/) for eight ClinVar variants. After installing the dependencies above, open the notebook and select **Run All Cells**.

```bash
uv run jupyter lab notebooks/demo_probe_inference.ipynb
```

Section 4 reports a pathogenicity probability and predicted class for each example. The final cell prints `Accuracy: 8/8 (100%)` for these eight variants. For your own variants, prepare Evo 2 layer-27 activations as described in Methods, follow the tensor layout in section 2 of the notebook and pass the stacked tensors to `probe.predict` as in section 4.

For the mathematical motivation behind the asymmetric cross-moment, the coupled Newton-Schulz transform, and the 17-architecture pooling ablation, see [docs/probe_ablations.md](docs/probe_ablations.md).

The project requires Python 3.12 or later. On an Apple silicon CPU running macOS 26.6.2 with Python 3.12.8 and uv 0.13.12, installing the [locked dependencies](uv.lock) with an empty cache took 23 seconds and running the notebook took about 10 seconds.

## Data availability

The [Zenodo archive](https://doi.org/10.5281/zenodo.19701997) provides an Evo 2 pathogenicity score and approximately 4,900 probe outputs for each of 4.25 million ClinVar variants. It contains five chromosome-balanced Parquet files (6.8–7.3 GB each) and a manifest. Polars can read the five files as one table.

```python
import polars as pl

df = pl.scan_parquet("clean_shard_*.parquet")
```

The [EVEE MCP server](https://github.com/goodfire-ai/evee-mcp) provides programmatic access to variant predictions, disruption profiles and interpretations.

## Licensing

- **Code.** The original EVEE code in [src/](src/), [scripts/](scripts/), [theme/](theme/) and the [inference notebook](notebooks/demo_probe_inference.ipynb) is available under the [MIT License](LICENSE), which permits commercial reuse.
- **Trained weights.** The [EVEE pathogenicity probe weights](artifacts/samples/probe.safetensors) are available under [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt). For permission to use these weights commercially, [contact Nicholas Wang](mailto:nick.wang@goodfire.ai).
- **Data.** The [Zenodo prediction dataset](https://zenodo.org/records/19701997) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Other data, figures and third-party components are subject to their respective terms.

## Reproducing the analyses

The figure scripts read the [bundled data tables](#artifacts) directly. Bulk embedding extraction and probe training used internal infrastructure. The optional `uv run evee-ms prepare` command runs [selected preparation scripts](scripts/prepare/) that require internal dependencies and source data.

## Figure 1 benchmark protocol

1. **Inputs and preprocessing.** Use ClinVar release 2026-03-21 on GRCh38 and GENCODE v49. Exclude multiallelic, MNV and unannotated entries, and validate gene boundaries and reference alleles. The pathogenicity benchmarks use P/LP versus B/LB variants with at least one review star in genes no longer than 100 kb. The deconfounded subset reduces label imbalance within consequence types while accounting for their prevalence, with variants selected round-robin over genes. Methods ("Clinical variant datasets") and Supplementary Figure S8 describe the sampling and composition.
2. **Representations.** Extract Evo 2-7B layer-27 embeddings in both sequence directions using the 65-kb context described in Methods. Retain the 256 positions per direction with greatest reference–alternate cosine divergence and form alternate-minus-reference features. For indels, align the sequences and discard unmatched positions before comparison.
3. **Training and held-out predictions.** For Figure 1b, both probes used five-fold gene-holdout cross-validation. Each fold trained on four partitions and predicted only the fifth, excluding the evaluated genes from that model's training. The 80/20 split describes each fold of this five-fold procedure. Covariance-probe hyperparameters were fixed without hyperparameter-based model selection. Mean-pooled features were standardized on the training fold, with logistic-regression regularization selected by inner five-fold cross-validation. Methods ("Covariance probe", Training) gives the training settings.
4. **Evaluation and figures.** Held-out predictions were evaluated by variant consequence for the SNV and deconfounded benchmarks. Figure 1d evaluates zero-shot transfer of the SNV-trained covariance probe to indels. The figure scripts read the resulting benchmark summaries listed below. Comparator scoring procedures are described in Methods ("Baseline methods").

### Train/test assignments and held-out predictions

The [export script](scripts/prepare/clinvar_benchmark_splits_artifact.py) collects the following tables from the original benchmark runs.

| File | Figures | Contents |
|------|---------|----------|
| [clinvar_fig1b_heldout.parquet](artifacts/clinvar_fig1b_heldout.parquet) | 1b, S5 | Gene, consequence, label, archived full-gene mean-probe fold (0–4) and held-out windowed mean-probe score for 833,970 SNVs. These scores reproduce each mean-pooled AUROC and AUPRC in the two figures (maximum difference 10⁻¹⁶). |
| [clinvar_fig1c_sets.parquet](artifacts/clinvar_fig1c_sets.parquet) | 1c, S6 | Covariance train/test assignment and mean-pooled evaluation-set membership for 171,924 distinct SNVs. Of the 32,437 covariance test variants, 29,926 are also in the mean-pooled evaluation set. |
| [clinvar_split_summary.csv](artifacts/clinvar_split_summary.csv) | 1b, 1c, S5, S6 | Training and test gene and variant counts for each archived partition, with gene overlap. |
| [clinvar_fig1b_mean_probe_checks.csv](artifacts/clinvar_fig1b_mean_probe_checks.csv) | 1b, S5 | Mean-pooled AUROC and AUPRC checks, metrics grouped by the archived full-gene partitions, sensitivity at 90%, 95% and 99% specificity, and calibration by consequence (mean prediction, observed rate, Brier score and 10-bin ECE). |

- **Figure 1b folds.** `full_gene_mean_fold` records the fold from the full-gene mean-pooled run. The `evo2_mean_probe` scores come from the windowed mean-pooled run plotted in Figure 1b. The original runs used `GroupKFold(n_splits=5)` on the same gene list. The ordering of equal-sized gene groups can vary with the sorting environment. A reconstruction matched the archived assignments for 60% of SNVs. Fold-level counts and metrics in these tables use the archived full-gene partitions.
- **Figure 1b “Other” row.** Both probes covered the same 833,970 SNVs. The covariance “Other” cell (390 SNVs, 140 pathogenic) covers stop-lost and genic-upstream variants. The mean-pooled and baseline “Other” cells (3,498 SNVs, 260 pathogenic) also include 3,050 SNVs without a consequence annotation and 58 genic-downstream SNVs. The other consequence cells have identical counts for the two probes.
- **Figure 1c cohorts.** The covariance probe was trained on 139,113 SNVs and evaluated on a gene-disjoint test split of 32,437 SNVs. The mean-pooled probe and scalar baselines were evaluated on 158,616 SNVs, using five-fold gene holdout for the mean-pooled probe. GPN-Star and Pangolin used the 32,437-SNV covariance test split.
- **Available predictions.** Variant-level held-out scores are available for the Figure 1b mean-pooled probe. The archive contains aggregate metrics for the Figure 1b covariance probe (AUROC 0.99684) and both Figure 1c probes. The Figure 1c mean-probe set is documented at the cohort level.

## Figures

### Figure 1 — Pathogenicity classification

| Panel | Script | Description |
|-------|--------|-------------|
| b | [fig1b_snv_heatmap.py](scripts/figure1/fig1b_snv_heatmap.py) | ClinVar SNV AUROC heatmap by consequence type, including GPN-Star M447/P243 and Pangolin |
| c | [fig1c_deconf_heatmap.py](scripts/figure1/fig1c_deconf_heatmap.py) | Deconfounded ClinVar benchmark AUROC heatmap, including GPN-Star M447/P243 and Pangolin. Merged splice and UTR cells are sample-size-weighted averages of their subcategories |
| d | [fig1d_indel_heatmap.py](scripts/figure1/fig1d_indel_heatmap.py) | Indel AUROC by consequence and insertion or deletion, including zero-shot transfer of the SNV-trained covariance probe |

### Figure 2 — Representations & transfer

| Panel | Script | Description |
|-------|--------|-------------|
| a | [fig2a_conservation_lineplot.py](scripts/figure2/fig2a_conservation_lineplot.py) | AUROC by phyloP100way conservation tier |
| b | [fig2b_umap_pathogenicity.py](scripts/figure2/fig2b_umap_pathogenicity.py) | UMAP colored by pathogenicity label |
| c | [fig2c_umap_consequence.py](scripts/figure2/fig2c_umap_consequence.py) | UMAP colored by VEP consequence type |
| d | [fig2d_dms_spearman.py](scripts/figure2/fig2d_dms_spearman.py) | DMS Spearman correlation (BRCA1, BRCA2, TP53, LDLR) |

### Figure 3 — Mechanism decoding

| Panel | Script | Description |
|-------|--------|-------------|
| b | [fig3b_probe_auroc_boxplot.py](scripts/figure3/fig3b_probe_auroc_boxplot.py) | Annotation probe AUROC by category |
| c | [fig3c_mechanism_recovery.py](scripts/figure3/fig3c_mechanism_recovery.py) | Within-gene mechanism-class recovery across four genes (5-fold CV balanced accuracy) |
| d | [fig3d_interp_quality.py](scripts/figure3/fig3d_interp_quality.py) | Composite interpretation-quality score by input condition |

### Figure 4 — RNA-seq validation

| Panel | Script | Description |
|-------|--------|-------------|
| a,b | [fig4ab_brca1_rna.py](scripts/figure4/fig4ab_brca1_rna.py) | BRCA1 rs80358099 / JHOS-4 browser figure: EVEE disruption + RNA-seq sashimi |
| c | [fig4c_splice_nmd_headline.py](scripts/figure4/fig4c_splice_nmd_headline.py) | Combined splice + NMD validation bar chart |

### Figure 5 — Clinical & population validation

| Panel | Script | Description |
|-------|--------|-------------|
| a | [fig5a_ldlr_roc.py](scripts/figure5/fig5a_ldlr_roc.py) | ROC curves for variant-level LDLR clinical severity, comparing the clinical or suspected familial hypercholesterolemia categories with the presymptomatic category |
| b | [fig5b_ldlr_violin.py](scripts/figure5/fig5b_ldlr_violin.py) | LDLR EVEE pathogenicity distribution by clinical tier |
| c | [fig5c_finngen_qq.py](scripts/figure5/fig5c_finngen_qq.py) | FinnGen R12 QQ plots by EVEE score (≥0.95 and ≥0.80), with 5:1 allele-frequency-matched controls scoring <0.80 |
| d | [fig5d_acmg_stacked.py](scripts/figure5/fig5d_acmg_stacked.py) | ACMG/AMP evidence points for 6 candidate FinnGen R12 ClinVar variants |

### Supplementary figures

| Figure | Script | Description |
|--------|--------|-------------|
| S1 | [supfig_layer_sweep.py](scripts/supplement/supfig_layer_sweep.py) | Layer sweep across Evo 2-7B blocks |
| S2 | [supfig_context_window.py](scripts/supplement/supfig_context_window.py) | Context window size and restriction to gene boundaries |
| S3 | [supfig_topk_vs_window.py](scripts/supplement/supfig_topk_vs_window.py) | Top-K divergent positions versus a contiguous window |
| S5 | [supfig_fig1b_auprc.py](scripts/supplement/supfig_fig1b_auprc.py) | AUPRC companion to Figure 1b |
| S6 | [supfig_fig1c_auprc.py](scripts/supplement/supfig_fig1c_auprc.py) | AUPRC companion to Figure 1c |
| S7 | [supfig_temporal_holdout.py](scripts/supplement/supfig_temporal_holdout.py) | Frozen-probe temporal holdout on 44,193 ClinVar SNVs added after the training release. ROC and precision–recall curves, AUROC and AUPRC by consequence with 95% bootstrap confidence intervals |
| S8 | [supfig_dataset_characterization.py](scripts/supplement/supfig_dataset_characterization.py) | Dataset composition and pathogenic rates |
| S9 | [supfig_backbone_probes.py](scripts/supplement/supfig_backbone_probes.py) | Native, mean-pooled and covariance probe AUROC by consequence for Evo 2, NTv3, AlphaGenome and GPN-Star (49,729 SNVs, five-fold gene holdout) |
| S10 | [supfig_backbone_layers.py](scripts/supplement/supfig_backbone_layers.py) | Layer selection by inner cross-validation for the cross-model probe comparison |
| S11, S12 | [supfig_autointerp_ablation.py](scripts/supplement/supfig_autointerp_ablation.py) | Interpretation quality by pathogenicity class and score distributions |
| S13 | [fig3d_interp_quality.py](scripts/figure3/fig3d_interp_quality.py) | Interpretation quality by scoring axis for the Figure 3d experiment |
| S14 | [supfig_autointerp_fixed_prompt.py](scripts/supplement/supfig_autointerp_fixed_prompt.py) | Fixed-prompt comparison of interpretation inputs, scored by GPT-6 Astra and Claude Opus 4.6 for 150 variants |
| S17 | [supfig_rna_validation_pangolin.py](scripts/supplement/supfig_rna_validation_pangolin.py) | RNA-seq validation rates for ClinVar pathogenic splice variants selected by EVEE ≥ 0.5 or Pangolin ≥ 0.5, by mechanism and zygosity |
| S18 | [supfig_ra_cohort.py](scripts/supplement/supfig_ra_cohort.py) | Mayo rheumatoid arthritis cohort, with gene-level pathogenicity scores grouped by pathway |
| S19 | [supfig_finngen_matched_qq.py](scripts/supplement/supfig_finngen_matched_qq.py) | FinnGen R12 QQ plots with controls matched on allele frequency, consequence and imputation quality in successive analyses |

The [splice validation diagnostic](scripts/supplement/supfig_splice_vaf_validation.py) also plots variant allele fraction against 1−PSI for 66 splice and branchpoint observations.

## Artifacts

The [artifacts directory](artifacts/) contains the figure inputs listed below and the [ClinVar split and prediction tables](#traintest-assignments-and-held-out-predictions). Use `polars.read_ipc()` for Feather files and `polars.read_parquet()` for Parquet files.

| File | Used by | Description |
|------|---------|-------------|
| [snv_benchmark.feather](artifacts/snv_benchmark.feather) | Fig 1b | SNV AUROC by consequence type and method |
| [deconf_benchmark.feather](artifacts/deconf_benchmark.feather) | Fig 1c | Deconfounded benchmark AUROC |
| [indel_stratified.feather](artifacts/indel_stratified.feather) | Fig 1d | Indel AUROC by consequence, size, direction |
| [conservation_benchmark.feather](artifacts/conservation_benchmark.feather) | Fig 2a | AUROC by phyloP conservation tier |
| [umap_combined.feather](artifacts/umap_combined.feather) | Fig 2b, 2c | UMAP coordinates + pathogenicity/consequence labels |
| [dms_benchmark.feather](artifacts/dms_benchmark.feather) | Fig 2d | DMS Spearman correlations for 4 genes |
| [heads.feather](artifacts/heads.feather) | Fig 3b | Annotation probe metadata (names, categories) |
| [token_eval.json](artifacts/token_eval.json) | Fig 3b | Evaluation results for 357 annotation heads, including AUROC for 236 binary heads and metrics for 121 categorical heads |
| [mechanism_recovery.json](artifacts/mechanism_recovery.json) | Fig 3c | Per-gene 5-fold CV balanced accuracy for mechanism-class recovery (LDLR, LMNA, MYH7, TP53) |
| [context_ablation_eval.feather](artifacts/context_ablation_eval.feather) | Fig 3d, supplement | LLM interpretation scores across context configs |
| [brca1_disruption_profile.feather](artifacts/brca1_disruption_profile.feather) | Fig 4a,b | Per-1bp EVEE Δ profile for BRCA1 rs80358099 (512 rows: 256 fwd + 256 bwd positions) |
| [brca1_e22_data.json](artifacts/brca1_e22_data.json) | Fig 4a,b | JHOS-4 junction read counts, disruption features and variant metadata for BRCA1 clinical exon 20 |
| [splice_nmd_validation_per_variant.csv](artifacts/splice_nmd_validation_per_variant.csv) | Fig 4c | 82 unique variant–carrier pairs: tier, gene, HGVSc, expected mechanism, CCLE carrier line, VAF, zygosity, RNA-seq readout, disruption, Validated, EVEE path |
| [ldlr_severity_per_variant.csv](artifacts/ldlr_severity_per_variant.csv) | Fig 5a, 5b | LDLR clinical cohort per-variant table: tier3, EVEE/AlphaMissense/CADD scores, consequence |
| [finngen_r12_qq_pathogenicity.feather](artifacts/finngen_r12_qq_pathogenicity.feather) | Fig 5c | Per-variant min(p) for FinnGen R12 QQ grouped by EVEE score (≥0.95 / ≥0.80 / 5:1 AF-matched <0.80 control); generated by [prepare_finngen_r12_qq_pathogenicity.py](scripts/prepare/prepare_finngen_r12_qq_pathogenicity.py) |
| [finngen_acmg.feather](artifacts/finngen_acmg.feather) | Fig 5d | ACMG points for 6 candidate FinnGen R12 ClinVar variants (generated by [finngen_acmg_artifact.py](scripts/prepare/finngen_acmg_artifact.py)) |
| [splice_vaf_psi.feather](artifacts/splice_vaf_psi.feather) | Splice validation diagnostic | 66 splice/branchpoint variant observations: VAF, 1−PSI, zygosity (from Sanger CMP + Snaptron) |
| [layer_sweep_evo2_7b.csv](artifacts/layer_sweep_evo2_7b.csv) | supplement | AUROC by Evo 2-7B layer |
| [context_window_sweep.feather](artifacts/context_window_sweep.feather) | supplement | AUROC vs context window size |
| [topk_vs_window.feather](artifacts/topk_vs_window.feather) | supplement | Top-K vs contiguous window comparison |
| [dataset_characterization.feather](artifacts/dataset_characterization.feather) | supplement | Variant counts and pathogenic rates |
| [ra_cohort.feather](artifacts/ra_cohort.feather) | supplement (RA cohort) | De-identified Mayo RA cohort: 299 rare variants (gene, EVEE pathogenicity, ClinVar candidate bin) |
| [new_methods_benchmark.feather](artifacts/new_methods_benchmark.feather) | Fig 1b, 1c, S5, S6 | GPN-Star M447/P243 (negated calibrated LLR) and Pangolin (splice only) AUROC/AUPRC by consequence. Figure 1b uses the rebuilt SNV set (839,307) and Figure 1c uses the held-out split (32,437) |
| [temporal_holdout_curves.csv](artifacts/temporal_holdout_curves.csv) | S7 | ROC and downsampled PR curve points for the temporal holdout |
| [temporal_holdout_by_consequence.csv](artifacts/temporal_holdout_by_consequence.csv) | S7 | n, pathogenic count, AUROC/AUPRC with 1,000-resample bootstrap CIs, overall and by consequence |
| [backbone_probe_metrics.csv](artifacts/backbone_probe_metrics.csv) | S9 | AUROC/AUPRC with bootstrap 95% CIs per model, readout and consequence group |
| [backbone_layer_curves.csv](artifacts/backbone_layer_curves.csv) | S10 | Inner-CV AUROC per model, readout, layer and outer fold |
| [backbone_layer_selection.csv](artifacts/backbone_layer_selection.csv) | S10 (caption) | Layer and hyperparameter chosen per outer fold |
| [autointerp_fixed_prompt_ablation.csv](artifacts/autointerp_fixed_prompt_ablation.csv) | S14 | Per-condition mean scores with 95% bootstrap CIs, by judge and axis |
| [autointerp_fixed_prompt_contrasts.csv](artifacts/autointerp_fixed_prompt_contrasts.csv) | S14 (text) | Paired per-variant condition differences with 95% bootstrap CIs, by judge and axis |
| [rna_validation_pangolin.csv](artifacts/rna_validation_pangolin.csv) | S17 canonical overlap | EVEE and Pangolin scores and selection flags for 108 pathogenic splice variants, used to count the shared canonical variants. PSI and validation calls use the original junction assignments. |
| [rna_validation_controls.csv](artifacts/rna_validation_controls.csv) | S17 bars and text | Validated and tested variant counts by splice tier and zygosity, non-carrier rates from 100 tissue-matched draws, and median-over-carriers sensitivity |
| [finngen_matched_qq_points.csv](artifacts/finngen_matched_qq_points.csv) | S19 | QQ points per matching scheme, EVEE group and arm (low-expected region thinned) |
| [finngen_matched_lambda.csv](artifacts/finngen_matched_lambda.csv) | S19 | λ_GC, matched-control λ (median of 100 draws) and ratio with 1 Mb block-bootstrap 95% CIs for each EVEE matching scheme and for EVEE and CADD at equal top fractions |

## Theme

The [shared Matplotlib theme](theme/theme.py) defines the figure fonts, layout and colors. Orange denotes pathogenic variants, steel blue denotes benign variants and gray denotes variants of uncertain significance.
