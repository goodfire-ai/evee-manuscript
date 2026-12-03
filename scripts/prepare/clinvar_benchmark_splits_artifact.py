#!/usr/bin/env python3
"""
Train/test assignments and held-out predictions behind Figure 1b/1c and Supplementary Figures S5/S6
(Reviewer 2, ClinVar benchmark questions).

Internal: reads saved phase 13 outputs on the cluster. No model is retrained.

Figure 1b / S5 (833,970 SNVs). Every phase 13 probe called sklearn GroupKFold(n_splits=5) over gene_name
on the same gene list. The only saved fold index is the one written with the full-gene mean probe
(fullgene_mean_predictions.npz), and it is published here. GroupKFold breaks ties between equal-sized
genes with numpy's unstable argsort, so a rebuild on another numpy build gives different folds (60% of
SNVs agree on this cluster). The probes share these folds only if they ran in the same environment;
the saved files cannot prove that for the w64 mean and covariance probes.

Figure 1c / S6. The two probes were evaluated on different sets.
  - Covariance probe: one gene-level train/test split of the 171,550-SNV deconfounded table
    (split_deconfounded.feather); AUROC on the 32,437 test SNVs.
  - Mean-pooled probe and the scalar baselines: 5-fold gene-holdout CV on the 158,616-SNV deconf-v3
    subset of the phase 13 set. Set membership is published. Its fold index was not saved.

Saved per-variant held-out predictions exist only for the Fig 1b mean-pooled probe (w64 bidir window
mean, AUROC 0.9904). The Fig 1b covariance predictions (AUROC 0.99684) and both Fig 1c probes'
predictions are not in the saved outputs.

Inputs (/mnt/data/artifacts/ryo/evee_revision):
  fig1_exact/phase13/{metadata.pt, w64_probe_predictions.npy, fullgene_mean_predictions.npz,
  fullgene_mean_deconfv3_predictions.npz}, fig1_exact/split_deconf/split_deconfounded.feather,
  item5_auprc/inputs/metadata_deconfounded.feather
Outputs (artifacts/):
  clinvar_fig1b_heldout.parquet              variant_id, gene_name, consequence, consequence_group, label, full_gene_mean_fold,
                                             evo2_mean_probe (held-out score)
  clinvar_fig1c_sets.parquet                 union of both Fig 1c sets: covariance split, mean-probe set membership
  clinvar_split_summary.csv                  gene and variant counts per fold or split, gene overlap
  clinvar_fig1b_mean_probe_checks.csv        reproduction check, metrics grouped by the archived full-gene partitions, sensitivity at fixed
                                             specificity, calibration by consequence
"""
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

R = Path('/mnt/data/artifacts/ryo/evee_revision')
P13 = R / 'fig1_exact' / 'phase13'
ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts'

# phase13/04_benchmark.py consequence groups
GROUPS = {'missense_variant': 'Missense', 'synonymous_variant': 'Synonymous', 'nonsense': 'Nonsense',
          'stop_gained': 'Nonsense', 'splice_donor_variant': 'Splice Donor',
          'splice_acceptor_variant': 'Splice Acceptor', 'intron_variant': 'Intronic',
          'initiator_codon_variant': 'Initiator Codon', '5_prime_UTR_variant': "5' UTR",
          '3_prime_UTR_variant': "3' UTR", 'non-coding_transcript_variant': 'Non-coding Transcript'}
SPECS = (0.90, 0.95, 0.99)


def sens_at_spec(y, s, spec):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= 1 - spec].max())


def split_summary(df: pl.DataFrame, figure: str, col: str) -> list[dict]:
    rows = []
    for k in sorted(df[col].drop_nulls().unique().to_list()):
        te, tr = df.filter(pl.col(col) == k), df.filter(pl.col(col).is_not_null() & (pl.col(col) != k))
        g_te, g_tr = set(te['gene_name']), set(tr['gene_name'])
        rows.append(dict(figure=figure, partition=f'{col}={k}', test_variants=te.height,
                         test_pathogenic=int(te['label'].sum()), test_genes=len(g_te),
                         train_variants=tr.height, train_genes=len(g_tr), gene_overlap=len(g_te & g_tr)))
    return rows


def main():
    md = torch.load(P13 / 'metadata.pt', weights_only=False)
    b = pl.DataFrame(dict(variant_id=list(md['variant_ids']), gene_name=list(md['gene_name']),
                          consequence=[None if c is None or c != c else c for c in md['consequence']],
                          label=np.asarray(md['y']).astype(np.int8)))
    b = b.with_columns(pl.col('consequence').replace_strict(GROUPS, default='Other').alias('consequence_group'))
    # fold index saved by phase13/12_fullgene_mean_probe.py
    z = np.load(P13 / 'fullgene_mean_predictions.npz')
    saved = pl.DataFrame(dict(variant_id=z['variant_ids'], fold=z['fold_idx'].astype(np.int8), y_saved=z['y_true']))
    n = b.height
    b = b.join(saved, on='variant_id', how='left', maintain_order='left')
    assert b.height == n and b['fold'].null_count() == 0 and (b['label'] == b['y_saved']).all()
    b = b.drop('y_saved')

    b = b.with_columns(score=pl.Series(np.load(P13 / 'w64_probe_predictions.npy')))
    b.select('variant_id', 'gene_name', 'consequence', 'consequence_group', 'label', pl.col('fold').alias('full_gene_mean_fold'),
             pl.col('score').alias('evo2_mean_probe')) \
     .write_parquet(ART / 'clinvar_fig1b_heldout.parquet', compression='zstd')

    # Fig 1c: covariance split (171,550) and mean-probe CV set (158,616)
    sp = pl.read_ipc(R / 'fig1_exact' / 'split_deconf' / 'split_deconfounded.feather')
    meta = pl.read_ipc(R / 'item5_auprc' / 'inputs' / 'metadata_deconfounded.feather').select('variant_id', 'label')
    cov = sp.join(meta, on='variant_id', how='left').select(
        'variant_id', 'gene_name', 'consequence', (pl.col('label') == 'pathogenic').cast(pl.Int8).alias('label'),
        pl.col('split').alias('covariance_split'))
    assert (cov['label'] == sp['pathogenic'].cast(pl.Int8)).all()
    z = np.load(P13 / 'fullgene_mean_deconfv3_predictions.npz')
    mean = pl.DataFrame(dict(variant_id=z['variant_ids'], label=z['y_true'].astype(np.int8))) \
        .join(b.select('variant_id', 'gene_name', 'consequence'), on='variant_id', how='left')
    assert mean['gene_name'].null_count() == 0
    mean = mean.with_columns(pl.lit(True).alias('in_mean_probe_set'))
    c = cov.join(mean, on='variant_id', how='full', coalesce=True, suffix='_m')
    lab_ok = c.filter(pl.col('label').is_not_null() & pl.col('label_m').is_not_null())
    assert (lab_ok['label'] == lab_ok['label_m']).all(), 'labels disagree between the two Fig 1c sets'
    c = c.with_columns(pl.coalesce('label', 'label_m').alias('label'), pl.coalesce('gene_name', 'gene_name_m').alias('gene_name'),
                       pl.coalesce('consequence', 'consequence_m').alias('consequence'))
    c = c.with_columns(pl.col('in_mean_probe_set').fill_null(False)).select('variant_id', 'gene_name', 'consequence', 'label', 'covariance_split', 'in_mean_probe_set').sort('variant_id')
    c.write_parquet(ART / 'clinvar_fig1c_sets.parquet', compression='zstd')

    rows = split_summary(b, 'Fig 1b / S5 (full-gene mean-probe partitions, 833,970)', 'fold')
    rows += split_summary(c.filter(pl.col('covariance_split').is_not_null()).with_columns(
        (pl.col('covariance_split') == 'test').cast(pl.Int8).alias('cov_test')), 'Fig 1c / S6 covariance probe (171,550)', 'cov_test')[1:]
    m = c.filter('in_mean_probe_set')
    rows.append(dict(figure='Fig 1c / S6 mean probe and baselines (158,616)', partition='5-fold gene CV (fold index not saved)',
                     test_variants=m.height, test_pathogenic=int(m['label'].sum()), test_genes=m['gene_name'].n_unique(),
                     train_variants=None, train_genes=None, gene_overlap=None))
    overlap = c.filter((pl.col('covariance_split') == 'test') & pl.col('in_mean_probe_set'))
    rows.append(dict(figure='Fig 1c overlap', partition='covariance test SNVs in mean-probe set',
                     test_variants=overlap.height,
                     test_pathogenic=None, test_genes=overlap['gene_name'].n_unique(), train_variants=None, train_genes=None,
                     gene_overlap=None))
    pl.DataFrame(rows).write_csv(ART / 'clinvar_split_summary.csv')

    # checks on the saved Fig 1b mean-probe predictions
    out = []
    bench = pl.read_ipc(ART / 'snv_benchmark.feather').filter(pl.col('method') == 'Evo2 probe')
    for g in ['Overall'] + sorted(b['consequence_group'].unique().to_list()):
        x = b if g == 'Overall' else b.filter(pl.col('consequence_group') == g)
        y, s = x['label'].to_numpy(), x['score'].to_numpy()
        pub = bench.filter(pl.col('consequence') == g)
        base = dict(consequence=g, fold='all', n=x.height, n_pathogenic=int(y.sum()))
        out.append(base | dict(analysis='reproduce Fig 1b', metric='auroc', value=roc_auc_score(y, s),
                               published=pub['auroc'][0]))
        out.append(base | dict(analysis='reproduce Fig 1b', metric='auprc', value=average_precision_score(y, s),
                               published=pub['auprc'][0]))
        if 0 < y.sum() < len(y) and min(y.sum(), len(y) - y.sum()) >= 20:
            for sp_ in SPECS:
                out.append(base | dict(analysis='sensitivity at fixed specificity', metric=f'sensitivity_at_spec_{sp_:.2f}',
                                       value=sens_at_spec(y, s, sp_), published=None))
        bins = np.minimum((s * 10).astype(int), 9)
        ece = sum(abs(s[bins == k].mean() - y[bins == k].mean()) * (bins == k).sum() for k in range(10) if (bins == k).any()) / len(y)
        for m, v in (('mean_predicted', s.mean()), ('observed_rate', y.mean()), ('brier', np.mean((s - y) ** 2)), ('ece_10bin', ece)):
            out.append(base | dict(analysis='calibration', metric=m, value=float(v), published=None))
    for k in range(5):
        x = b.filter(pl.col('fold') == k)
        y, s = x['label'].to_numpy(), x['score'].to_numpy()
        base = dict(consequence='Overall', fold=str(k), n=x.height, n_pathogenic=int(y.sum()), published=None)
        out.append(base | dict(analysis='by archived full-gene partition', metric='auroc', value=roc_auc_score(y, s)))
        out.append(base | dict(analysis='by archived full-gene partition', metric='auprc', value=average_precision_score(y, s)))
    o = pl.DataFrame(out).select('analysis', 'consequence', 'fold', 'n', 'n_pathogenic', 'metric', 'value', 'published')
    o.write_csv(ART / 'clinvar_fig1b_mean_probe_checks.csv')
    rep = o.filter(pl.col('analysis') == 'reproduce Fig 1b')
    print('max |reproduced - published|:', (rep['value'] - rep['published']).abs().max())
    pl.Config.set_tbl_rows(200); pl.Config.set_tbl_width_chars(220)
    print(pl.read_csv(ART / 'clinvar_split_summary.csv'))
    print(o.filter(pl.col('analysis') != 'reproduce Fig 1b'))


if __name__ == '__main__':
    main()
