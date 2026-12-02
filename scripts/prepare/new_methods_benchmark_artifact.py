#!/usr/bin/env python3
"""
GPN-Star M447/P243 and Pangolin rows for Figure 1b/1c and Supplementary Figures S5/S6.

Internal: needs the revision score tables on the cluster. Per-consequence AUROC and AUPRC
(bootstrap CIs computed but not stored) for
  - fig1b_snv: the rebuilt Fig 1b SNV set (839,307 SNVs; labeled ClinVar March 2026, genes <= 100 kb,
    >= 1 star), as plotted in the manuscript,
  - fig1c_deconf_test: the held-out split of the deconfounded benchmark (32,437 SNVs), the split
    the covariance probe was evaluated on.
GPN-Star uses the negated calibrated LLR (songlab convention). Pangolin uses max |delta| over genes
and is evaluated on splice donor and acceptor variants only.

Inputs (/mnt/data/artifacts/ryo/evee_revision):
  common/fig1_snv_set.parquet, item4_gpnstar/gpnstar_llr.parquet,
  item3_pangolin/pangolin_scores.parquet, item5_auprc/inputs/{metadata,split}_deconfounded.feather
Output: artifacts/new_methods_benchmark.feather
"""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, polars as pl
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

R = '/mnt/data/artifacts/ryo/evee_revision'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts' / 'new_methods_benchmark.feather'
DECONF = f'{R}/item5_auprc/inputs'  # metadata_deconfounded.feather, split_deconfounded.feather (manuscript-era copies)
B, SEED = int(os.environ.get('NBOOT', 1000)), 0
FINE = {'missense_variant': 'Missense', 'synonymous_variant': 'Synonymous', 'nonsense': 'Nonsense',
        'splice_donor_variant': 'Splice Donor', 'splice_acceptor_variant': 'Splice Acceptor',
        'intron_variant': 'Intronic', 'initiator_codon_variant': 'Initiator Codon',
        '5_prime_UTR_variant': "5' UTR", '3_prime_UTR_variant': "3' UTR",
        'non-coding_transcript_variant': 'Non-coding Transcript'}
MERGE = {'Splice': ('Splice Donor', 'Splice Acceptor'), 'UTR': ("5' UTR", "3' UTR")}


def auroc(y, s):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, s):
    if y.sum() == 0 or y.sum() == len(y): return np.nan
    return average_precision_score(y, s)


def boot(args):
    y, s, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty((B, 2))
    for b in range(B):
        i = rng.integers(0, len(y), len(y))
        out[b] = auroc(y[i], s[i]), auprc(y[i], s[i])
    return out


def evaluate(df, method, score_col, cats, setname):
    """df: y, consequence_fine, score. Returns rows for Overall + fine cats + merged."""
    rows, reps = [], {}
    jobs = {}
    groups = {'Overall': df} | {c: df.filter(pl.col('consequence_fine') == c) for c in cats}
    for c, g in groups.items():
        v = g.filter(pl.col(score_col).is_not_null() & pl.col(score_col).is_not_nan())
        y, s = v['y'].to_numpy().astype(np.int8), v[score_col].to_numpy().astype(np.float64)
        rows.append(dict(set=setname, method=method, consequence=c, n_total=g.height, n_pathogenic=int(g['y'].sum()),
                         n_valid=v.height, auroc=auroc(y, s) if v.height else np.nan, auprc=auprc(y, s) if v.height else np.nan))
        jobs[c] = (y, s, SEED)
    with ProcessPoolExecutor(min(16, len(jobs))) as ex:
        res = dict(zip(jobs, ex.map(boot, jobs.values())))
    for r in rows:
        bs = res[r['consequence']]
        for k, j in (('auroc', 0), ('auprc', 1)):
            r[f'{k}_lo'], r[f'{k}_hi'] = np.nanpercentile(bs[:, j], [2.5, 97.5]) if np.isfinite(bs[:, j]).any() else (np.nan, np.nan)
    byc = {r['consequence']: r for r in rows}
    for m, subs in MERGE.items():
        if not all(s in byc for s in subs): continue
        w = np.array([byc[s]['n_total'] for s in subs], float); w /= w.sum()
        r = dict(set=setname, method=method, consequence=m, n_total=sum(byc[s]['n_total'] for s in subs),
                 n_pathogenic=sum(byc[s]['n_pathogenic'] for s in subs), n_valid=sum(byc[s]['n_valid'] for s in subs))
        for k, j in (('auroc', 0), ('auprc', 1)):
            r[k] = float(sum(wi * byc[s][k] for wi, s in zip(w, subs)))
            bw = sum(wi * res[s][:, j] for wi, s in zip(w, subs))
            r[f'{k}_lo'], r[f'{k}_hi'] = np.nanpercentile(bw, [2.5, 97.5])
        rows.append(r)
    return rows


def main():
    fig1 = pl.read_parquet(os.environ.get('FIG1_SET', f'{R}/common/fig1_snv_set.parquet')).select('variant_id', 'y', 'consequence_fine')
    gs = pl.read_parquet(f'{R}/item4_gpnstar/gpnstar_llr.parquet')
    pg = pl.read_parquet(f'{R}/item3_pangolin/pangolin_scores.parquet').select('variant_id', 'pangolin_max_abs')
    # primary = calibrated LLR (songlab's published convention); raw LLR kept as a table-only check
    GS = ['GPN-Star M447', 'GPN-Star P243', 'GPN-Star M447 raw LLR', 'GPN-Star P243 raw LLR']
    gs = gs.with_columns((-pl.col('llr_cal_m447')).alias(GS[0]), (-pl.col('llr_cal_p243')).alias(GS[1]),
                         (-pl.col('llr_m447')).alias(GS[2]), (-pl.col('llr_p243')).alias(GS[3]))
    cats = list(FINE.values()) + ['Other']
    rows = []
    # rebuilt Fig 1b set
    d = fig1.join(gs.select('variant_id', *GS), on='variant_id', how='left').join(pg, on='variant_id', how='left')
    for m in GS:
        rows += evaluate(d, m, m, cats, 'fig1b_snv'); print(m, 'snv done', flush=True)
    rows += evaluate(d.filter(pl.col('consequence_fine').is_in(['Splice Donor', 'Splice Acceptor'])), 'Pangolin', 'pangolin_max_abs',
                     ['Splice Donor', 'Splice Acceptor'], 'fig1b_snv')
    # deconfounded set: labels/consequence from the manuscript's metadata (older snapshot), test split = covpool eval split
    meta = pl.read_ipc(f'{DECONF}/metadata_deconfounded.feather').select('variant_id', 'label', 'consequence')
    sp = pl.read_ipc(f'{DECONF}/split_deconfounded.feather').select('variant_id', 'split')
    dm = meta.join(sp, on='variant_id').with_columns((pl.col('label') == 'pathogenic').cast(pl.Int8).alias('y'),
                                                     pl.col('consequence').replace_strict(FINE, default='Other').alias('consequence_fine'))
    dm = dm.join(gs.select('variant_id', *GS), on='variant_id', how='left').join(pg, on='variant_id', how='left')
    for split, name in (('test', 'fig1c_deconf_test'),):
        x = dm.filter(pl.col('split') == split) if split else dm
        for m in GS:
            rows += evaluate(x, m, m, cats, name)
        rows += evaluate(x.filter(pl.col('consequence_fine').is_in(['Splice Donor', 'Splice Acceptor'])), 'Pangolin', 'pangolin_max_abs',
                         ['Splice Donor', 'Splice Acceptor'], name)
        print(name, 'done', flush=True)
    for r in rows:  # Pangolin was evaluated on splice variants only; its 'Overall' is pooled donor+acceptor
        if r['method'] == 'Pangolin' and r['consequence'] == 'Overall': r['consequence'] = 'Splice (pooled)'
    out = pl.DataFrame(rows)
    # Keep the plotted methods and the per-category rows; prepare() re-merges Splice/UTR with the figure rule.
    out = out.filter(pl.col('method').is_in(['GPN-Star M447', 'GPN-Star P243', 'Pangolin'])
                     & ~pl.col('consequence').is_in(['Splice', 'UTR', 'Splice (pooled)']))
    out = out.with_columns(pl.lit('new').alias('type')).select(
        'set', 'method', 'type', 'consequence', 'n_total', 'n_pathogenic', 'n_valid', 'auroc', 'auprc')
    out.write_ipc(OUT)
    print(f'Saved: {OUT} ({out.height} rows)')


if __name__ == '__main__':
    main()
