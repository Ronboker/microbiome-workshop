"""Step 6: log, then z-score, every feature (species and metabolites) separately in every
dataset, with all the numbers learned from the train part only.

Run from this folder (or through run_all.sh), after step 5:
    python log_zscore_per_dataset.py

Input   ../05_train_validation_test_split/output/{train,validation,test}.tsv   (step 5)
        ../03_merge_all_datasets/output/feature_table.tsv   which datasets measure each feature
Output  output/train.tsv, output/validation.tsv, output/test.tsv   same rows and columns,
                                                                   features transformed
        output/zscore_stats.tsv   Dataset, feature, type, c, mean, std, n_train  (the train
                                  numbers used, one row per dataset x measured feature)

For every dataset d and every feature f that d measures:
    c         = half the smallest non-zero value of f in d's TRAIN samples
                (so that log(0) is defined; the data has no negative values)
    y         = log(x + c)                                   natural log
    mean, std = mean and std of y over d's TRAIN samples    (std with ddof=0, as in sklearn's
                                                             StandardScaler)
    z         = (y - mean) / std     for the samples of d in train, validation and test
Back to the original values:  x = exp(z * std + mean) - c

Why log: abundances have a long right tail (most features are strongly skewed in every dataset
and both omics); without it a few validation/test values reach z of several thousands.
The same transform is used for all features, so a feature shared by several datasets means
the same thing in all of them; only its numbers (c, mean, std) are per dataset.
Validation and test are transformed with train's numbers: nothing is learned from them (no
leakage), and every dataset is scaled on its own (different measurement methods).

- A feature that d does not measure stays 0 (it was filled with 0 in step 4; it has no c, mean
  or std in d). Note: after the transform, 0 in a MEASURED feature means "the train mean", so
  the two kinds of 0 mean different things. zscore_stats.tsv tells which features d measures.
- A measured feature that is constant in d's train samples (std = 0, here: always 0 in train)
  cannot be scaled; it is set to 0 in all three parts and listed in the printout (only
  Erawijantari has such features). Its c, mean and std are left empty in zscore_stats.tsv.
- Clinical columns are not changed (Age is not normalized here).

The script checks: in train every scaled feature has mean 0 and std 1 per dataset, the
clinical columns are unchanged, and exp(z * std + mean) - c gives back the original values.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEP5 = HERE.parent / '05_train_validation_test_split' / 'output'
STEP3 = HERE.parent / '03_merge_all_datasets' / 'output'
OUT_DIR = HERE / 'output'
PARTS = ['train', 'validation', 'test']


def read_text(path):
    """A table with every cell kept as the exact text in the file."""
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


def log_zscore(parts, feats, fit='train'):
    """log + z-score every measured feature per dataset, with the numbers learned from parts[fit].
    parts  {name: table as read by read_text}, all with the same columns
    feats  feature_table.tsv of step 3, with 'datasets' already split into lists
    Returns x and z ({name: DataFrame of the feature columns, raw / transformed}),
    stats (one row per dataset x measured feature, as zscore_stats.tsv) and constant
    ([(dataset, feature)] constant in parts[fit]). Also used by step 9 (CV folds)."""
    names = list(parts)
    feature_cols = feats['column'].tolist()
    kind_of = dict(zip(feats['column'], feats['type']))

    # features as numbers (step 4 left no empty feature cell)
    x = {p: t[feature_cols].astype(float) for p, t in parts.items()}
    for p, v in x.items():
        assert (v >= 0).all().all(), f'{p}: negative values, log(x + c) would not be defined'
    z = {p: v.copy() for p, v in x.items()}

    stats, constant = [], []
    for ds in parts[fit]['Dataset'].unique():
        cols = [c for c, d in zip(feats['column'], feats['datasets']) if ds in d]
        train_rows = parts[fit]['Dataset'] == ds
        xt = x[fit].loc[train_rows, cols]
        offset = xt.where(xt > 0).min() / 2               # NaN when the feature is 0 in all of train
        logged = {p: np.log(x[p].loc[parts[p]['Dataset'] == ds, cols] + offset) for p in names}
        mean = logged[fit].mean()
        std = logged[fit].std(ddof=0)
        const = std.index[~(std > 0)].tolist()              # std 0, or NaN (no c)
        constant += [(ds, c) for c in const]
        scaled = [c for c in cols if c not in const]
        for p in names:
            rows = parts[p]['Dataset'] == ds
            z[p].loc[rows, scaled] = (logged[p][scaled] - mean[scaled]) / std[scaled]
            z[p].loc[rows, const] = 0.0
            # unmeasured features keep their 0
            assert (x[p].loc[rows, list(set(feature_cols) - set(cols))] == 0).all().all()
        keep = pd.Series(True, index=cols)
        keep[const] = False
        stats.append(pd.DataFrame({'Dataset': ds, 'feature': cols, 'type': [kind_of[c] for c in cols],
                                   'c': offset.where(keep).values, 'mean': mean.where(keep).values,
                                   'std': std.where(keep).values, 'n_train': int(train_rows.sum())}))

        # ---- checks for this dataset
        zt = z[fit].loc[train_rows, scaled]
        assert np.allclose(zt.mean(), 0, atol=1e-9) and np.allclose(zt.std(ddof=0), 1, atol=1e-9), ds
        for p in names:
            rows = parts[p]['Dataset'] == ds
            back = np.exp(z[p].loc[rows, scaled] * std[scaled] + mean[scaled]) - offset[scaled]
            orig = x[p].loc[rows, scaled]
            assert ((back - orig).abs() <= 1e-9 * (orig + offset[scaled])).all().all(), (ds, p)
    for p in names:
        assert z[p].notna().all().all() and np.isfinite(z[p].to_numpy()).all(), f'{p}: NaN/inf'
    return x, z, pd.concat(stats), constant


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts = {p: read_text(STEP5 / f'{p}.tsv') for p in PARTS}
    feats = read_text(STEP3 / 'feature_table.tsv')
    feats['datasets'] = feats['datasets'].str.split(';')
    feature_cols = feats['column'].tolist()
    clinical_cols = [c for c in parts['train'].columns if c not in set(feature_cols)]
    for t in parts.values():
        assert t.columns.tolist() == clinical_cols + feature_cols
    x, z, stats, constant = log_zscore(parts, feats, fit='train')

    for p, t in parts.items():
        out = pd.concat([t[clinical_cols], z[p]], axis=1)
        assert out[clinical_cols].equals(t[clinical_cols]) and len(out) == len(t)
        out.to_csv(OUT_DIR / f'{p}.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
    stats.to_csv(OUT_DIR / 'zscore_stats.tsv', sep='\t', index=False)

    print('samples per part:', {p: len(t) for p, t in parts.items()})
    print('dataset x feature pairs scaled:', len(stats) - len(constant))
    print(f'constant in train (std = 0), set to 0 in all parts: {len(constant)}')
    for ds, c in constant:
        nonzero = {p: int((x[p].loc[parts[p]['Dataset'] == ds, c] != 0).sum()) for p in PARTS}
        print(f'  {ds}  {c}  (non-zero samples: {nonzero})')
    for p in PARTS:
        zz = pd.concat([z[p].loc[parts[p]['Dataset'] == ds,
                                 [c for c, d in zip(feats['column'], feats['datasets']) if ds in d]].stack()
                        for ds in parts[p]['Dataset'].unique()])
        print(f'{p}: measured cells mean {zz.mean():.3f}, std {zz.std(ddof=0):.3f}, max |z| {zz.abs().max():.1f}, '
              f'|z| > 5 in {int((zz.abs() > 5).sum())}, |z| > 10 in {int((zz.abs() > 10).sum())} of {len(zz)} cells')


if __name__ == '__main__':
    main()
