"""Step 9: the cross-validation folds for GRAPE (5-fold, by subject), one graph per fold.

Run from this folder (or through run_all.sh), after step 8:
    python cv_folds.py

Input   ../05_train_validation_test_split/output/{train,validation}.tsv  together = the CV pool
                                          (882 samples). The test part is NOT used here.
        ../05_train_validation_test_split/output/split_assignment.tsv   (only to check that no
                                          test sample got into the pool)
        ../03_merge_all_datasets/output/feature_table.tsv               which datasets measure
                                          each feature
Output  output/fold_assignment.tsv   Dataset, Sample, Subject, Study.Group, fold (the fold in which
                                     the sample is validation), role_fold0..4 (fit / inner /
                                     validation in each fold)
        output/fold{k}/graph.npz     the graph of fold k (k = 0..4), the format of step 8:
            x            [N x F]   float32  patients all ones, features one-hot
            edge_index   [2 x 2E]  int64    both directions
            edge_attr    [2E x 1]  float32  the z values (log + z-score learned on 'fit' only)
            edge_omic    [E]       int8     0 = species, 1 = metabolite
            edge_split   [E]       int8     0 = fit (train) edge, 1 = validation, 3 = inner
                                            (early-stopping set); validation and inner patients
                                            have ALL their edges here: which omic is hidden is
                                            chosen only when the model is evaluated
            patient_role [n_pat]   int8     0 fit, 1 validation, 3 inner
            val_hide_mixed [n_pat] int8     for validation patients: the omic hidden in the
                                            'mixed' scenario (0 species, 1 metabolites; half/half
                                            per dataset, per subject, as in step 8); -1 otherwise
            n_patients, n_features, fold
        output/fold{k}/nodes.tsv          node_index, type, name, Dataset, Subject, role
        output/fold{k}/zscore_stats.tsv   the log + z-score numbers of fold k (as step 6)

How the folds are made (as GRAPE's 5 trials: fold k is trial k)
- The pool = train + validation of step 5. The test part stays out of all of this.
- 5 folds by SUBJECT (all the visits of a subject in the same fold), separately in every
  Dataset x Study.Group, with split_subjects of step 5 (largest subject first, to the fold furthest
  below its target; the order of the folds is shuffled in every group so that no fold always
  gets the largest subject). SEED = 42.
- In fold k: validation = the samples of fold k. The other 4 folds are split again by subject
  (same function, per Dataset x Study.Group) into 'fit' (85%, the model trains on them) and
  'inner' (15%, used only for early stopping), seed (SEED, k).
- log + z-score (step 6's log_zscore) learned on 'fit' only, applied to inner and validation.
- Graph: as step 7/8 (step 8's patient_feature_edges, grape_arrays). Patient nodes: fit, then
  inner, then validation. Feature nodes: every feature with an edge, species first, table order.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEP4 = HERE.parent
for step in ('05_train_validation_test_split', '06_log_zscore_per_dataset', '08_grape_graph_validation'):
    sys.path.insert(0, str(STEP4 / step))
from split_train_validation_test import split_subjects, read_text          # noqa: E402  (step 5)
from log_zscore_per_dataset import log_zscore                              # noqa: E402  (step 6)
from grape_graph_validation import patient_feature_edges, grape_arrays, hidden_omic_per_subject  # noqa: E402

STEP5 = STEP4 / '05_train_validation_test_split' / 'output'
STEP3 = STEP4 / '03_merge_all_datasets' / 'output'
OUT_DIR = HERE / 'output'
N_FOLDS = 5
INNER_FRAC = 0.15
SEED = 42
ROLE = {'fit': 0, 'validation': 1, 'inner': 3}
INFO = ['Dataset', 'Sample', 'Subject', 'Study.Group']


def assign_by_subject(table, fractions_of_group, rng):
    """{Subject: part}, split_subjects run separately in every Dataset x Study.Group."""
    out = {}
    for _, rows in table.groupby(['Dataset', 'Study.Group'], sort=True):
        out.update(split_subjects(rows.groupby('Subject').size(), rng, fractions_of_group()))
    return out


def make_fold(pool, fold, feats, k):
    """The tables, z values and graph of fold k."""
    rng = np.random.default_rng([SEED, k])
    val = pool[fold == k]
    rest = pool[fold != k]
    part = rest['Subject'].map(assign_by_subject(rest, lambda: {'fit': 1 - INNER_FRAC, 'inner': INNER_FRAC}, rng))
    parts = {'fit': rest[part == 'fit'], 'inner': rest[part == 'inner'], 'validation': val}
    parts = {p: t.reset_index(drop=True) for p, t in parts.items()}
    for p, t in parts.items():
        missing = set(pool['Dataset']) - set(t['Dataset'])
        assert not missing, f'fold {k}: {p} has no samples of {missing}'

    x, z, stats, constant = log_zscore(parts, feats, fit='fit')

    # ---- graph: patients fit, inner, validation; features with an edge, species first
    kind_of = dict(zip(feats['column'], feats['type']))
    measured = stats[stats['std'].notna()].groupby('Dataset')['feature'].apply(set).to_dict()
    with_edge = set().union(*measured.values())
    features = [c for c in feats['column'] if c in with_edge]
    features.sort(key=lambda c: kind_of[c] != 'species')
    ftype = [kind_of[c] for c in features]
    order = ['fit', 'inner', 'validation']
    patients = pd.concat([pd.concat([parts[p][INFO], z[p][features]], axis=1).assign(role=p) for p in order],
                         ignore_index=True)
    n_pat, n_feat = len(patients), len(features)
    p_idx, f_pos, values, omic = patient_feature_edges(patients, features, ftype, measured)
    edge_index, edge_attr, x_nodes = grape_arrays(p_idx, f_pos, values, n_pat, n_feat)
    role = patients['role'].map(ROLE).to_numpy(dtype=np.int8)
    split = role[p_idx]
    hide = hidden_omic_per_subject(parts['validation'], rng)
    hide_mixed = np.where(patients['role'] == 'validation', patients['Subject'].map(hide).fillna(-1), -1).astype(np.int8)

    # ---- checks
    E = len(p_idx)
    assert (edge_index[:, E:] == edge_index[::-1, :E]).all() and np.isfinite(edge_attr).all()
    for omic_ in (0, 1):                     # every patient has both omics (complete samples, step 4)
        assert (np.bincount(p_idx[omic == omic_], minlength=n_pat) > 0).all(), f'fold {k}: patient without omic {omic_}'
    assert (np.bincount(f_pos[split == 0], minlength=n_feat) > 0).all(), f'fold {k}: feature without a fit edge'
    assert set(hide_mixed[role == 1]) <= {0, 1} and (hide_mixed[role != 1] == -1).all()
    graph = dict(x=x_nodes, edge_index=edge_index, edge_attr=edge_attr, edge_omic=omic, edge_split=split,
                 patient_role=role, val_hide_mixed=hide_mixed, n_patients=n_pat, n_features=n_feat, fold=k)
    nodes = pd.concat([
        pd.DataFrame({'node_index': range(n_pat), 'type': 'patient', 'name': patients['Sample'],
                      'Dataset': patients['Dataset'], 'Subject': patients['Subject'], 'role': patients['role']}),
        pd.DataFrame({'node_index': range(n_pat, n_pat + n_feat), 'type': ftype, 'name': features,
                      'Dataset': '', 'Subject': '', 'role': ''})])
    role_of_sample = dict(zip(patients['Sample'], patients['role']))
    return graph, nodes, stats, role_of_sample, constant


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = pd.concat([read_text(STEP5 / 'train.tsv'), read_text(STEP5 / 'validation.tsv')], ignore_index=True)
    feats = read_text(STEP3 / 'feature_table.tsv')
    feats['datasets'] = feats['datasets'].str.split(';')
    assign = read_text(STEP5 / 'split_assignment.tsv').set_index('Sample')['split']
    assert pool['Sample'].map(assign).isin(['train', 'validation']).all(), 'a test sample is in the pool'
    assert not pool['Sample'].duplicated().any()

    # ---- the 5 folds, by subject, in every Dataset x Study.Group
    rng = np.random.default_rng(SEED)
    fold_of = assign_by_subject(pool, lambda: {int(f): 1 / N_FOLDS for f in rng.permutation(N_FOLDS)}, rng)
    fold = pool['Subject'].map(fold_of)
    assert fold.notna().all() and (pool.assign(f=fold).groupby('Subject')['f'].nunique() == 1).all()

    out = pool[INFO].assign(fold=fold)
    for k in range(N_FOLDS):
        graph, nodes, stats, role_of_sample, constant = make_fold(pool, fold, feats, k)
        d = OUT_DIR / f'fold{k}'
        d.mkdir(exist_ok=True)
        np.savez_compressed(d / 'graph.npz', **graph)
        nodes.to_csv(d / 'nodes.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
        stats.to_csv(d / 'zscore_stats.tsv', sep='\t', index=False)
        out[f'role_fold{k}'] = pool['Sample'].map(role_of_sample)
        sp = graph['edge_split']
        print(f'fold {k}: patients fit {int((graph["patient_role"] == 0).sum())}, inner '
              f'{int((graph["patient_role"] == 3).sum())}, validation {int((graph["patient_role"] == 1).sum())}; '
              f'{graph["n_features"]} features; edges fit {int((sp == 0).sum())}, inner {int((sp == 3).sum())}, '
              f'validation {int((sp == 1).sum())}; constant in fit: {len(constant)}')

    # ---- checks over the folds
    roles = out[[f'role_fold{k}' for k in range(N_FOLDS)]]
    assert roles.notna().all().all()
    assert ((roles == 'validation').sum(axis=1) == 1).all(), 'every sample is validation exactly once'
    assert all((roles[f'role_fold{k}'] == 'validation').eq(out['fold'] == k).all() for k in range(N_FOLDS))
    out.to_csv(OUT_DIR / 'fold_assignment.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)

    # ---- summary: samples (subjects) per fold and dataset
    samples = pd.crosstab(out['Dataset'], out['fold'])
    subjects = pd.crosstab(out.drop_duplicates('Subject')['Dataset'], out.drop_duplicates('Subject')['fold'])
    samples.loc['total'], subjects.loc['total'] = samples.sum(), subjects.sum()
    print('\nvalidation samples per fold (subjects in brackets)')
    print(pd.DataFrame({k: [f'{s} ({u})' for s, u in zip(samples[k], subjects[k])] for k in samples.columns},
                       index=samples.index).to_string())


if __name__ == '__main__':
    main()
