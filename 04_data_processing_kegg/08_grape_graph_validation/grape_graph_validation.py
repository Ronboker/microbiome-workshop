"""Step 8: the GRAPE graph with the validation patients added, each with one whole omic hidden.

Run from this folder (or through run_all.sh), after step 7:
    python grape_graph_validation.py

Input   ../06_log_zscore_per_dataset/output/{train,validation}.tsv   (step 6: log + z-scored,
                                                                      both with TRAIN's numbers)
        ../06_log_zscore_per_dataset/output/zscore_stats.tsv
        ../07_grape_graph_train/output/nodes.tsv, graph_train.npz    (step 7: feature order,
                                                                      used for a check)
Output  output/graph_train_val.npz
            x            [N x F]    float32   patients all ones, features one-hot (as step 7)
            edge_index   [2 x 2E]   int64     both directions, as GRAPE wants
            edge_attr    [2E x 1]   float32   the z values
            edge_omic    [E]        int8      0 = species, 1 = metabolite
            edge_split   [E]        int8      0 = train edge
                                              1 = validation edge, VISIBLE (the omic we keep)
                                              2 = validation edge, HIDDEN (the omic to predict)
            n_patients, n_train_patients, n_features
        output/nodes.tsv              node_index, type, name, Dataset, Subject, split
        output/validation_hidden.tsv  Sample, Subject, Dataset, hidden_omic, n_hidden_edges

The graph
- Nodes: the 726 train patients (same order as step 7), then the 156 validation patients
  (order of validation.tsv), then the same 890 feature nodes, in the same order as step 7.
- Train edges are exactly the edges of step 7 (the script checks it).
- Validation patients get the edges of every feature their dataset measures (as in step 7).
- Every validation patient has both omics (step 4 kept only those). For each one, one whole
  omic is hidden: about half of the validation samples lose all their metabolites, the other
  half all their species, in every dataset separately. The choice is made per SUBJECT
  (repeat visits in Mars and iHMP hide the same omic), with a fixed seed.

How training uses it (05_train_the_model/train_omics.py): the model trains only on the train
edges (split 0). To evaluate, it gets the train edges plus the visible validation edges
(split 0 and 1) and predicts the hidden ones (split 2). The model never sees a validation
patient while it trains, and never sees the hidden values at all.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEP6 = HERE.parent / '06_log_zscore_per_dataset' / 'output'
STEP7 = HERE.parent / '07_grape_graph_train' / 'output'
OUT_DIR = HERE / 'output'
SEED = 42
OMIC = {0: 'species', 1: 'metabolites'}


def read(path):
    return pd.read_csv(path, sep='\t', quoting=csv.QUOTE_NONE, low_memory=False)


def hidden_omic_per_subject(val, rng):
    """{Subject: 0 or 1}: about half of each dataset's samples hide species, half metabolites."""
    out = {}
    for _, rows in val.groupby('Dataset', sort=True):
        sizes = rows.groupby('Subject').size()
        sizes = sizes.sample(frac=1, random_state=rng.integers(2**32)).sort_values(ascending=False, kind='stable')
        have = [0, 0]
        for subject, n in sizes.items():
            o = int(have[1] < have[0]) if have[0] != have[1] else int(rng.integers(2))
            out[subject] = o
            have[o] += n
    return out


def patient_feature_edges(patients, features, ftype, measured):
    """Edges (one direction) between patients and the features their dataset measures.
    patients: table with Dataset and the feature columns (z values); features, ftype: the feature
    nodes in order and their type ('species' / 'metabolite'); measured: {Dataset: set of features}.
    Returns p_idx (patient row), f_pos (feature position), values, omic (0 species, 1 metabolite),
    patient by patient (row-major). Also used by step 9 (CV folds)."""
    has_edge = np.zeros((len(patients), len(features)), dtype=bool)
    for ds, rows in patients.groupby('Dataset').groups.items():
        has_edge[patients.index.get_indexer(rows)] = [f in measured[ds] for f in features]
    p_idx, f_pos = np.nonzero(has_edge)
    values = patients[features].to_numpy(dtype=float)[p_idx, f_pos]
    omic = np.array([t == 'metabolite' for t in ftype], dtype=np.int8)[f_pos]
    return p_idx, f_pos, values, omic


def grape_arrays(p_idx, f_pos, values, n_pat, n_feat):
    """GRAPE's matrices: edge_index [2 x 2E] (both directions), edge_attr [2E x 1], x [N x F]
    (patients all ones, features one-hot), as in step 7."""
    src, dst = p_idx, n_pat + f_pos
    edge_index = np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])]).astype(np.int64)
    edge_attr = np.concatenate([values, values]).astype(np.float32)[:, None]
    x = np.vstack([np.ones((n_pat, n_feat)), np.eye(n_feat)]).astype(np.float32)
    return edge_index, edge_attr, x


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, val = read(STEP6 / 'train.tsv'), read(STEP6 / 'validation.tsv')
    stats = read(STEP6 / 'zscore_stats.tsv')
    nodes7 = read(STEP7 / 'nodes.tsv')
    features = nodes7.loc[nodes7['type'] != 'patient', 'name'].tolist()        # step-7 order
    ftype = nodes7.loc[nodes7['type'] != 'patient', 'type'].tolist()
    assert nodes7.loc[nodes7['type'] == 'patient', 'name'].tolist() == train['Sample'].tolist()
    measured = stats[stats['std'].notna()].groupby('Dataset')['feature'].apply(set).to_dict()

    patients = pd.concat([train.assign(split='train'), val.assign(split='validation')], ignore_index=True)
    n_tr, n_pat, n_feat = len(train), len(patients), len(features)

    # ---- edges: every (patient, feature) its dataset measures (and scaled in step 6)
    p_idx, f_pos, values, omic = patient_feature_edges(patients, features, ftype, measured)

    # ---- hidden omic of every validation patient
    rng = np.random.default_rng(SEED)
    hide = hidden_omic_per_subject(val, rng)
    hide_of_patient = np.full(n_pat, -1)
    hide_of_patient[n_tr:] = val['Subject'].map(hide).to_numpy()
    split = np.zeros(len(p_idx), dtype=np.int8)
    is_val = p_idx >= n_tr
    split[is_val] = np.where(omic[is_val] == hide_of_patient[p_idx[is_val]], 2, 1)

    src, dst = p_idx, n_pat + f_pos
    E = len(src)
    edge_index, edge_attr, x = grape_arrays(p_idx, f_pos, values, n_pat, n_feat)

    # ---- checks
    g7 = np.load(STEP7 / 'graph_train.npz')
    E7 = len(g7['edge_omic'])
    tr = split == 0
    assert tr.sum() == E7, 'train edges differ from step 7'
    assert (src[tr] == g7['edge_index'][0, :E7]).all()
    assert (dst[tr] - n_pat == g7['edge_index'][1, :E7] - g7['n_patients']).all(), 'feature order'
    assert np.allclose(values[tr], g7['edge_attr'][:E7, 0], atol=1e-6) and (omic[tr] == g7['edge_omic']).all()
    for q in range(n_tr, n_pat):                       # one whole omic hidden, the other visible
        e = p_idx == q
        assert set(omic[e & (split == 2)]) == {hide_of_patient[q]} and (split[e & (omic != hide_of_patient[q])] == 1).all()
        assert (split[e & (omic == hide_of_patient[q])] == 2).all()
    assert (val.groupby('Subject')['Subject'].transform(lambda s: s.map(hide)).nunique() <= 2)
    assert np.isfinite(edge_attr).all()

    # ---- save
    np.savez_compressed(OUT_DIR / 'graph_train_val.npz', x=x, edge_index=edge_index, edge_attr=edge_attr,
                        edge_omic=omic, edge_split=split, n_patients=n_pat, n_train_patients=n_tr,
                        n_features=n_feat)
    pd.concat([
        pd.DataFrame({'node_index': range(n_pat), 'type': 'patient', 'name': patients['Sample'],
                      'Dataset': patients['Dataset'], 'Subject': patients['Subject'], 'split': patients['split']}),
        pd.DataFrame({'node_index': range(n_pat, n_pat + n_feat), 'type': ftype, 'name': features,
                      'Dataset': '', 'Subject': '', 'split': ''})]).to_csv(
        OUT_DIR / 'nodes.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
    n_hidden = np.bincount(p_idx[split == 2], minlength=n_pat)[n_tr:]
    vh = pd.DataFrame({'Sample': val['Sample'], 'Subject': val['Subject'], 'Dataset': val['Dataset'],
                       'hidden_omic': [OMIC[o] for o in hide_of_patient[n_tr:]], 'n_hidden_edges': n_hidden})
    vh.to_csv(OUT_DIR / 'validation_hidden.tsv', sep='\t', index=False)

    # ---- summary
    print(f'nodes: {n_tr} train + {n_pat - n_tr} validation patients + {n_feat} features = {n_pat + n_feat}')
    print(f'x {x.shape}, edge_index {edge_index.shape}, edge_attr {edge_attr.shape}')
    print(f'edges: train {int((split == 0).sum())}, validation visible {int((split == 1).sum())}, '
          f'validation hidden {int((split == 2).sum())}')
    print('validation samples by hidden omic:')
    print(pd.crosstab(vh['Dataset'], vh['hidden_omic']).to_string())


if __name__ == '__main__':
    main()
