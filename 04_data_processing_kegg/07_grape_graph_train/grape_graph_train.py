"""Step 7: build the GRAPE graph (the matrices the model reads) from the train table.

Run from this folder (or through run_all.sh), after step 6:
    python grape_graph_train.py

Input   ../06_log_zscore_per_dataset/output/train.tsv          (step 6: log + z-scored values)
        ../06_log_zscore_per_dataset/output/zscore_stats.tsv   which dataset x feature pairs
                                                               were scaled
Output  output/graph_train.npz    the three matrices GRAPE needs, as numpy arrays:
            x           [N x F]    float32   initial vector of every node
            edge_index  [2 x 2E]   int64     the two ends of every edge, both directions
            edge_attr   [2E x 1]   float32   the value on every edge (the z of step 6)
          and, to help with training:
            edge_omic   [E]        int8      0 = species edge, 1 = metabolite edge
                                             (for the first half of edge_index, see below)
            n_patients, n_features int       N = n_patients + n_features, F = n_features
        output/nodes.tsv          one row per node: node_index, type, name (Sample or
                                  feature), Dataset and Subject (patients only)
        output/edges.tsv          one row per edge (one direction): patient_index,
                                  feature_index, omic, value

The graph (bipartite, as in GRAPE)
- Nodes 0 .. n_patients-1 are the patients (train samples, in the order of train.tsv).
  Nodes n_patients .. N-1 are the features: every species/metabolite column of the table
  that has at least one edge, species first, in the table's column order.
  A feature measured in several datasets (same column after step 3) is ONE node.
- An edge patient - feature exists only when the patient's dataset measures that feature
  (its z is in train.tsv). Features a dataset does not measure (the 0 of step 4) get NO edge:
  for GRAPE they are unknown, not zero. Features that were constant in train (std = 0 in
  step 6, 5 metabolites in Erawijantari) get no edge either: they carry no information.
- Every edge is stored twice, as GRAPE does: the first E columns of edge_index go
  patient -> feature, the next E go feature -> patient, in the same order; edge_attr repeats
  the values the same way. So edge_attr[:E] are the values to predict / reconstruct.

The node vectors x: GRAPE's default (node_mode 0 in GRAPE's uci_data.py create_node)
    patient node   all ones                  [1 1 1 ... 1]   (the same for every patient:
                                                              a patient is known only by
                                                              its edges)
    feature node   one-hot of the feature    [0 .. 1 .. 0]   (1 in its own column)
    So x = [[ones(n_patients x F)], [I(F)]].  No dataset, health or age information yet.

Load in Colab (PyTorch Geometric):
    g = np.load('graph_train.npz')
    data = Data(x=torch.from_numpy(g['x']), edge_index=torch.from_numpy(g['edge_index']),
                edge_attr=torch.from_numpy(g['edge_attr']))
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEP6 = HERE.parent / '06_log_zscore_per_dataset' / 'output'
OUT_DIR = HERE / 'output'


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(STEP6 / 'train.tsv', sep='\t', quoting=csv.QUOTE_NONE, low_memory=False)
    stats = pd.read_csv(STEP6 / 'zscore_stats.tsv', sep='\t')
    scaled = stats[stats['std'].notna()]                      # dataset x feature pairs with a z
    kind_of = dict(zip(stats['feature'], stats['type']))
    feature_cols = [c for c in train.columns if c in kind_of]  # table order

    # ---- edges (one direction): every (patient, feature) whose pair is scaled
    measured = scaled.groupby('Dataset')['feature'].apply(set).to_dict()
    has_edge = pd.DataFrame(False, index=train.index, columns=feature_cols)
    for ds, rows in train.groupby('Dataset').groups.items():
        has_edge.loc[rows, [c for c in feature_cols if c in measured[ds]]] = True
    used = [c for c in feature_cols if has_edge[c].any()]
    used.sort(key=lambda c: kind_of[c] != 'species')            # species first, order kept
    n_pat, n_feat = len(train), len(used)

    he = has_edge[used].to_numpy()
    p_idx, f_pos = np.nonzero(he)                                # row-major: patient by patient
    values = train[used].to_numpy(dtype=float)[p_idx, f_pos]
    src, dst = p_idx, n_pat + f_pos
    E = len(src)
    edge_index = np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])]).astype(np.int64)
    edge_attr = np.concatenate([values, values]).astype(np.float32)[:, None]
    edge_omic = np.array([kind_of[c] == 'metabolite' for c in used], dtype=np.int8)[f_pos]

    # ---- x = [[ones], [I]]  (GRAPE node_mode 0)
    x = np.vstack([np.ones((n_pat, n_feat)), np.eye(n_feat)]).astype(np.float32)

    # ---- checks
    assert E == int(sum(len(measured[d]) for d in train['Dataset'])), 'edge count != measured pairs'
    assert (edge_index[:, E:] == edge_index[::-1, :E]).all() and (edge_attr[E:] == edge_attr[:E]).all()
    assert (edge_index[0, :E] < n_pat).all() and (edge_index[1, :E] >= n_pat).all()
    for ds in measured:                                          # no edge to an unmeasured feature
        rows = np.nonzero((train['Dataset'] == ds).to_numpy())[0]
        cols = [j for j, c in enumerate(used) if c not in measured[ds]]
        assert not he[np.ix_(rows, cols)].any(), ds
    deg = np.bincount(src, minlength=n_pat)
    assert (deg > 0).all() and (np.bincount(f_pos, minlength=n_feat) > 0).all(), 'isolated node'
    for omic in (0, 1):                                          # every patient has both omics
        assert (np.bincount(src[edge_omic == omic], minlength=n_pat) > 0).all()
    assert np.allclose(edge_attr[:E, 0], values, atol=1e-6) and np.isfinite(edge_attr).all()

    # ---- save
    np.savez_compressed(OUT_DIR / 'graph_train.npz', x=x, edge_index=edge_index, edge_attr=edge_attr,
                        edge_omic=edge_omic, n_patients=n_pat, n_features=n_feat)
    nodes = pd.concat([
        pd.DataFrame({'node_index': range(n_pat), 'type': 'patient', 'name': train['Sample'],
                      'Dataset': train['Dataset'], 'Subject': train['Subject']}),
        pd.DataFrame({'node_index': range(n_pat, n_pat + n_feat), 'type': [kind_of[c] for c in used],
                      'name': used, 'Dataset': '', 'Subject': ''})])
    nodes.to_csv(OUT_DIR / 'nodes.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
    pd.DataFrame({'patient_index': src, 'feature_index': dst,
                  'omic': np.where(edge_omic == 1, 'metabolite', 'species'), 'value': values}).to_csv(
        OUT_DIR / 'edges.tsv', sep='\t', index=False)

    # ---- summary
    n_sp = sum(kind_of[c] == 'species' for c in used)
    print(f'nodes N = {n_pat + n_feat}: {n_pat} patients + {n_feat} features '
          f'({n_sp} species, {n_feat - n_sp} metabolites)')
    print(f'x          {x.shape}')
    print(f'edge_index {edge_index.shape}   (E = {E} edges, each stored twice)')
    print(f'edge_attr  {edge_attr.shape}')
    print(f'edges: {int((edge_omic == 0).sum())} species, {int((edge_omic == 1).sum())} metabolite; '
          f'{E / (n_pat * n_feat):.1%} of all patient x feature pairs')
    sp = np.bincount(src[edge_omic == 0], minlength=n_pat)
    print(pd.DataFrame({'patients': train.groupby('Dataset').size(),
                        'species_edges_per_patient': pd.Series(sp).groupby(train['Dataset'].values).first(),
                        'metabolite_edges_per_patient': pd.Series(deg - sp).groupby(train['Dataset'].values).first()
                        }).to_string())


if __name__ == '__main__':
    main()
