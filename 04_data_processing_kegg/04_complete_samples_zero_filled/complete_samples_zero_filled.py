"""Step 4: keep only the samples that have both omics, and fill the cells of features that a
dataset does not measure with 0.

Run from this folder (or through run_all.sh), after step 3:
    python complete_samples_zero_filled.py

Input   ../03_merge_all_datasets/output/all_datasets_combined.tsv   (step 3)
        ../03_merge_all_datasets/output/feature_table.tsv           which datasets measure each feature
Output  output/complete_samples_zero_filled.tsv   samples with both omics; no empty species or
                                                  metabolite cell
        output/removed_samples.tsv                the removed samples and which omic they miss

1. Remove samples that miss a whole omic.
   A sample misses the species (or the metabolites) when ALL the species (metabolite) columns
   its own dataset measures are empty for it. A sample with only some of them empty would be
   a different kind of missing value: the script stops with an error instead of guessing.
   (In the course data this never happens: every sample has all or none of an omic.)
2. Fill with 0.
   In the remaining samples, the only empty species/metabolite cells are features that the
   sample's dataset does not measure at all (they come from other datasets in step 3). These
   are set to 0. The script checks this: a cell is filled only if its feature is not measured
   in that row's dataset.
   Clinical columns are not filled (Age stays empty where it is unknown).

Nothing else changes: every file is read as text, and the script checks that all clinical
cells and all measured values of the kept samples are unchanged.
"""
import csv
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STEP3 = HERE.parent / '03_merge_all_datasets' / 'output'
OUT_DIR = HERE / 'output'
OMICS = {'species': 'species', 'metabolite': 'metabolites'}


def read_text(path):
    """A table with every cell kept as the exact text in the file."""
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = read_text(STEP3 / 'all_datasets_combined.tsv')
    feats = read_text(STEP3 / 'feature_table.tsv')
    feats['datasets'] = feats['datasets'].str.split(';')
    feature_cols = feats['column'].tolist()
    clinical_cols = [c for c in table.columns if c not in set(feature_cols)]
    assert table.columns.tolist() == clinical_cols + feature_cols

    # features each dataset measures, per omic
    measured = {ds: {kind: [c for c, t, d in zip(feats['column'], feats['type'], feats['datasets'])
                            if t == kind and ds in d] for kind in OMICS}
                for ds in table['Dataset'].unique()}

    # ---- 1. which samples miss a whole omic
    missing = pd.Series('', index=table.index)
    for ds, rows in table.groupby('Dataset', sort=False).groups.items():
        for kind, label in OMICS.items():
            cols = measured[ds][kind]
            n_empty = (table.loc[rows, cols] == '').sum(axis=1)
            partial = n_empty[(n_empty > 0) & (n_empty < len(cols))]
            if len(partial):
                raise ValueError(f'{ds}: {len(partial)} samples miss only some {label} '
                                 f'(e.g. {table.loc[partial.index[0], "Sample"]}); not a whole omic')
            whole = n_empty.index[n_empty == len(cols)]
            missing[whole] = missing[whole].where(missing[whole] == '', missing[whole] + '+') + label

    removed = table.loc[missing != '', ['Dataset', 'Sample', 'Subject']].assign(missing_omic=missing[missing != ''])
    kept = table.loc[missing == ''].reset_index(drop=True)

    # ---- 2. fill features a dataset does not measure with 0
    filled = kept.copy()
    empty = filled[feature_cols] == ''
    for ds, rows in filled.groupby('Dataset', sort=False).groups.items():
        not_measured = set(feature_cols) - set(measured[ds]['species']) - set(measured[ds]['metabolite'])
        bad = [c for c in feature_cols if c not in not_measured and empty.loc[rows, c].any()]
        assert not bad, f'{ds}: empty cells in measured features {bad[:3]}'
        assert not (filled.loc[rows, list(not_measured)] != '').any().any(), f'{ds}: values in unmeasured features'
    filled[feature_cols] = filled[feature_cols].mask(empty, '0')

    # ---- checks
    assert not (filled[feature_cols] == '').any().any(), 'empty species/metabolite cells left'
    assert filled[clinical_cols].equals(kept[clinical_cols]), 'clinical cells changed'
    assert filled[feature_cols].where(~empty, '').equals(kept[feature_cols]), 'measured values changed'
    assert len(filled) + len(removed) == len(table)

    filled.to_csv(OUT_DIR / 'complete_samples_zero_filled.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
    assert read_text(OUT_DIR / 'complete_samples_zero_filled.tsv').equals(filled), 'file differs'
    removed.to_csv(OUT_DIR / 'removed_samples.tsv', sep='\t', index=False)

    summary = pd.DataFrame({
        'all': table.groupby('Dataset', sort=False).size(),
        'removed_no_species': removed[removed.missing_omic == 'species'].groupby('Dataset', sort=False).size(),
        'removed_no_metabolites': removed[removed.missing_omic == 'metabolites'].groupby('Dataset', sort=False).size(),
        'kept': filled.groupby('Dataset', sort=False).size(),
    }).fillna(0).astype(int)
    summary.loc['total'] = summary.sum()
    print(summary.to_string())
    print(f'\nkept table: {filled.shape[0]} samples x {filled.shape[1]} columns; '
          f'{int(empty.to_numpy().sum())} cells filled with 0 (features not measured in that dataset); '
          f'empty clinical cells left: {int((filled[clinical_cols] == "").sum().sum())}')


if __name__ == '__main__':
    main()
