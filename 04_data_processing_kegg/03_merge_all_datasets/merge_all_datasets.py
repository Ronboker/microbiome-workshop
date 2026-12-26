"""Step 3: stack the six per-dataset tables of step 2 into one table.

Run from this folder (or through run_all.sh), after steps 1 and 2:
    python merge_all_datasets.py

Input   ../02_combine_clinical_species_metabolites/output/<dataset>_combined.tsv   (step 2)
        data/raw/<dataset>/species.tsv, metadata.tsv           which columns are species / clinical
        ../01_kegg_column_names/output/<dataset>_mtb_kegg.tsv  which columns are metabolites
Output  output/all_datasets_combined.tsv   one row per sample from all six datasets
        output/feature_table.tsv           one row per species / metabolite column: its type,
                                           in how many datasets and in which ones it appears

The table
  - Columns: clinical, then species, then metabolites.
  - 'Dataset' is the first column: the English name of the dataset each row comes from
    (e.g. MARS_IBS_2020). It is the Dataset column of the course metadata; the script checks
    that in every row it equals the dataset the row was read from.
  - A species or metabolite that appears in several datasets is one column. Species match by
    their full taxonomy name; metabolites by their KEGG ID from step 1. Metabolites without a
    KEGG ID keep their dataset-specific name, so they are never merged across datasets.
  - Within each block, columns shared by more datasets come first (then by first appearance).
  - Clinical columns that only some datasets have (Timepoint in Mars, week_num in iHMP) stay
    separate columns.
  - Empty cell = no value: the dataset does not measure that feature, or the sample misses
    that omic. feature_table.tsv tells which datasets measure each feature.

Nothing is lost or changed: every file is read as text, and the script checks that every cell
of every step-2 table is in the stacked table unchanged, and that all other cells of that
dataset's rows are empty.
"""
import csv
import glob
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STEP1 = HERE.parent / '01_kegg_column_names' / 'output'
STEP2 = HERE.parent / '02_combine_clinical_species_metabolites' / 'output'
RAW_DIR = HERE.parents[1] / 'data' / 'raw'
OUT_DIR = HERE / 'output'


def read_text(path):
    """A table with every cell kept as the exact text in the file."""
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


def header(path):
    return pd.read_csv(path, sep='\t', nrows=0, quoting=csv.QUOTE_NONE).columns.tolist()


def ordered(block):
    """Columns shared by more datasets first, then in order of first appearance."""
    first = {c: i for i, c in enumerate(dict.fromkeys(c for cols in block.values() for c in cols))}
    count = {c: sum(c in cols for cols in block.values()) for c in first}
    return sorted(first, key=lambda c: (-count[c], first[c]))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(STEP2 / '*_combined.tsv')))
    tables, clinical, species, metabolites = {}, {}, {}, {}
    for f in files:
        name = os.path.basename(f)[:-len('_combined.tsv')]
        t = read_text(f)
        assert (t['Dataset'] == name).all(), f'{name}: Dataset column differs from the file it came from'
        clinical[name] = header(RAW_DIR / name / 'metadata.tsv')
        species[name] = header(RAW_DIR / name / 'species.tsv')[1:]
        metabolites[name] = header(STEP1 / f'{name}_mtb_kegg.tsv')[1:]
        assert list(t.columns) == clinical[name] + species[name] + metabolites[name], name
        tables[name] = t

    # one column name means one thing: never both a species and a metabolite
    all_sp = set().union(*map(set, species.values()))
    all_mt = set().union(*map(set, metabolites.values()))
    all_cl = set().union(*map(set, clinical.values()))
    assert not (all_sp & all_mt) and not (all_cl & (all_sp | all_mt))

    clin_cols = ['Dataset'] + [c for c in dict.fromkeys(c for cols in clinical.values() for c in cols)
                               if c != 'Dataset']
    sp_cols, mt_cols = ordered(species), ordered(metabolites)
    columns = clin_cols + sp_cols + mt_cols

    out = pd.concat(tables.values(), ignore_index=True, sort=False).reindex(columns=columns).fillna('')
    key = list(zip(out['Dataset'], out['Sample']))
    assert len(set(key)) == len(key), 'the same sample appears twice in one dataset'

    # checks: every source cell unchanged; every other cell of that dataset's rows empty
    start = 0
    for name, t in tables.items():
        rows = out.iloc[start:start + len(t)].reset_index(drop=True)
        assert rows[t.columns].equals(t), f'{name}: cells changed'
        others = [c for c in columns if c not in t.columns]
        assert (rows[others] == '').all().all(), f'{name}: unexpected values'
        start += len(t)
    assert start == len(out) and out.shape[1] == len(set(columns))

    out.to_csv(OUT_DIR / 'all_datasets_combined.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
    assert read_text(OUT_DIR / 'all_datasets_combined.tsv').equals(out), 'file differs'

    feats = []
    for kind, block, cols in (('species', species, sp_cols), ('metabolite', metabolites, mt_cols)):
        for c in cols:
            ds = [n for n in tables if c in block[n]]
            feats.append({'column': c, 'type': kind, 'n_datasets': len(ds), 'datasets': ';'.join(ds)})
    feats = pd.DataFrame(feats)
    feats.to_csv(OUT_DIR / 'feature_table.tsv', sep='\t', index=False)

    print(f'samples: {len(out)}   columns: {out.shape[1]} = clinical {len(clin_cols)} '
          f'+ species {len(sp_cols)} + metabolites {len(mt_cols)}')
    print(out.groupby('Dataset', sort=False).size().to_string())
    print(feats.groupby(['type', 'n_datasets']).size().unstack(fill_value=0).to_string())


if __name__ == '__main__':
    main()
