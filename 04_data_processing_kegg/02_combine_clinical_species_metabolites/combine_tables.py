"""Step 2: join the clinical data, the species and the KEGG-renamed metabolites of each
dataset into one table, one row per sample, matched by sample ID.

Run from this folder (or through run_all.sh), after step 1:
    python combine_tables.py

Input   data/raw/<dataset>/metadata.tsv, species.tsv
        ../01_kegg_column_names/output/<dataset>_mtb_kegg.tsv   (step 1)
Output  output/<dataset>_combined.tsv    clinical | species | metabolites

  - The clinical columns come first, in their original order, then the species, then the
    metabolites. Rows keep the order of the clinical table.
  - Repeat samples of the same subject: a clinical column that never has two different values
    within a subject (Age, Study.Group, ...) is a subject-level column. If a sample has it
    empty, it is filled from another sample of the same subject. Per-visit columns
    (Timepoint, week_num) are never filled. In the course data every repeat sample already
    has its clinical data, so this fills nothing; it is a safeguard.
  - Samples that miss a whole omic keep empty cells for that omic.
Nothing is lost or changed: every file is read as text, so no number is re-parsed or
re-formatted, and the script checks that every cell of the three source tables is in the
merged table unchanged.
"""
import csv
import glob
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import config  # noqa: E402

RAW_DIR = config.RAW_DIR
KEGG_DIR = HERE.parent / '01_kegg_column_names' / 'output'
OUT_DIR = HERE / 'output'
EMPTY = {'', 'NA', 'NaN', 'nan'}


def read_text(path):
    """A table with every cell kept as the exact text in the file."""
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


def fill_repeat_samples(md):
    """Fill empty subject-level clinical values from other samples of the same subject."""
    md = md.copy()
    filled = 0
    for col in md.columns:
        if col in ('Sample', 'Subject'):
            continue
        values = md[col].where(~md[col].isin(EMPTY))
        if values.groupby(md['Subject']).nunique().max() > 1:
            continue                               # differs within a subject: per-visit column
        per_subject = values.groupby(md['Subject']).transform('first')
        todo = values.isna() & per_subject.notna()
        md.loc[todo, col] = per_subject[todo]
        filled += int(todo.sum())
    return md, filled


def merge_step(d):
    """Write <dataset>_combined.tsv; return the summary row."""
    name = os.path.basename(os.path.normpath(d))
    md_raw = read_text(os.path.join(d, 'metadata.tsv'))
    sp = read_text(os.path.join(d, 'species.tsv'))
    mt = read_text(KEGG_DIR / f'{name}_mtb_kegg.tsv')
    sp_id, mt_id = sp.columns[0], mt.columns[0]

    assert md_raw['Sample'].is_unique and sp[sp_id].is_unique and mt[mt_id].is_unique, name
    assert set(md_raw['Sample']) == set(sp[sp_id]) == set(mt[mt_id]), f'{name}: sample IDs differ'
    clash = (set(md_raw.columns) & set(sp.columns[1:])) | (set(md_raw.columns) & set(mt.columns[1:])) \
        | (set(sp.columns[1:]) & set(mt.columns[1:]))
    assert not clash, f'{name}: same column name in two tables: {clash}'

    md, filled = fill_repeat_samples(md_raw)
    out = (md.merge(sp.rename(columns={sp_id: 'Sample'}), on='Sample', how='left', validate='one_to_one')
             .merge(mt.rename(columns={mt_id: 'Sample'}), on='Sample', how='left', validate='one_to_one'))

    # checks: nothing lost, nothing changed (except the filled clinical cells)
    assert list(out['Sample']) == list(md_raw['Sample']), name
    assert out.shape[1] == md.shape[1] + sp.shape[1] - 1 + mt.shape[1] - 1, name
    o = out.set_index('Sample')
    for src, idc in ((md, 'Sample'), (sp, sp_id), (mt, mt_id)):
        s = src.set_index(idc)
        assert o.loc[s.index, s.columns].equals(s), f'{name}: cells changed ({idc})'
    diff = (md != md_raw).to_numpy()                       # the only cells that may differ:
    assert diff.sum() == filled, name                      # the filled ones,
    assert all(v in EMPTY for v in md_raw.to_numpy()[diff]), name   # which were empty before

    out.to_csv(OUT_DIR / f'{name}_combined.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
    assert read_text(OUT_DIR / f'{name}_combined.tsv').equals(out), f'{name}: file differs'
    return {'dataset': name, 'samples': len(out), 'subjects': md['Subject'].nunique(),
            'clinical_cols': md.shape[1], 'species_cols': sp.shape[1] - 1,
            'metabolite_cols': mt.shape[1] - 1, 'total_cols': out.shape[1],
            'clinical_cells_filled': filled}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = sorted(glob.glob(os.path.join(RAW_DIR, '*', '')))
    print(pd.DataFrame([merge_step(d) for d in datasets]).to_string(index=False))


if __name__ == '__main__':
    main()
