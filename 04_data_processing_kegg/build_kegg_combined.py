"""Two steps for each of the six datasets:

  1. KEGG   rename the metabolite columns (mtb.tsv) to KEGG compound IDs
  2. merge  join the clinical data, the species and the renamed metabolites into one
            table, one row per sample, matched by sample ID

Run from this folder (or through run_all.sh):
    python build_kegg_combined.py

Input   data/raw/<dataset>/metadata.tsv, species.tsv, mtb.tsv, mtb.map.tsv
        data/external/kegg/compound_list.tsv   KEGG's compound names; downloaded on the first
                                               run from https://rest.kegg.jp/list/compound
                                               (KEGG does not allow redistributing it)
Output  data/final_data/mtb_kegg/<dataset>_mtb_kegg.tsv       step 1: mtb.tsv, columns renamed
        data/final_data/mtb_kegg/<dataset>_kegg_mapping.tsv   step 1: per column, old name,
                                                              new name and how it was found
        data/final_data/combined/<dataset>_combined.tsv       step 2: clinical | species | metabolites

Step 1, how a column gets its KEGG ID (the first rule that works):
  1. map          the 'KEGG' column of the dataset's own mtb.map.tsv
  2. column name  the column name starts with a KEGG ID, e.g. 'C00898_Tartrate'
  3. name match   the metabolite name inside the column name is looked up
                    a. in the names of all six map files
                    b. in KEGG's compound names and synonyms
                  First the exact name, then standard spelling variants (name_variants).
                  Case and spaces are ignored. A name that points to more than one KEGG ID
                  is not used.
  4. none         the original column name is kept; no column is dropped
  Two columns of one dataset with the same KEGG ID: the 2nd and 3rd get '_2', '_3'.

Step 2:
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
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config  # noqa: E402

RAW_DIR = config.RAW_DIR
KEGG_DIR = config.FINAL_DIR / 'mtb_kegg'
COMBINED_DIR = config.FINAL_DIR / 'combined'
KEGG_LIST = config.EXTERNAL_DIR / 'kegg' / 'compound_list.tsv'
KEGG_URL = 'https://rest.kegg.jp/list/compound'
KEGG_RE = re.compile(r'^(C\d{5})(?:_|$)')
EMPTY = {'', 'NA', 'NaN', 'nan'}


def read_text(path):
    """A table with every cell kept as the exact text in the file."""
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


# ================================================================== step 1: KEGG
def valid_kegg(v):
    if pd.isna(v):
        return None
    v = str(v).strip()
    return v if re.fullmatch(r'C\d{5}', v) else None


def extract_name(col):
    """Metabolite name inside a dataset-specific column name; None if the column has none."""
    s = str(col).strip()
    if ': ' in s:                                   # Franzosa  'HILIC-pos_Cluster_0152: acetylcholine'
        s = s.split(': ', 1)[1]
    elif '__' in s:                                 # iHMP      'HILp_TF58__valine'
        s = s.split('__', 1)[1]
    s = re.sub(r'^(C\d{5}|-)?_', '', s)             # Yachida / Erawijantari  'C00086_Urea', '-_SDMA'
    s = re.sub(r'^(NMR|BA_Metabolites|SCFA|GC|LC)_', '', s)   # Mars
    s = re.sub(r'^NH4_', '', s)                     # iHMP lipid adduct
    s = re.sub(r'^\d+_', '', s)                     # Wang      '272_Xylene'
    s = re.sub(r'^b_', 'beta-', s)                  # Mars      'b_xylose'
    s = s.rstrip('*').strip()
    if s == '' or s.upper() == 'NA' or s.lower() == 'unknown' or s.lower().endswith('_unknown'):
        return None
    return s


def key(name):
    """Comparison key: lower case, one kind of dash, no spaces."""
    k = str(name).lower().replace('\u2013', '-').replace('\u2212', '-')
    return re.sub(r'\s+', '', k)


def name_variants(name):
    """The exact name first, then standard spelling variants, each with a label."""
    out = [(name, 'exact')]
    n = name.strip()
    if re.search(r'ic acid$', n, re.I):                                   # lithocholic acid -> lithocholate
        out.append((re.sub(r'ic acid$', 'ate', n, flags=re.I), 'acid -> ate'))
    if re.search(r'ate$', n, re.I):                                       # dodecanedioate -> dodecanedioic acid
        out.append((re.sub(r'ate$', 'ic acid', n, flags=re.I), 'ate -> acid'))
    m = re.fullmatch(r'(.+?) acid, (\w+) ester', n, re.I)                 # 'Butanoic acid, butyl ester'
    if m:
        out.append((f'{m.group(2)} {re.sub(r"ic$", "ate", m.group(1))}', 'inverted ester'))
    m = re.fullmatch(r'(.+), ([^,]+-)', n)                                # 'Propanoic acid, 2-methyl-'
    if m:
        inv = m.group(2) + m.group(1)[0].lower() + m.group(1)[1:]
        out.append((inv, 'inverted name'))
        if re.search(r'ic acid$', inv, re.I):
            out.append((re.sub(r'ic acid$', 'ate', inv, flags=re.I), 'inverted name, acid -> ate'))
    if re.search(r"\d-deoxy", n, re.I):                                   # 2-deoxyadenosine -> 2'-deoxyadenosine
        out.append((re.sub(r"(\d)-deoxy", r"\1'-deoxy", n, flags=re.I), "deoxy -> 'deoxy"))
    m = re.fullmatch(r'(N\d*-)?acetyl([a-z]+ine)', n, re.I)              # N6-acetyllysine -> N6-acetyl-L-lysine
    if m:
        out.append((f'{m.group(1) or ""}acetyl-L-{m.group(2)}', 'acetyl -> acetyl-L-'))
    if not re.match(r'^[LD]-', n):                                        # amino acids: usually the L-form
        out.append(('L-' + n, 'L- form'))
    return out


def load_dictionaries():
    local = defaultdict(set)                       # name -> KEGG IDs, from all six map files
    for d in glob.glob(os.path.join(RAW_DIR, '*', '')):
        mp = pd.read_csv(os.path.join(d, 'mtb.map.tsv'), sep='\t')
        for _, r in mp.iterrows():
            k = valid_kegg(r.get('KEGG'))
            if k is None:
                continue
            for nm in (r.get('Compound.Name'), extract_name(r['Compound'])):
                if isinstance(nm, str) and nm.strip() and nm.strip().upper() != 'NA':
                    local[key(nm)].add(k)

    if not KEGG_LIST.exists():
        KEGG_LIST.parent.mkdir(parents=True, exist_ok=True)
        print(f'downloading {KEGG_URL}')
        urllib.request.urlretrieve(KEGG_URL, KEGG_LIST)
    kegg = defaultdict(set)                        # name -> KEGG IDs, from KEGG's synonym list
    with open(KEGG_LIST, encoding='utf-8') as f:
        for line in f:
            cid, _, names = line.rstrip('\n').partition('\t')
            cid = cid.replace('cpd:', '')
            for nm in names.split(';'):
                if nm.strip():
                    kegg[key(nm)].add(cid)
    return local, kegg


def lookup(name, local, kegg):
    """(KEGG, source, variant, matched name); ambiguous names are not used."""
    ambiguous = False
    for variant, label in name_variants(name):
        for dic, src in ((local, 'name match: local maps'), (kegg, 'name match: KEGG list')):
            ids = dic.get(key(variant))
            if ids:
                if len(ids) == 1:
                    return next(iter(ids)), src, label, variant
                ambiguous = True
    return None, ('ambiguous name' if ambiguous else 'none'), None, None


def kegg_step(d, local, kegg):
    """Write <dataset>_mtb_kegg.tsv and <dataset>_kegg_mapping.tsv; return the summary row."""
    name = os.path.basename(os.path.normpath(d))
    columns = pd.read_csv(os.path.join(d, 'mtb.tsv'), sep='\t', index_col=0, nrows=1).columns
    mp = pd.read_csv(os.path.join(d, 'mtb.map.tsv'), sep='\t')
    kegg_map = dict(zip(mp['Compound'], mp['KEGG']))
    name_map = dict(zip(mp['Compound'], mp['Compound.Name'])) if 'Compound.Name' in mp else {}

    rows = []
    for col in columns:
        k, src, variant, matched = valid_kegg(kegg_map.get(col)), 'map', None, None
        if k is None:
            m = KEGG_RE.match(col)
            k, src = (m.group(1), 'column name') if m else (None, None)
        met_name = name_map.get(col) if isinstance(name_map.get(col), str) else extract_name(col)
        if k is None:
            if met_name is None:
                src = 'no chemical name'
            else:
                k, src, variant, matched = lookup(met_name, local, kegg)
        rows.append({'original_name': col, 'metabolite_name': met_name, 'kegg': k,
                     'kegg_source': src, 'match_variant': variant, 'matched_as': matched})
    mapping = pd.DataFrame(rows)

    used, new = {}, []
    for col, k in zip(mapping['original_name'], mapping['kegg']):
        if k is None or pd.isna(k):
            new.append(col)
        else:
            used[k] = used.get(k, 0) + 1
            new.append(k if used[k] == 1 else f'{k}_{used[k]}')
    mapping.insert(1, 'new_name', new)
    assert mapping['new_name'].is_unique, name

    # copy the file and replace only the header line
    with open(os.path.join(d, 'mtb.tsv'), encoding='utf-8', newline='') as f:
        header, rest = f.readline(), f.read()
    eol = '\r\n' if header.endswith('\r\n') else '\n'
    old = header.rstrip('\r\n').split('\t')
    assert old[1:] == list(columns), name
    with open(KEGG_DIR / f'{name}_mtb_kegg.tsv', 'w', encoding='utf-8', newline='') as f:
        f.write('\t'.join([old[0]] + new) + eol + rest)
    mapping.to_csv(KEGG_DIR / f'{name}_kegg_mapping.tsv', sep='\t', index=False)

    src = mapping['kegg_source']
    return {'dataset': name, 'metabolites': len(mapping),
            'with_kegg': mapping['kegg'].notna().sum(),
            'from_map': (src == 'map').sum(),
            'from_column_name': (src == 'column name').sum(),
            'from_name_match': src.str.startswith('name match').sum(),
            'no_chemical_name': (src == 'no chemical name').sum(),
            'named_no_kegg': src.isin(['none', 'ambiguous name']).sum(),
            'duplicate_kegg': mapping['new_name'].str.fullmatch(r'C\d{5}_\d+').sum()}


# ================================================================== step 2: merge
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

    out.to_csv(COMBINED_DIR / f'{name}_combined.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
    assert read_text(COMBINED_DIR / f'{name}_combined.tsv').equals(out), f'{name}: file differs'
    return {'dataset': name, 'samples': len(out), 'subjects': md['Subject'].nunique(),
            'clinical_cols': md.shape[1], 'species_cols': sp.shape[1] - 1,
            'metabolite_cols': mt.shape[1] - 1, 'total_cols': out.shape[1],
            'clinical_cells_filled': filled}


def main():
    KEGG_DIR.mkdir(parents=True, exist_ok=True)
    COMBINED_DIR.mkdir(parents=True, exist_ok=True)
    datasets = sorted(glob.glob(os.path.join(RAW_DIR, '*', '')))

    print('== step 1: metabolite columns -> KEGG IDs')
    local, kegg = load_dictionaries()
    print(pd.DataFrame([kegg_step(d, local, kegg) for d in datasets]).to_string(index=False))

    print('\n== step 2: clinical + species + metabolites, one table per dataset')
    print(pd.DataFrame([merge_step(d) for d in datasets]).to_string(index=False))


if __name__ == '__main__':
    main()
