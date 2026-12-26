"""Rename the metabolite columns (mtb.tsv) of every dataset to KEGG compound IDs.

Run from this folder (or through run_all.sh):
    python kegg_rename.py

Input   data/raw/<dataset>/mtb.tsv, mtb.map.tsv
        data/external/kegg/compound_list.tsv  (KEGG's compound names; downloaded on first run
                                               from https://rest.kegg.jp/list/compound)
Output  data/final_data/mtb_kegg/<dataset>_mtb_kegg.tsv   same table, columns renamed
        results/<dataset>_kegg_mapping.tsv                per column: old name, new name, how found
        results/summary.tsv                               counts per dataset

How a column gets its KEGG ID (the first rule that works):
  1. map          the 'KEGG' column of the dataset's own mtb.map.tsv
  2. column name  the column name starts with a KEGG ID, e.g. 'C00898_Tartrate'
  3. name match   the metabolite name inside the column name is looked up
                    a. in the names of all six map files
                    b. in KEGG's compound names and synonyms
                  First the exact name, then standard spelling variants (name_variants).
                  Case and spaces are ignored. A name that points to more than one KEGG ID
                  is not used.
  4. none         the original column name is kept; no column is dropped
If two columns of one dataset get the same KEGG ID, the 2nd and 3rd get '_2', '_3'.

Only the header line is changed: the original file is copied and the numbers are never
re-parsed or re-formatted.
"""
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
OUT_DIR = config.FINAL_DIR / 'mtb_kegg'
RESULTS_DIR = HERE / 'results'
KEGG_LIST = config.EXTERNAL_DIR / 'kegg' / 'compound_list.tsv'
KEGG_URL = 'https://rest.kegg.jp/list/compound'
KEGG_RE = re.compile(r'^(C\d{5})(?:_|$)')


def valid_kegg(v):
    if pd.isna(v):
        return None
    v = str(v).strip()
    return v if re.fullmatch(r'C\d{5}', v) else None


# ------------------------------------------------------------------ metabolite names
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


# ------------------------------------------------------------------ dictionaries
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


# ------------------------------------------------------------------ per dataset
def process(d, local, kegg):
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

    with open(os.path.join(d, 'mtb.tsv'), encoding='utf-8', newline='') as f:
        header, rest = f.readline(), f.read()
    eol = '\r\n' if header.endswith('\r\n') else '\n'
    old = header.rstrip('\r\n').split('\t')
    assert old[1:] == list(columns), name
    with open(OUT_DIR / f'{name}_mtb_kegg.tsv', 'w', encoding='utf-8', newline='') as f:
        f.write('\t'.join([old[0]] + new) + eol + rest)
    mapping.to_csv(RESULTS_DIR / f'{name}_kegg_mapping.tsv', sep='\t', index=False)

    src = mapping['kegg_source']
    return {'dataset': name, 'metabolites': len(mapping),
            'kegg_from_map': (src == 'map').sum(),
            'kegg_from_column_name': (src == 'column name').sum(),
            'kegg_from_name_match': src.str.startswith('name match').sum(),
            'total_with_kegg': mapping['kegg'].notna().sum(),
            'no_kegg_no_chemical_name': (src == 'no chemical name').sum(),
            'no_kegg_named_but_unmatched': src.isin(['none', 'ambiguous name']).sum(),
            'duplicate_kegg_cols': mapping['new_name'].str.fullmatch(r'C\d{5}_\d+').sum()}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    local, kegg = load_dictionaries()
    summary = pd.DataFrame([process(d, local, kegg)
                            for d in sorted(glob.glob(os.path.join(RAW_DIR, '*', '')))])
    summary.to_csv(RESULTS_DIR / 'summary.tsv', sep='\t', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
