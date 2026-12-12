"""
build_njc19_edges.py
====================
Builds prior-knowledge edges between species and metabolites from NJC19 (Lim et al. 2020, Scientific Data)
for the six project datasets. The output is CSV files that can be checked row by row,
and that the GRAPE pipeline reads as an extra edge type.

Steps:
  1. Read the NJC19 JSON files from the zip (without extracting).
  2. Map each species column (GTDB name) to an NJC19 species (NCBI name).
  3. Map each metabolite column to an NJC19 compound (by KEGG first, then by name).
  4. Write an edge for every mapped (species, metabolite) pair with an NJC19 activity.
  5. Write a coverage report: how many features were mapped per dataset and how many edges were made.

Decisions (and the reason for each) are marked # DECISION in the code.

Usage:
  python build_njc19_edges.py --data <data folder> --njc19 <NJC19_network_data_and_code.zip> --out <output folder>

Requires only pandas.
"""
import argparse
import json
import os
import re
import zipfile
from collections import defaultdict

import pandas as pd

DATASETS = ['ERAWIJANTARI_GASTRIC_CANCER_2020', 'FRANZOSA_IBD_2019', 'MARS_IBS_2020',
            'WANG_ESRD_2020', 'YACHIDA_CRC_2019', 'iHMP_IBDMDB_2019']

# ---------------------------------------------------------------------------------------------
# DECISION 1: conversion table from GTDB genus names to NCBI names.
# Reason: our data uses GTDB taxonomy and NJC19 uses NCBI names. In GTDB some species were moved
# to a new genus (e.g. Bacteroides vulgatus -> Phocaeicola vulgatus). Without this table they would not be mapped.
# The table is written by hand, only for common gut genera, so every row can be checked.
# The conversion is used only if the new name exists in NJC19; otherwise the species stays unmapped.
GTDB_TO_NCBI_GENUS = {
    'Phocaeicola': 'Bacteroides',
    'Mediterraneibacter': 'Ruminococcus',
    'Agathobacter': 'Eubacterium',          # Agathobacter rectalis = Eubacterium rectale
    'Lachnospira': 'Eubacterium',           # Lachnospira eligens = Eubacterium eligens
    'Enterocloster': 'Clostridium',         # Enterocloster bolteae = Clostridium bolteae
    'Thomasclavelia': 'Clostridium',        # Thomasclavelia ramosa = Clostridium ramosum
    'Erysipelatoclostridium': 'Clostridium',
    'Hungatella': 'Clostridium',
    'Lacrimispora': 'Clostridium',
    'Faecalimonas': 'Ruminococcus',
    'Segatella': 'Prevotella',
    'Limosilactobacillus': 'Lactobacillus',
    'Lactiplantibacillus': 'Lactobacillus',
    'Lacticaseibacillus': 'Lactobacillus',
    'Ligilactobacillus': 'Lactobacillus',
    'Latilactobacillus': 'Lactobacillus',
}

# DECISION 1b: species-level conversions, where the epithet changed and not only the genus.
# Reason: these are key gut species (butyrate producers) that NJC19 knows by the old name; a genus-only conversion misses them.
GTDB_TO_NCBI_SPECIES = {
    'Agathobacter rectalis': 'Eubacterium rectale',
    'Bariatricus comes': 'Coprococcus comes',
    'Ruminiclostridium siraeum': 'Eubacterium siraeum',
}

# DECISION 2: which activity types become edges.
# Reason: "(-)" in NJC19 means the literature shows the activity does *not* happen. That is not a link, so it is not an edge
# (it is kept only in a separate column of the raw activities file, for checking).
# "Macromolecule degradation" is excluded because macromolecules (starch, mucin, ...) are not measured in our data.
ACTIVITY_FLAGS = {
    'Production (export)': (1, 0),
    'Consumption (import)': (0, 1),
    'Consumption (import), Production (export)': (1, 1),
}


# ---------------------------------------------------------------------------------------------
def load_njc19(zip_path):
    """Read the three JSON files from the zip."""
    with zipfile.ZipFile(zip_path) as z:
        def rd(name):
            return json.loads(z.read(name).decode('utf-8'))
        return rd('NJC19_network.json'), rd('NJC19_organism.json'), rd('NJC19_compound.json')


def norm_species(s):
    """Normalize a species name for matching: lower case, single spaces, no square brackets ([Eubacterium] -> eubacterium)."""
    s = s.replace('[', '').replace(']', '')
    return re.sub(r'\s+', ' ', s).strip().lower()


def gtdb_species_name(col):
    """
    Extract the species name from a full GTDB column name and remove GTDB suffixes.
    'd__..;g__Blautia_A;s__Blautia_A faecis' -> 'Blautia faecis'
    DECISION 3: remove suffixes such as _A/_G (Blautia_A -> Blautia).
    Reason: GTDB splits one NCBI genus into several suffixed genera. In NCBI (and NJC19) it is one genus.
    """
    m = re.search(r's__([^;]+)$', col)
    if not m:
        return None
    name = m.group(1).strip()
    parts = name.split(' ')
    if len(parts) < 2:
        return None
    genus = re.sub(r'_[A-Z]+$', '', parts[0])
    epithet = re.sub(r'_[A-Z]+$', '', parts[1])
    # DECISION 4: unnamed species (e.g. 'sp900548245') are not mapped - they have no NJC19 entry.
    if re.match(r'^sp\d+', epithet):
        return None
    return f'{genus} {epithet}'


def build_species_index(organisms):
    """Dict: normalized name (official name or synonym) -> official NJC19 name. Microbial species only."""
    idx = {}
    for name, info in organisms.items():
        if info.get('type') != 'microbial species':
            continue
        idx.setdefault(norm_species(name), name)
        for syn in info.get('synonym', []) or []:
            idx.setdefault(norm_species(syn), name)
    return idx


def map_species(col, sp_index):
    """Returns (NJC19 name, match type) or (None, reason)."""
    name = gtdb_species_name(col)
    if name is None:
        return None, 'no_species_name'
    key = norm_species(name)
    if key in sp_index:
        return sp_index[key], 'exact_or_synonym'
    if name in GTDB_TO_NCBI_SPECIES:
        key1 = norm_species(GTDB_TO_NCBI_SPECIES[name])
        if key1 in sp_index:
            return sp_index[key1], f'gtdb_species_rename:{name}->{GTDB_TO_NCBI_SPECIES[name]}'
    genus, epithet = name.split(' ', 1)
    if genus in GTDB_TO_NCBI_GENUS:
        key2 = norm_species(f'{GTDB_TO_NCBI_GENUS[genus]} {epithet}')
        if key2 in sp_index:
            return sp_index[key2], f'gtdb_rename:{genus}->{GTDB_TO_NCBI_GENUS[genus]}'
    return None, 'not_in_njc19'


# ---------------------------------------------------------------------------------------------
def norm_compound(s):
    """
    Normalize a compound name for name matching (only when there is no KEGG id).
    DECISION 5: remove stereo prefixes (L-, D-) and treat 'X acid' as 'X-ate' (acetic acid = acetate).
    Reason: these are the same molecule (ionized / not ionized), and gut measurements do not distinguish them.
    """
    s = str(s).lower().strip()
    s = re.sub(r'^(l|d|dl)-', '', s)
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'ic acid$', 'ate', s)
    return s


def build_compound_index(compounds):
    """Two dicts: KEGG -> NJC19 compound, and normalized name -> NJC19 compound. Small molecules only."""
    by_kegg, by_name = {}, {}
    for key, info in compounds.items():
        if info.get('type') != 'small molecule':
            continue
        for k in info.get('KEGG compound identifier', []) or []:
            if k:
                by_kegg.setdefault(k.strip(), key)
        for n in info.get('name', []) or []:
            by_name.setdefault(norm_compound(n), key)
        by_name.setdefault(norm_compound(key), key)
    return by_kegg, by_name


def metabolite_name_candidates(col, row):
    """
    Candidate names for a metabolite, in order: Compound.Name from the map file, then the column name without
    the technical prefix (NMR_, BA_Metabolites_, C00158_, 'HILIC-pos_Cluster_0152: ', HILp_TF55__).
    """
    cands = []
    if row is not None and isinstance(row.get('Compound.Name'), str):
        cands.append(row['Compound.Name'])
    c = col
    c = re.sub(r'^.*?:\s*', '', c) if ':' in c else c
    c = re.sub(r'^(NMR_|BA_Metabolites_|SCFA_|C\d{5}_|[A-Za-z]+_TF\d+__)', '', c)
    cands.append(c)
    return cands


def map_metabolite(col, row, by_kegg, by_name):
    """
    DECISION 6: match by KEGG id first, and by name only if there is no KEGG match.
    Reason: a KEGG id is unique and therefore more precise. Name matches are marked separately so they can be checked.
    """
    kegg = None
    if row is not None and isinstance(row.get('KEGG'), str) and row['KEGG'].strip():
        kegg = row['KEGG'].strip()
    if kegg is None:
        m = re.match(r'^(C\d{5})', col)
        kegg = m.group(1) if m else None
    if kegg and kegg in by_kegg:
        return by_kegg[kegg], 'kegg', kegg
    for n in metabolite_name_candidates(col, row):
        k = norm_compound(n)
        if k in by_name:
            return by_name[k], 'name', kegg
    return None, 'not_in_njc19', kegg


# ---------------------------------------------------------------------------------------------
def read_columns(path):
    """Header row only - no need to load the values."""
    return list(pd.read_csv(path, sep='\t', nrows=0).columns[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='folder with the six datasets (species.tsv, mtb.tsv, mtb.map.tsv)')
    ap.add_argument('--njc19', required=True, help='path to NJC19_network_data_and_code.zip')
    ap.add_argument('--out', required=True, help='output folder')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    network, organisms, compounds = load_njc19(a.njc19)
    sp_index = build_species_index(organisms)
    by_kegg, by_name = build_compound_index(compounds)

    # --- 0. raw NJC19 activity table (including negative ones), for manual checking
    raw = pd.DataFrame([{'njc19_id': k, 'species': v['Species'],
                         'compound': v['Small-molecule metabolite or macromolecule'],
                         'activity': v['Metabolic activity'],
                         'n_refs': len(v['Ref. #']) if isinstance(v['Ref. #'], list) else 1,
                         'genus_level_evidence_only': all('(G)' in str(r) for r in
                                                          (v['Ref. #'] if isinstance(v['Ref. #'], list) else [v['Ref. #']]))}
                        for k, v in network.items()])
    raw.to_csv(os.path.join(a.out, 'njc19_activities_raw.csv'), index=False)

    # --- 1. positive activities: (species, compound) -> produces / consumes
    act = defaultdict(lambda: [0, 0, 0, False])  # produces, consumes, n_refs, genus_only
    for _, r in raw.iterrows():
        if r['activity'] not in ACTIVITY_FLAGS:
            continue
        p, c = ACTIVITY_FLAGS[r['activity']]
        e = act[(r['species'], r['compound'])]
        e[0] |= p
        e[1] |= c
        e[2] += r['n_refs']
        e[3] = r['genus_level_evidence_only']

    sp_rows, mt_rows, edge_rows, cov_rows = [], [], [], []
    for ds in DATASETS:
        d = os.path.join(a.data, ds)
        sp_cols = read_columns(os.path.join(d, 'species.tsv'))
        mt_cols = read_columns(os.path.join(d, 'mtb.tsv'))
        mp = pd.read_csv(os.path.join(d, 'mtb.map.tsv'), sep='\t', dtype=str)
        mp = mp.drop_duplicates('Compound').set_index('Compound')

        # --- 2. species mapping
        sp_map = {}
        for col in sp_cols:
            hit, how = map_species(col, sp_index)
            sp_rows.append({'dataset': ds, 'species_column': col, 'gtdb_name': gtdb_species_name(col),
                            'njc19_species': hit, 'match': how})
            if hit:
                sp_map[col] = hit

        # --- 3. metabolite mapping
        mt_map = {}
        for col in mt_cols:
            row = mp.loc[col].to_dict() if col in mp.index else None
            hit, how, kegg = map_metabolite(col, row, by_kegg, by_name)
            mt_rows.append({'dataset': ds, 'metabolite_column': col, 'kegg': kegg,
                            'njc19_compound': hit, 'match': how})
            if hit:
                mt_map[col] = hit

        # --- 4. edges. DECISION 7: edges are built only within a dataset, between columns that exist in it.
        # Reason: in the GRAPE graph each dataset has its own feature nodes,
        # so an edge has to point to a specific column of a specific dataset.
        n_e = 0
        for scol, sname in sp_map.items():
            for mcol, cname in mt_map.items():
                e = act.get((sname, cname))
                if e is None:
                    continue
                edge_rows.append({'dataset': ds, 'species_column': scol, 'metabolite_column': mcol,
                                  'njc19_species': sname, 'njc19_compound': cname,
                                  'produces': e[0], 'consumes': e[1], 'n_refs': e[2],
                                  'genus_level_evidence_only': e[3]})
                n_e += 1

        cov_rows.append({'dataset': ds,
                         'n_species': len(sp_cols), 'species_mapped': len(sp_map),
                         'species_mapped_pct': round(100 * len(sp_map) / len(sp_cols), 1),
                         'n_metabolites': len(mt_cols), 'metabolites_mapped': len(mt_map),
                         'metabolites_mapped_pct': round(100 * len(mt_map) / len(mt_cols), 1),
                         'n_edges': n_e,
                         'species_with_edge': len({r['species_column'] for r in edge_rows if r['dataset'] == ds}),
                         'metabolites_with_edge': len({r['metabolite_column'] for r in edge_rows if r['dataset'] == ds})})

    pd.DataFrame(sp_rows).to_csv(os.path.join(a.out, 'njc19_species_map.csv'), index=False)
    pd.DataFrame(mt_rows).to_csv(os.path.join(a.out, 'njc19_metabolite_map.csv'), index=False)
    pd.DataFrame(edge_rows).to_csv(os.path.join(a.out, 'njc19_edges.csv'), index=False)
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(os.path.join(a.out, 'njc19_coverage.csv'), index=False)
    print(cov.to_string(index=False))
    print(f'\ntotal edges: {len(edge_rows)}. files written to {a.out}')


if __name__ == '__main__':
    main()
