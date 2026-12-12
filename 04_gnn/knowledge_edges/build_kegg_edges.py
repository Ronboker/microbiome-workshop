"""
build_kegg_edges.py
===================
Builds species <-> metabolite edges from the raw files that kegg_fetch.py downloaded from KEGG (offline).

Rule: an edge between a species and a metabolite if at least one pathway appears both in the species' genome and
in the metabolite's pathway list. Weight = number of shared pathways.

Note the weakness of this source (unlike NJC19): KEGG says the species *has genes* of a pathway the metabolite
takes part in, not that the species actually produces or consumes it. So these edges are dense and less specific.

Usage:
  python build_kegg_edges.py --data <data folder> --kegg kegg_raw --out out
"""
import argparse
import os
import re

import pandas as pd

from build_njc19_edges import DATASETS, gtdb_species_name, read_columns

# DECISION K5: remove KEGG's global overview maps (map01100 Metabolic pathways, map01110,
# map01120, map01200, etc. - everything starting with map011 or map012).
# Reason: these maps contain almost every metabolite and almost every bacterium, so without removing them almost
# every species would be linked to almost every metabolite, and an edge would mean nothing.
GLOBAL_MAPS = re.compile(r'^map01[12]\d\d$')

# DECISION K6: a metabolite in more than MAX_PATHWAYS pathways gets no edges (e.g. ATP, water, CO2).
# Reason: such hub metabolites take part in everything and would connect all species. The threshold was set in advance, not tuned.
MAX_PATHWAYS = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--kegg', required=True, help='folder created by kegg_fetch.py')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cp = pd.read_csv(os.path.join(a.kegg, 'kegg_compound_pathway.csv'))
    sp = pd.read_csv(os.path.join(a.kegg, 'kegg_species_pathway.csv'))
    cp = cp[~cp['pathway'].str.match(GLOBAL_MAPS)]
    sp = sp[~sp['pathway'].str.match(GLOBAL_MAPS)]

    n_path = cp.groupby('compound')['pathway'].nunique()
    hubs = set(n_path[n_path > MAX_PATHWAYS].index)
    cp = cp[~cp['compound'].isin(hubs)]
    cpd_paths = cp.groupby('compound')['pathway'].apply(set).to_dict()
    sp_paths = sp.groupby('species')['pathway'].apply(set).to_dict()

    edges, cov = [], []
    for ds in DATASETS:
        d = os.path.join(a.data, ds)
        sp_cols = read_columns(os.path.join(d, 'species.tsv'))
        mt_cols = read_columns(os.path.join(d, 'mtb.tsv'))
        mp = pd.read_csv(os.path.join(d, 'mtb.map.tsv'), sep='\t', dtype=str).drop_duplicates('Compound').set_index('Compound')

        # metabolite -> KEGG (same rule as the pipeline: first from the map file, then from the start of the column name)
        mt_kegg = {}
        for c in mt_cols:
            k = mp['KEGG'].get(c) if 'KEGG' in mp.columns and c in mp.index else None
            if not isinstance(k, str) or not k.strip():
                m = re.match(r'^(C\d{5})', c)
                k = m.group(1) if m else None
            if k and k.strip() in cpd_paths:
                mt_kegg[c] = k.strip()

        sp_name = {c: gtdb_species_name(c) for c in sp_cols}
        sp_name = {c: n for c, n in sp_name.items() if n in sp_paths}

        n_e = 0
        for sc, sn in sp_name.items():
            for mc, k in mt_kegg.items():
                shared = sp_paths[sn] & cpd_paths[k]
                if shared:
                    edges.append({'dataset': ds, 'species_column': sc, 'metabolite_column': mc,
                                  'kegg_compound': k, 'n_shared_pathways': len(shared),
                                  'shared_pathways': ';'.join(sorted(shared))})
                    n_e += 1
        n_pairs = len(sp_name) * len(mt_kegg)
        cov.append({'dataset': ds, 'n_species': len(sp_cols), 'species_in_kegg': len(sp_name),
                    'n_metabolites': len(mt_cols), 'metabolites_in_kegg': len(mt_kegg),
                    'n_edges': n_e,
                    # density: share of possible pairs that got an edge. Close to 100% means the edges are not informative.
                    'density_pct': round(100 * n_e / n_pairs, 1) if n_pairs else 0.0})

    pd.DataFrame(edges).to_csv(os.path.join(a.out, 'kegg_edges.csv'), index=False)
    cov = pd.DataFrame(cov)
    cov.to_csv(os.path.join(a.out, 'kegg_coverage.csv'), index=False)
    print(f'metabolites removed as hubs (>{MAX_PATHWAYS} pathways): {sorted(hubs)}')
    print(cov.to_string(index=False))


if __name__ == '__main__':
    main()
