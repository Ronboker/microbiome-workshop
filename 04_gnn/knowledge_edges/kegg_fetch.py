"""
kegg_fetch.py  -  needs internet access to rest.kegg.jp (e.g. run it in Colab)
==========================================================================================
Downloads two raw files from the KEGG REST API (https://rest.kegg.jp); it does not build edges yet:
  1. kegg_compound_pathway.csv  - for each KEGG id of our metabolites: the pathways it appears in.
  2. kegg_species_pathway.csv   - for each of our species found in KEGG: the pathways in its genome.
  + kegg_species_match.csv      - how each species was matched to a KEGG organism code (for checking).

The edges themselves are built by build_kegg_edges.py from these files, offline.
The split is on purpose: KEGG is queried once, and the edge building can be rerun and changed without downloading again.

Usage (build_njc19_edges.py must be in the same folder):
  python kegg_fetch.py --data <data folder> --out kegg_raw
Then download the kegg_raw folder and put it next to this script.

Expected run time: 3-5 minutes (KEGG allows at most 3 requests per second, so there is a pause between requests).
"""
import argparse
import os
import re
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# same GTDB name cleaning and conversion tables as for NJC19, so the mapping is consistent between the two sources
from build_njc19_edges import DATASETS, GTDB_TO_NCBI_GENUS, GTDB_TO_NCBI_SPECIES, gtdb_species_name, read_columns

BASE = 'https://rest.kegg.jp'
SLEEP = 0.4          # DECISION K1: 0.4 s between requests - below KEGG's limit (3 per second)
MAX_STRAINS = 3      # DECISION K2: up to 3 strains per species, pathways merged.
                     # Reason: KEGG has several strains per species with slightly different genomes; one strain may miss pathways,
                     # and all strains would be hundreds of requests. 3 is a compromise.


def get(path):
    """One KEGG request with 3 retries. Returns the text, or '' if there is no result (404)."""
    for attempt in range(3):
        r = requests.get(f'{BASE}/{path}', timeout=60)
        time.sleep(SLEEP)
        if r.status_code == 200:
            return r.text
        if r.status_code == 404:
            return ''
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def our_kegg_ids(data_dir):
    """All KEGG ids of the metabolites in the six datasets (from mtb.map.tsv, or from the start of the column name)."""
    ids = set()
    for ds in DATASETS:
        d = os.path.join(data_dir, ds)
        mp = pd.read_csv(os.path.join(d, 'mtb.map.tsv'), sep='\t', dtype=str)
        if 'KEGG' in mp.columns:
            ids |= {k.strip() for k in mp['KEGG'].dropna() if re.match(r'^C\d{5}$', k.strip())}
        for c in read_columns(os.path.join(d, 'mtb.tsv')):
            m = re.match(r'^(C\d{5})', c)
            if m:
                ids.add(m.group(1))
    return sorted(ids)


def our_species_names(data_dir):
    """Our species names after GTDB cleaning, plus the NCBI name when there is a conversion."""
    names = {}
    for ds in DATASETS:
        for c in read_columns(os.path.join(data_dir, ds, 'species.tsv')):
            n = gtdb_species_name(c)
            if not n:
                continue
            alts = [n]
            if n in GTDB_TO_NCBI_SPECIES:
                alts.append(GTDB_TO_NCBI_SPECIES[n])
            g, ep = n.split(' ', 1)
            if g in GTDB_TO_NCBI_GENUS:
                alts.append(f'{GTDB_TO_NCBI_GENUS[g]} {ep}')
            names[n] = alts
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='kegg_raw')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---- 1. metabolite -> pathways. One request returns all compound<->pathway links in KEGG.
    print('fetching compound -> pathway ...')
    txt = get('link/pathway/compound')
    cp = [l.split('\t') for l in txt.strip().split('\n') if l]
    cp = pd.DataFrame(cp, columns=['compound', 'pathway'])
    cp['compound'] = cp['compound'].str.replace('cpd:', '', regex=False)
    cp['pathway'] = cp['pathway'].str.replace('path:', '', regex=False)
    ours = our_kegg_ids(a.data)
    cp = cp[cp['compound'].isin(ours)]
    cp.to_csv(os.path.join(a.out, 'kegg_compound_pathway.csv'), index=False)
    print(f'  {cp.compound.nunique()} of our {len(ours)} KEGG ids are in at least one pathway')

    # ---- 2. list of KEGG organisms (code, full name)
    print('fetching the organism list ...')
    txt = get('list/organism')
    orgs = []
    for l in txt.strip().split('\n'):
        p = l.split('\t')
        if len(p) >= 4 and ('Bacteria' in p[3] or 'Archaea' in p[3]):
            # DECISION K3: species name = first two words of the organism name (without the strain)
            sp = ' '.join(re.sub(r'[\[\]]', '', p[2]).split()[:2])
            orgs.append({'org_code': p[1], 'org_name': p[2], 'species': sp})
    orgs = pd.DataFrame(orgs)

    # ---- 3. match our species to organism codes and fetch the pathways of each
    names = our_species_names(a.data)
    match_rows, sp_rows = [], []
    by_species = orgs.groupby(orgs['species'].str.lower())
    groups = {k: g for k, g in by_species}
    for i, (ours_name, alts) in enumerate(sorted(names.items())):
        hit = None
        for alt in alts:
            if alt.lower() in groups:
                hit = (alt, groups[alt.lower()].head(MAX_STRAINS))
                break
        if hit is None:
            match_rows.append({'species': ours_name, 'kegg_species': None, 'org_codes': None})
            continue
        alt, g = hit
        codes = g['org_code'].tolist()
        match_rows.append({'species': ours_name, 'kegg_species': alt, 'org_codes': ';'.join(codes)})
        paths = set()
        for code in codes:
            t = get(f'list/pathway/{code}')
            for l in t.strip().split('\n'):
                if l:
                    pid = l.split('\t')[0].replace('path:', '')
                    # DECISION K4: turn an organism-specific pathway (eco00010) into the generic one (map00010),
                    # so it can be compared with the metabolites' pathways.
                    paths.add('map' + re.sub(r'^[a-z]+', '', pid))
        for pth in sorted(paths):
            sp_rows.append({'species': ours_name, 'pathway': pth})
        if (i + 1) % 20 == 0:
            print(f'  {i + 1}/{len(names)} species')

    pd.DataFrame(match_rows).to_csv(os.path.join(a.out, 'kegg_species_match.csv'), index=False)
    pd.DataFrame(sp_rows).to_csv(os.path.join(a.out, 'kegg_species_pathway.csv'), index=False)
    n_hit = sum(1 for r in match_rows if r['kegg_species'])
    print(f'  {n_hit} of {len(names)} named species found in KEGG')
    print(f'files written to {a.out}')


if __name__ == '__main__':
    main()
