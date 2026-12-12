"""
kegg_fetch.py  -  להרצה ב-Colab (צריך אינטרנט; מסביבת העבודה של Claude אין גישה ל-KEGG)
==========================================================================================
שולף מ-KEGG REST API (https://rest.kegg.jp) שני קבצים גולמיים, ולא בונה עדיין שום קשת:
  1. kegg_compound_pathway.csv  - לכל מזהה KEGG של מטבוליט אצלנו: באילו מסלולים (pathways) הוא מופיע.
  2. kegg_species_pathway.csv   - לכל מין אצלנו שנמצא ב-KEGG: אילו מסלולים יש בגנום שלו.
  + kegg_species_match.csv      - איך כל מין אצלנו הותאם לקוד אורגניזם ב-KEGG (לבדיקה).

את הקשתות עצמן בונה הסקריפט build_kegg_edges.py, מהקבצים האלה, בלי אינטרנט.
ההפרדה מכוונת: השליפה מ-KEGG נעשית פעם אחת, ואת הבנייה אפשר להריץ שוב ולשנות בלי לשלוף מחדש.

הרצה ב-Colab (שני הקבצים build_njc19_edges.py ו-kegg_fetch.py באותה תיקייה):
  !python kegg_fetch.py --data <תיקיית הדאטה> --out kegg_raw
ואז להוריד את תיקיית kegg_raw ולשים אותה בתיקיית project_data.

זמן ריצה משוער: 3-5 דקות (KEGG מבקש לא יותר מ-3 בקשות בשנייה, אז יש השהיה בין בקשות).
"""
import argparse
import os
import re
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# משתמשים באותו ניקוי שמות GTDB ובאותן טבלאות המרה כמו ב-NJC19, כדי שהמיפוי יהיה עקבי בין שני המקורות
from build_njc19_edges import DATASETS, GTDB_TO_NCBI_GENUS, GTDB_TO_NCBI_SPECIES, gtdb_species_name, read_columns

BASE = 'https://rest.kegg.jp'
SLEEP = 0.4          # DECISION K1: השהיה של 0.4 שניות בין בקשות - מתחת למגבלה של KEGG (3 בשנייה)
MAX_STRAINS = 3      # DECISION K2: עד 3 זנים לכל מין, ואיחוד המסלולים שלהם.
                     # הסיבה: לכל מין יש ב-KEGG כמה זנים עם גנומים שונים מעט; זן אחד עלול לפספס מסלולים,
                     # וכל הזנים יחד זה מאות בקשות. 3 זו פשרה.


def get(path):
    """בקשה אחת ל-KEGG, עם 3 ניסיונות חוזרים. מחזיר טקסט, או '' אם אין תוצאה (404)."""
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
    """כל מזהי ה-KEGG של המטבוליטים בששת הדאטה-סטים (מ-mtb.map.tsv, או מתחילת שם העמודה)."""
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
    """שמות המינים אצלנו אחרי ניקוי GTDB, וגם השם החלופי ב-NCBI אם יש המרה."""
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

    # ---- 1. מטבוליט -> מסלולים. בקשה אחת שמחזירה את כל הקישורים compound<->pathway ב-KEGG.
    print('שולף compound -> pathway ...')
    txt = get('link/pathway/compound')
    cp = [l.split('\t') for l in txt.strip().split('\n') if l]
    cp = pd.DataFrame(cp, columns=['compound', 'pathway'])
    cp['compound'] = cp['compound'].str.replace('cpd:', '', regex=False)
    cp['pathway'] = cp['pathway'].str.replace('path:', '', regex=False)
    ours = our_kegg_ids(a.data)
    cp = cp[cp['compound'].isin(ours)]
    cp.to_csv(os.path.join(a.out, 'kegg_compound_pathway.csv'), index=False)
    print(f'  {cp.compound.nunique()} מתוך {len(ours)} מזהי KEGG שלנו מופיעים במסלול אחד לפחות')

    # ---- 2. רשימת האורגניזמים ב-KEGG (קוד, שם מלא)
    print('שולף את רשימת האורגניזמים ...')
    txt = get('list/organism')
    orgs = []
    for l in txt.strip().split('\n'):
        p = l.split('\t')
        if len(p) >= 4 and ('Bacteria' in p[3] or 'Archaea' in p[3]):
            # DECISION K3: שם המין = שתי המילים הראשונות של שם האורגניזם (בלי שם הזן)
            sp = ' '.join(re.sub(r'[\[\]]', '', p[2]).split()[:2])
            orgs.append({'org_code': p[1], 'org_name': p[2], 'species': sp})
    orgs = pd.DataFrame(orgs)

    # ---- 3. התאמת המינים שלנו לקודי אורגניזם, ושליפת המסלולים של כל אחד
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
                    # DECISION K4: הופכים מסלול ספציפי לאורגניזם (eco00010) למסלול הכללי (map00010),
                    # כדי שיהיה אפשר להשוות אותו למסלולים של המטבוליטים.
                    paths.add('map' + re.sub(r'^[a-z]+', '', pid))
        for pth in sorted(paths):
            sp_rows.append({'species': ours_name, 'pathway': pth})
        if (i + 1) % 20 == 0:
            print(f'  {i + 1}/{len(names)} מינים')

    pd.DataFrame(match_rows).to_csv(os.path.join(a.out, 'kegg_species_match.csv'), index=False)
    pd.DataFrame(sp_rows).to_csv(os.path.join(a.out, 'kegg_species_pathway.csv'), index=False)
    n_hit = sum(1 for r in match_rows if r['kegg_species'])
    print(f'  {n_hit} מתוך {len(names)} מינים בעלי שם נמצאו ב-KEGG')
    print(f'הקבצים נכתבו ל-{a.out}')


if __name__ == '__main__':
    main()
