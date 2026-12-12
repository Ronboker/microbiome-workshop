"""
build_njc19_edges.py
====================
בונה קשתות ידע ביולוגי בין מינים למטבוליטים מתוך NJC19 (Lim et al. 2020, Scientific Data),
עבור ששת הדאטה-סטים של הפרויקט. הפלט הוא קבצי CSV שאפשר לפתוח ולבדוק שורה-שורה,
ושהפייפליין של GRAPE קורא כסוג קשת נוסף.

מה הסקריפט עושה, לפי הסדר:
  1. קורא את קבצי ה-JSON של NJC19 מתוך ה-zip (בלי לחלץ לתיקייה).
  2. ממפה כל עמודת מין בדאטה שלנו (שם GTDB) לשם מין ב-NJC19 (שם NCBI).
  3. ממפה כל עמודת מטבוליט בדאטה שלנו לתרכובת ב-NJC19 (קודם לפי KEGG, אחר כך לפי שם).
  4. לכל זוג (מין, מטבוליט) ששניהם מופו ויש ביניהם פעילות ב-NJC19 - כותב קשת.
  5. כותב דוח כיסוי: כמה מהפיצ'רים שלנו בכל דאטה-סט הצלחנו למפות, וכמה קשתות יצאו.

החלטות (וההסבר לכל אחת) מסומנות ב-# DECISION בקוד, וגם נכתבות ל-njc19_decisions.md.

הרצה:
  python build_njc19_edges.py --data <תיקיית הדאטה> --njc19 <NJC19_network_data_and_code.zip> --out <תיקיית פלט>

תלויות: pandas בלבד.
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
# DECISION 1: טבלת המרה בין שמות סוגים (genus) ב-GTDB לשמות ב-NCBI.
# הסיבה: הדאטה שלנו משתמש בטקסונומיית GTDB, ו-NJC19 משתמש בשמות NCBI. ב-GTDB חלק מהמינים הועברו
# לסוג חדש (למשל Bacteroides vulgatus -> Phocaeicola vulgatus). בלי הטבלה הזו המינים האלה לא ימופו.
# הטבלה כתובה ידנית, רק עם המקרים הנפוצים במעי, כדי שיהיה אפשר לבדוק כל שורה.
# ההמרה נעשית רק אם השם החדש קיים ב-NJC19, אחרת המין נשאר לא ממופה.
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

# DECISION 1b: המרות ברמת המין, כשגם שם המין (epithet) השתנה ולא רק הסוג.
# הסיבה: אלה מינים מרכזיים במעי (יצרני בוטיראט) ש-NJC19 מכיר בשם הישן, וההמרה לפי סוג בלבד לא מוצאת אותם.
GTDB_TO_NCBI_SPECIES = {
    'Agathobacter rectalis': 'Eubacterium rectale',
    'Bariatricus comes': 'Coprococcus comes',
    'Ruminiclostridium siraeum': 'Eubacterium siraeum',
}

# DECISION 2: אילו סוגי פעילות הופכים לקשת.
# הסיבה: "(-)" ב-NJC19 פירושו שהספרות מראה שהפעילות *לא* קורית. זה לא קשר, ולכן לא נכנס כקשת
# (נשמר רק בעמודה נפרדת בקובץ הפעילויות הגולמי, לבדיקה).
# "Macromolecule degradation" לא נכנס כי המקרומולקולות (עמילן, מוצין וכו') לא נמדדות אצלנו.
ACTIVITY_FLAGS = {
    'Production (export)': (1, 0),
    'Consumption (import)': (0, 1),
    'Consumption (import), Production (export)': (1, 1),
}


# ---------------------------------------------------------------------------------------------
def load_njc19(zip_path):
    """קורא את שלושת קבצי ה-JSON מה-zip."""
    with zipfile.ZipFile(zip_path) as z:
        def rd(name):
            return json.loads(z.read(name).decode('utf-8'))
        return rd('NJC19_network.json'), rd('NJC19_organism.json'), rd('NJC19_compound.json')


def norm_species(s):
    """נרמול שם מין להשוואה: אותיות קטנות, רווח אחד, בלי סוגריים מרובעים ([Eubacterium] -> eubacterium)."""
    s = s.replace('[', '').replace(']', '')
    return re.sub(r'\s+', ' ', s).strip().lower()


def gtdb_species_name(col):
    """
    מחלץ את שם המין מעמודת GTDB מלאה ומנקה את הסיומות של GTDB.
    'd__..;g__Blautia_A;s__Blautia_A faecis' -> 'Blautia faecis'
    DECISION 3: מסירים סיומות כמו _A/_G (Blautia_A -> Blautia).
    הסיבה: GTDB מפצל סוג אחד ב-NCBI לכמה סוגים עם סיומות. ב-NCBI (וב-NJC19) זה אותו סוג.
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
    # DECISION 4: מינים בלי שם (למשל 'sp900548245') לא ממופים - אין להם רשומה ב-NJC19.
    if re.match(r'^sp\d+', epithet):
        return None
    return f'{genus} {epithet}'


def build_species_index(organisms):
    """מילון: שם מנורמל (שם רשמי או שם נרדף) -> השם הרשמי ב-NJC19. רק מינים מיקרוביאליים."""
    idx = {}
    for name, info in organisms.items():
        if info.get('type') != 'microbial species':
            continue
        idx.setdefault(norm_species(name), name)
        for syn in info.get('synonym', []) or []:
            idx.setdefault(norm_species(syn), name)
    return idx


def map_species(col, sp_index):
    """מחזיר (שם NJC19, סוג ההתאמה) או (None, סיבה)."""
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
    נרמול שם תרכובת להשוואה לפי שם (רק כשאין KEGG).
    DECISION 5: מסירים קידומות סטריאו (L-, D-), ומאחדים 'X acid' עם 'X-ate' (acetic acid = acetate).
    הסיבה: אלה אותה מולקולה בצורה המיוננת/לא מיוננת, ובמדידה במעי לא מבחינים ביניהן.
    """
    s = str(s).lower().strip()
    s = re.sub(r'^(l|d|dl)-', '', s)
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'ic acid$', 'ate', s)
    return s


def build_compound_index(compounds):
    """שני מילונים: KEGG -> תרכובת NJC19, ושם מנורמל -> תרכובת NJC19. רק מולקולות קטנות."""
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
    שמות אפשריים למטבוליט, לפי סדר עדיפות: Compound.Name מקובץ ה-map, ואז שם העמודה בלי
    הקידומת הטכנית (NMR_, BA_Metabolites_, C00158_, 'HILIC-pos_Cluster_0152: ', HILp_TF55__).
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
    DECISION 6: קודם לפי מזהה KEGG, ורק אם אין התאמה - לפי שם.
    הסיבה: KEGG הוא מזהה חד-ערכי ולכן מדויק יותר. התאמה לפי שם מסומנת בנפרד כדי שיהיה אפשר לבדוק אותה.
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
    """רק שורת הכותרת - אין צורך לטעון את כל הערכים."""
    return list(pd.read_csv(path, sep='\t', nrows=0).columns[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='תיקייה עם ששת הדאטה-סטים (species.tsv, mtb.tsv, mtb.map.tsv)')
    ap.add_argument('--njc19', required=True, help='הנתיב ל-NJC19_network_data_and_code.zip')
    ap.add_argument('--out', required=True, help='תיקיית פלט')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    network, organisms, compounds = load_njc19(a.njc19)
    sp_index = build_species_index(organisms)
    by_kegg, by_name = build_compound_index(compounds)

    # --- 0. טבלת הפעילויות הגולמית של NJC19 (כולל השליליות), לבדיקה ידנית
    raw = pd.DataFrame([{'njc19_id': k, 'species': v['Species'],
                         'compound': v['Small-molecule metabolite or macromolecule'],
                         'activity': v['Metabolic activity'],
                         'n_refs': len(v['Ref. #']) if isinstance(v['Ref. #'], list) else 1,
                         'genus_level_evidence_only': all('(G)' in str(r) for r in
                                                          (v['Ref. #'] if isinstance(v['Ref. #'], list) else [v['Ref. #']]))}
                        for k, v in network.items()])
    raw.to_csv(os.path.join(a.out, 'njc19_activities_raw.csv'), index=False)

    # --- 1. פעילויות חיוביות: (מין, תרכובת) -> produces / consumes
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

        # --- 2. מיפוי מינים
        sp_map = {}
        for col in sp_cols:
            hit, how = map_species(col, sp_index)
            sp_rows.append({'dataset': ds, 'species_column': col, 'gtdb_name': gtdb_species_name(col),
                            'njc19_species': hit, 'match': how})
            if hit:
                sp_map[col] = hit

        # --- 3. מיפוי מטבוליטים
        mt_map = {}
        for col in mt_cols:
            row = mp.loc[col].to_dict() if col in mp.index else None
            hit, how, kegg = map_metabolite(col, row, by_kegg, by_name)
            mt_rows.append({'dataset': ds, 'metabolite_column': col, 'kegg': kegg,
                            'njc19_compound': hit, 'match': how})
            if hit:
                mt_map[col] = hit

        # --- 4. קשתות. DECISION 7: קשת נבנית רק בתוך אותו דאטה-סט, בין עמודות שקיימות בו.
        # הסיבה: בגרף של GRAPE כל דאטה-סט מחזיק צמתי פיצ'ר משלו (עם קשתות שיתוף בין דאטה-סטים),
        # כך שהקשת צריכה להצביע על עמודה ספציפית בדאטה-סט ספציפי.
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
    print(f'\nסה"כ קשתות: {len(edge_rows)}. הקבצים נכתבו ל-{a.out}')


if __name__ == '__main__':
    main()
