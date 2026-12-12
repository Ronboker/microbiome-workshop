"""Loading, cleaning and normalizing the course data.

Every notebook in the project imports this file, so all parts use exactly the same data.
The functions are the ones that were used in the Colab notebook (Copy_of_סדנה_מיקרוביום.ipynb),
moved here unchanged except for paths.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# ------------------------------------------------------------------ names
SHORT_NAMES = {                                   # for plot titles
    'ERAWIJANTARI_GASTRIC_CANCER_2020': 'Erawijantari (Gastric cancer)',
    'FRANZOSA_IBD_2019':                'Franzosa (IBD)',
    'MARS_IBS_2020':                    'Mars (IBS, longitudinal)',
    'WANG_ESRD_2020':                   'Wang (ESRD)',
    'YACHIDA_CRC_2019':                 'Yachida (CRC)',
    'iHMP_IBDMDB_2019':                 'iHMP (IBD, longitudinal)',
}
SHORT = {'ERAWIJANTARI_GASTRIC_CANCER_2020': 'Erawijantari', 'FRANZOSA_IBD_2019': 'Franzosa',
         'MARS_IBS_2020': 'Mars', 'WANG_ESRD_2020': 'Wang', 'YACHIDA_CRC_2019': 'Yachida',
         'iHMP_IBDMDB_2019': 'iHMP'}
LONGITUDINAL = ['MARS_IBS_2020', 'iHMP_IBDMDB_2019']


def short_species(col):
    """'d__Bacteria;...;s__Escherichia coli' -> 'Escherichia coli'"""
    return col.split(';')[-1].replace('s__', '')


# ------------------------------------------------------------------ loading
def load_dataset(name, raw_dir=None):
    """Metadata, species and metabolites of one dataset.
    The omics tables follow the order of the metadata; a sample without an omic gets a row of NaN."""
    d = Path(raw_dir or config.RAW_DIR) / name
    meta = pd.read_csv(d / 'metadata.tsv', sep='\t').set_index('Sample')
    sp = pd.read_csv(d / 'species.tsv', sep='\t', index_col=0)
    mtb = pd.read_csv(d / 'mtb.tsv', sep='\t', index_col=0)
    return {'meta': meta, 'sp': sp.reindex(meta.index), 'mtb': mtb.reindex(meta.index)}


def load_all(raw_dir=None):
    raw_dir = Path(raw_dir or config.RAW_DIR)
    names = sorted(n for n in os.listdir(raw_dir) if (raw_dir / n / 'species.tsv').is_file())
    return names, {n: load_dataset(n, raw_dir) for n in names}


def load_mtb_map(name, raw_dir=None):
    f = Path(raw_dir or config.RAW_DIR) / name / 'mtb.map.tsv'
    return pd.read_csv(f, sep='\t').set_index('Compound') if f.exists() else None


# ------------------------------------------------------------------ normalization
def clr(sp):
    """CLR for the microbiome. sp: samples x species, no missing rows. Pseudocount = half the smallest non-zero."""
    X = sp.fillna(0).values
    pseudo = X[X > 0].min() / 2
    L = np.log(X + pseudo)
    return pd.DataFrame(L - L.mean(axis=1, keepdims=True), index=sp.index, columns=sp.columns)


def log_z(mtb):
    """log (pseudocount = half the smallest non-zero value of each metabolite) and then z-score.
    Missing cells stay missing."""
    X = mtb.values.astype(float)
    pos = np.where(X > 0, X, np.inf)
    floor = np.min(pos, axis=0)
    floor = np.where(np.isfinite(floor), floor / 2, 1e-12)
    L = np.log(np.clip(X, floor, None))
    L = np.where(np.isnan(X), np.nan, L)
    Z = StandardScaler().fit_transform(L)                  # StandardScaler ignores NaN in fit
    return pd.DataFrame(Z, index=mtb.index, columns=mtb.columns)


def normalize_all(D, names):
    """NORM[name]['sp'] = CLR then z-score, NORM[name]['mtb'] = log + z-score (single missing cell -> 0).
    Only the samples that have the omic. Normalization is done inside each dataset."""
    NORM = {}
    for n in names:
        sp_obs = D[n]['sp'].dropna(how='all')
        mtb_obs = D[n]['mtb'].dropna(how='all')
        NORM[n] = {'sp': pd.DataFrame(StandardScaler().fit_transform(clr(sp_obs)),
                                      index=sp_obs.index, columns=sp_obs.columns),
                   'mtb': log_z(mtb_obs).fillna(0)}
    return NORM


def prevalence_filter(sp, min_prev=0.1, min_mean=1e-4):
    """Keeps species present (>0) in at least min_prev of the samples, with mean >= min_mean."""
    keep = ((sp > 0).mean() >= min_prev) & (sp.mean() >= min_mean)
    return sp.loc[:, keep]


def arcsin_sqrt(sp):
    p = sp.div(sp.sum(axis=1), axis=0)
    return np.arcsin(np.sqrt(p))


# ------------------------------------------------------------------ taxonomy
LEVELS = {'phylum': 1, 'class': 2, 'order': 3, 'family': 4, 'genus': 5, 'species': 6}


def aggregate_taxa(sp, level):
    """Sum of the relative abundance of all species at the same level (e.g. genus)."""
    names = [c.split(';')[LEVELS[level]] for c in sp.columns]
    return sp.T.groupby(names).sum().T


def taxa_tables(D, names, levels=('phylum', 'family', 'genus')):
    return {n: {lvl: aggregate_taxa(D[n]['sp'].dropna(how='all'), lvl) for lvl in levels} for n in names}


# ------------------------------------------------------------------ sample table (one-hot)
AGE_METHOD = 'fixed'
AGE_BINS = [0, 30, 45, 60, np.inf]                     # [0,30) [30,45) [45,60) [60,inf)
AGE_LABELS = ['age_<30', 'age_30-44', 'age_45-59', 'age_60+']
HEALTHY_LABELS = {'Control', 'Healthy', 'H', 'nonIBD'}  # name of the control group in each study
TIME_COLS = ['Timepoint', 'week_num']                   # time columns of the longitudinal datasets


def age_groups(age, method='fixed', bins=AGE_BINS, labels=AGE_LABELS, n_groups=4):
    """fixed: the same cut points for every dataset. quantile: the quartiles of this dataset."""
    if method == 'fixed':
        return pd.cut(age, bins=bins, labels=labels, right=False)
    if method == 'quantile':
        edges = np.unique(np.nanquantile(age, np.linspace(0, 1, n_groups + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        lo = [age.min()] + list(edges[1:-1])
        hi = list(edges[1:-1]) + [age.max()]
        q_labels = [f'age_Q{i + 1} ({a:.0f}-{b:.0f})' for i, (a, b) in enumerate(zip(lo, hi))]
        return pd.cut(age, bins=edges, labels=q_labels, right=False)
    raise ValueError(method)


def add_age_onehot(meta, method='fixed', **kw):
    """Adds Age_group, one 0/1 column per age group, and Age_missing."""
    meta = meta.copy()
    grp = age_groups(meta['Age'], method=method, **kw)
    meta['Age_group'] = grp
    onehot = pd.get_dummies(grp).astype(int).reindex(columns=grp.cat.categories, fill_value=0)
    onehot.columns = [str(c).split(' ')[0] for c in onehot.columns]   # "age_Q1 (43-51)" -> "age_Q1"
    meta = meta.join(onehot)
    meta['Age_missing'] = meta['Age'].isna().astype(int)
    return meta


def build_sample_table(meta, sp, mtb, age_method=AGE_METHOD):
    """One tidy row per sample: metadata, age groups, is_healthy, grp_*, tp_* (Mars),
    has_species / has_mtb / complete, and the number of single missing cells (Erawijantari)."""
    T = add_age_onehot(meta, method=age_method)
    T['is_healthy'] = T['Study.Group'].isin(HEALTHY_LABELS).astype(int)
    T = T.join(pd.get_dummies(T['Study.Group'], prefix='grp').astype(int))
    if 'Timepoint' in T.columns:
        T = T.join(pd.get_dummies(T['Timepoint'].astype(str), prefix='tp').astype(int))
    sp, mtb = sp.reindex(T.index), mtb.reindex(T.index)
    sp_all_nan, mtb_all_nan = sp.isna().all(axis=1), mtb.isna().all(axis=1)
    T['has_species'] = (~sp_all_nan).astype(int)
    T['has_mtb'] = (~mtb_all_nan).astype(int)
    T['complete'] = (T['has_species'] & T['has_mtb']).astype(int)
    T['sp_partial_nan'] = np.where(sp_all_nan, 0, sp.isna().sum(axis=1))
    T['mtb_partial_nan'] = np.where(mtb_all_nan, 0, mtb.isna().sum(axis=1))
    first = [c for c in ['Dataset', 'Subject', 'Study.Group', 'is_healthy', 'Age', 'Age.Units',
                         'Age_group', 'Age_missing'] + TIME_COLS if c in T.columns]
    return T[first + [c for c in T.columns if c not in first]]


def sample_tables(D, names, age_method=AGE_METHOD):
    T = {n: build_sample_table(D[n]['meta'], D[n]['sp'], D[n]['mtb'], age_method) for n in names}
    for n in names:   # sanity: every sample with a known age is in exactly one age group
        age_cols = [c for c in T[n].columns if c.startswith('age_')]
        assert (T[n].loc[T[n]['Age_missing'] == 0, age_cols].sum(axis=1) == 1).all(), n
    return T


def pooled_sample_table(T, names):
    """All datasets in one table, with a 0/1 column per dataset (ds_...). 0/1 columns that exist
    only in some datasets (e.g. grp_ESRD) get 0 in the others instead of NaN."""
    ALL = pd.concat([T[n].assign(**{f'ds_{m}': int(m == n) for m in names}) for n in names],
                    keys=names, names=['dataset'])
    onehot = [c for c in ALL.columns if c.startswith(('age_', 'grp_', 'tp_', 'ds_'))]
    ALL[onehot] = ALL[onehot].fillna(0).astype(int)
    return ALL


def age_summary(T, by_subject=True):
    """How many in each age group, per study group. by_subject=True counts people, not samples."""
    df = T.drop_duplicates('Subject') if by_subject else T
    return pd.crosstab(df['Study.Group'], df['Age_group'], margins=True, margins_name='Total', dropna=False)


def missing_status(t):
    return pd.Series(np.select([t['complete'] == 1, t['has_species'] == 1],
                               ['both', 'species only'], 'metabolites only'), index=t.index)


# ------------------------------------------------------------------ per-sample summary metrics
def summary_metrics(D, names, NORM, TAXA, T):
    """Shannon, Simpson, richness, top species share, log2 Firmicutes/Bacteroidota, metabolome PC1 and
    zero fraction, joined to the main metadata columns."""
    S = {}
    for n in names:
        sp = D[n]['sp'].dropna(how='all')
        p = sp.div(sp.sum(axis=1), axis=0)
        shannon = -(p * np.log(p.where(p > 0))).sum(axis=1)
        pc1 = PCA(n_components=1).fit_transform(NORM[n]['mtb'])[:, 0]
        ph = TAXA[n]['phylum']
        firm = ph[[c for c in ph.columns if c.startswith('p__Firmicutes')]].sum(axis=1)
        bact = ph[[c for c in ph.columns if c.startswith('p__Bacteroidota')]].sum(axis=1)
        eps = 1e-6
        s = pd.DataFrame({'shannon': shannon, 'simpson': 1 - (p ** 2).sum(axis=1),
                          'richness': (sp > 0).sum(axis=1), 'top_species_share': p.max(axis=1),
                          'log2_F_B_ratio': np.log2((firm + eps) / (bact + eps))})
        mtb_raw = D[n]['mtb'].dropna(how='all')
        m = pd.DataFrame({'mtb_PC1': pc1, 'mtb_zero_frac': (mtb_raw == 0).mean(axis=1)},
                         index=NORM[n]['mtb'].index)
        s = s.join(m, how='outer')
        cols = [c for c in ['Subject', 'Study.Group', 'is_healthy', 'Age', 'Age_group', 'Timepoint', 'week_num']
                if c in T[n].columns]
        S[n] = T[n][cols].join(s)
    return S


# ------------------------------------------------------------------ complete samples / pooled species
def complete_samples(D, T, names):
    """Only the samples with both omics; a single missing cell -> 0 (Erawijantari)."""
    out = {}
    for n in names:
        c = T[n]['complete'] == 1
        out[n] = {'meta': D[n]['meta'][c], 'sp': D[n]['sp'][c].fillna(0), 'mtb': D[n]['mtb'][c].fillna(0)}
    return out


def shared_species(D, names):
    return sorted(set.intersection(*[set(D[n]['sp'].columns) for n in names]))


def pooled_species(D, T, names):
    """Species shared by all datasets, every observed sample: raw, CLR (inside each dataset), and CLR
    centered per dataset (a simple batch correction). Also the union of all species (NaN = not in that dataset)."""
    shared = shared_species(D, names)
    obs = {n: D[n]['sp'].dropna(how='all') for n in names}
    RAW = pd.concat([obs[n][shared] for n in names], keys=names, names=['dataset', 'Sample'])
    CLR = pd.concat([clr(obs[n])[shared] for n in names], keys=names, names=['dataset', 'Sample'])
    CENT = CLR - CLR.groupby(level='dataset').transform('mean')
    ds = np.array([SHORT_NAMES.get(n, n) for n in RAW.index.get_level_values('dataset')])
    healthy = np.concatenate([T[n].loc[obs[n].index, 'is_healthy'].values for n in names])
    UNION = pd.concat([obs[n] for n in names], keys=names, names=['dataset', 'Sample'])
    return dict(shared=shared, RAW=RAW, CLR=CLR, CENT=CENT, ds=ds, healthy=healthy, UNION=UNION)


# ------------------------------------------------------------------ KEGG ids of the metabolite columns
def kegg_of(n, D, raw_dir=None):
    """KEGG id per metabolite column: from mtb.map.tsv, else from the start of the name (C00158_Citrate).
    A duplicated KEGG id keeps only the first column."""
    mp = pd.read_csv(Path(raw_dir or config.RAW_DIR) / n / 'mtb.map.tsv', sep='\t')
    mp = mp.drop_duplicates('Compound').set_index('Compound')
    out = {}
    for c in D[n]['mtb'].columns:
        k = mp['KEGG'].get(c, np.nan) if 'KEGG' in mp.columns else np.nan
        if not isinstance(k, str):
            m = re.match(r'^(C\d{5})', str(c))
            k = m.group(1) if m else np.nan
        if isinstance(k, str) and k not in out.values():
            out[c] = k
    return pd.Series(out, dtype=object)
