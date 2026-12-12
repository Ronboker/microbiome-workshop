# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק 1: עיבוד הדאטה ויצירת `final_data`
#
# המחברת קוראת את הדאטה הגולמי של הקורס (`data/raw`), בודקת אותו, מנרמלת, בונה טבלאות עזר
# ושומרת את כל התוצרים ל-`data/final_data`. שאר החלקים (אקספלורציה, השוואת מודלים, GNN) משתמשים
# באותן פונקציות מתוך `data_utils.py` ו-`analysis_utils.py`.
#
# | סעיף | מה | תוצר |
# |---|---|---|
# | 1 | טעינה ובדיקת תקינות: מבנה החוסרים, תאים בודדים חסרים, נבדקים | טבלאות בדיקה |
# | 2 | טבלת דגימות: גיל, קבוצת מחקר וזמן כעמודות 0/1 | `sample_table.csv` |
# | 3 | נרמול: CLR למינים, log + z-score למטבולום, ובדיקת ההטיה לפני ואחרי | `species_clr.csv`, `mtb_log_z.csv` |
# | 4 | איחוד טקסונומי, prevalence ו-arcsine sqrt | `*_abundance.csv` |
# | 5 | מדדי סיכום לכל דגימה (diversity, F/B, PC1 של המטבולום) | `sample_summary_metrics.csv` |
# | 6 | טבלאות מאוחדות של כל הדאטהסטים (מינים משותפים, איחוד) | `all_datasets_*.csv` |
# | 7 | הדגימות המלאות וה-ground truth (2 PCs) | `ground_truth_pcs.csv` |
#
# </div>

# %%
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import skew
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
sys.path[:0] = [str(HERE), str(HERE.parent)]
if 'ipykernel' not in sys.modules:              # run as a script: figures only go to files
    import matplotlib
    matplotlib.use('Agg')
import config
import data_utils as du
import analysis_utils as au
from analysis_utils import display

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200, 'display.max_columns', 40)
RES = au.Results(HERE / 'results')
FINAL = config.FINAL_DIR
FINAL.mkdir(parents=True, exist_ok=True)
WRITTEN = []


def save_final(df, *parts, index=True):
    path = FINAL.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    WRITTEN.append(path)


print('raw data :', config.RAW_DIR)
print('final    :', FINAL)

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 1. טעינה ובדיקת תקינות
#
# בכל דאטהסט ל-~40% מהדגימות חסר omic שלם (שורה של NaN). ב-Erawijantari יש בנוסף תאים בודדים
# חסרים בתוך שורות שנמדדו (`Partial rows`), ובהמשך הם מקבלים 0. בשני הדאטהסטים האורכיים יש כמה דגימות לכל נבדק.
#
# </div>

# %%
NAMES, D = du.load_all()
print('datasets:', NAMES)

rows = []
for n in NAMES:
    sp, mtb, meta = D[n]['sp'], D[n]['mtb'], D[n]['meta']
    sp_miss, mtb_miss = sp.isna().all(axis=1), mtb.isna().all(axis=1)
    per_subj = meta.groupby('Subject').size()
    rows.append({'Dataset': du.SHORT_NAMES[n], 'Samples': len(meta), 'Subjects': len(per_subj),
                 'Samples/subject max': int(per_subj.max()),
                 'Species': sp.shape[1], 'Metabolites': mtb.shape[1],
                 'Complete': int((~sp_miss & ~mtb_miss).sum()),
                 'Complete (%)': round(100 * (~sp_miss & ~mtb_miss).mean()),
                 'Missing species': int(sp_miss.sum()), 'Missing metabolites': int(mtb_miss.sum()),
                 'Both missing': int((sp_miss & mtb_miss).sum()),
                 'Partial rows': int(((sp.isna().any(axis=1) & ~sp_miss) | (mtb.isna().any(axis=1) & ~mtb_miss)).sum()),
                 'Species rows sum to 1': bool(np.allclose(sp.dropna(how='all').sum(axis=1), 1, atol=1e-3)),
                 'Metadata = omics index': bool(sp.index.equals(meta.index) and mtb.index.equals(meta.index))})
VALID = pd.DataFrame(rows).set_index('Dataset')
RES.table(VALID, 'data_validation')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ### סקאלות הפיצ'רים
# המינים הם relative abundance (כל שורה סוכמת ל-1). המטבולום בסקאלות שונות לגמרי בין הדאטהסטים, כי כל מחקר
# מדד בפלטפורמה אחרת, ולכן אי אפשר להשוות ערכי מטבוליטים בין דאטהסטים.
#
# </div>

# %%
rows = []
for n in NAMES:
    mtb, sp = D[n]['mtb'].dropna(how='all'), D[n]['sp'].dropna(how='all')
    rows.append({'Dataset': du.SHORT_NAMES[n],
                 'mtb median': float(f'{np.nanmedian(mtb.values):.3g}'), 'mtb max': float(f'{np.nanmax(mtb.values):.3g}'),
                 'mtb zeros (%)': round(100 * (mtb == 0).mean().mean(), 1),
                 'species zeros (%)': round(100 * (sp == 0).mean().mean(), 1),
                 'species row-sum mean': round(sp.sum(axis=1).mean(), 3)})
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'feature_scales')

fig, axes = plt.subplots(2, len(NAMES), figsize=(4 * len(NAMES), 7))
for j, n in enumerate(NAMES):
    for i, (omic, color) in enumerate([('sp', 'seagreen'), ('mtb', 'steelblue')]):
        v = D[n][omic].values.ravel()
        v = v[np.isfinite(v) & (v > 0)]
        axes[i, j].hist(np.log10(v), bins=50, color=color)
        axes[i, j].set_title(f"{du.SHORT_NAMES[n]}\n{'species' if omic == 'sp' else 'metabolites'}", fontsize=9)
        axes[i, j].set_xlabel('log10(value)')
plt.suptitle('All non-zero values, log10 scale', y=1.01)
plt.tight_layout()
RES.fig('value_distributions_log10')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 2. טבלת דגימות: כל משתנה קטגוריאלי כעמודות 0/1
#
# * **קבוצת גיל:** `fixed` = אותם גבולות לכל הדאטהסטים (‎<30, 30–44, 45–59, 60+), `quantile` = רבעונים של כל דאטהסט.
# * **Study.Group** → `grp_*`, **Timepoint** (רק ב-Mars) → `tp_*`, בטבלה המאוחדת גם **Dataset** → `ds_*`.
# * `is_healthy`, `has_species`, `has_mtb`, `complete`, `Age_missing`, ומספר התאים הבודדים החסרים.
#
# שתי הגרסאות נשמרות: `sample_table.csv` (fixed, ברירת המחדל) ו-`sample_table_age_quantile.csv`.
#
# </div>

# %%
T = du.sample_tables(D, NAMES, 'fixed')
T_Q = du.sample_tables(D, NAMES, 'quantile')
for n in NAMES:
    save_final(T[n], n, 'sample_table.csv')
    save_final(T_Q[n], n, 'sample_table_age_quantile.csv')
ALL_T = du.pooled_sample_table(T, NAMES)
save_final(ALL_T, 'all_datasets_sample_table.csv')
save_final(du.pooled_sample_table(T_Q, NAMES), 'all_datasets_sample_table_age_quantile.csv')
display(T['FRANZOSA_IBD_2019'].head())

for method, TT in [('fixed', T), ('quantile', T_Q)]:
    over = pd.concat({du.SHORT[n]: du.age_summary(TT[n]) for n in NAMES}, names=['dataset', 'Study.Group'])
    RES.table(over, f'age_groups_by_study_group_{method}', show=(method == 'fixed'))

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 3. נרמול
# **מיקרוביום:** CLR ואז z-score. **מטבולום:** log (עם pseudocount לכל מטבוליט) ואז z-score.
# הנרמול נעשה בתוך כל דאטהסט בנפרד. שימו לב: ה-ground truth של הקורס משתמש ב-StandardScaler על הערכים
# **הגולמיים**, בלי לוג. הנרמול משמש לאקספלורציה וכקלט למודלים.
#
# </div>

# %%
NORM = du.normalize_all(D, NAMES)
for n in NAMES:
    save_final(NORM[n]['sp'], n, 'species_clr.csv')
    save_final(NORM[n]['mtb'], n, 'mtb_log_z.csv')

rows = []
for n in NAMES:
    sp_raw, mtb_raw = D[n]['sp'].dropna(how='all'), D[n]['mtb'].dropna(how='all')
    rows.append({'Dataset': du.SHORT_NAMES[n],
                 'Species skew - raw': round(np.nanmedian(skew(sp_raw, nan_policy='omit')), 2),
                 'Species skew - CLR': round(np.nanmedian(skew(NORM[n]['sp'])), 2),
                 'Metabolite skew - raw': round(np.nanmedian(skew(mtb_raw, nan_policy='omit')), 2),
                 'Metabolite skew - log+z': round(np.nanmedian(skew(NORM[n]['mtb'])), 2),
                 'Metabolite max |z| - raw z': round(np.nanmax(np.abs(StandardScaler().fit_transform(mtb_raw))), 1),
                 'Metabolite max |z| - log+z': round(np.abs(NORM[n]['mtb'].values).max(), 1)})
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'normalization_skew_before_after')

fig, axes = plt.subplots(2, len(NAMES), figsize=(4 * len(NAMES), 7))
for j, n in enumerate(NAMES):
    raw = D[n]['mtb'].dropna(how='all')
    m = raw.var().idxmax()
    axes[0, j].hist(raw[m].dropna(), bins=40, color='grey')
    axes[0, j].set_title(f'{du.SHORT_NAMES[n]}\nraw', fontsize=9)
    axes[1, j].hist(NORM[n]['mtb'][m], bins=40, color='steelblue')
    axes[1, j].set_title('log + z-score', fontsize=9)
    axes[1, j].set_xlabel(str(m)[:30], fontsize=8)
plt.suptitle('The most variable metabolite in each dataset, before and after normalization', y=1.01)
plt.tight_layout()
RES.fig('normalization_top_metabolite_before_after')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ### אפסים וערכי רצפה במטבולום
# ערך שקטן פי $10^4$ מהחציון של המטבוליט נחשב "רצפה" (לא זוהה) ולא מדידה. הבדיקה הזו היא הבסיס
# לאפשרות `log+detect` ב-benchmark (חלק 3).
#
# </div>

# %%
rows = []
fig, axes = plt.subplots(1, len(NAMES), figsize=(4 * len(NAMES), 3.5))
for ax, n in zip(axes, NAMES):
    X = D[n]['mtb'].dropna(how='all').values.astype(float)
    zero, floor = (X == 0), au.floor_mask(X)
    undetected = (zero | floor).mean(axis=0)
    rows.append({'Dataset': du.SHORT_NAMES[n],
                 'zero cells (%)': round(100 * zero.mean(), 1),
                 'floor cells (%)': round(100 * floor.mean(), 1),
                 'metabolites >20% zero/floor': int((undetected > 0.2).sum()),
                 'informative 0/1 columns (5-95%)': int(((undetected >= 0.05) & (undetected <= 0.95)).sum()),
                 'of': X.shape[1]})
    ok = np.isfinite(X) & (X > 0)
    v, f = np.log10(X[ok]), floor[ok]
    ax.hist([v[~f], v[f]], bins=50, stacked=True, color=['steelblue', 'red'], label=['measured', 'floor'])
    ax.set_title(du.SHORT_NAMES[n], fontsize=9); ax.set_xlabel('log10(value)'); ax.legend(fontsize=7)
plt.tight_layout()
RES.fig('metabolome_zeros_and_floor')
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'metabolome_zeros_and_floor')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 4. איחוד טקסונומי, prevalence ו-arcsine sqrt
# איחוד מינים לרמת genus / family / phylum (Le et al. 2020), וסינון לפי prevalence (MelonnPan, TAGINE).
#
# </div>

# %%
TAXA = du.taxa_tables(D, NAMES)
for n in NAMES:
    for lvl, df in TAXA[n].items():
        save_final(df, n, f'{lvl}_abundance.csv')

rows = []
for n in NAMES:
    sp = D[n]['sp'].dropna(how='all')
    row = {'Dataset': du.SHORT_NAMES[n], 'species': sp.shape[1]}
    for lvl in ['genus', 'family', 'phylum']:
        row[lvl] = TAXA[n][lvl].shape[1]
    row['zeros species (%)'] = round(100 * (sp == 0).mean().mean(), 1)
    row['zeros genus (%)'] = round(100 * (TAXA[n]['genus'] == 0).mean().mean(), 1)
    row['after prevalence>=10%'] = du.prevalence_filter(sp).shape[1]
    row['after prevalence>=25%'] = du.prevalence_filter(sp, 0.25).shape[1]
    row['median skew raw'] = round(np.nanmedian(skew(sp)), 2)
    row['median skew arcsin-sqrt'] = round(np.nanmedian(skew(du.arcsin_sqrt(sp))), 2)
    row['median skew CLR'] = round(np.nanmedian(skew(NORM[n]['sp'])), 2)
    rows.append(row)
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'taxonomic_levels_and_prevalence')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 5. מדדי סיכום לכל דגימה
# Shannon, Simpson, richness, החלק של המין הדומיננטי, log2 של היחס Firmicutes/Bacteroidota,
# PC1 של המטבולום המנורמל ואחוז האפסים במטבולום.
#
# </div>

# %%
S = du.summary_metrics(D, NAMES, NORM, TAXA, T)
for n in NAMES:
    save_final(S[n], n, 'sample_summary_metrics.csv')
display(S['MARS_IBS_2020'].head())

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 6. טבלאות מאוחדות של כל הדאטהסטים
# * `all_datasets_species_shared_raw/clr/clr_centered.csv`: רק המינים שקיימים בכל 6 הדאטהסטים. CLR מחושב בתוך כל
#   דאטהסט, ו-centered = אחרי מירכוז כל מין בתוך כל דאטהסט (תיקון batch פשוט).
# * `all_datasets_species_union_raw.csv`: כל המינים מכל הדאטהסטים. NaN = המין לא קיים בדאטהסט (סונן במקור), וזה לא 0.
#
# </div>

# %%
P = du.pooled_species(D, T, NAMES)
info = pd.DataFrame({'dataset_name': P['ds'], 'is_healthy': P['healthy']}, index=P['RAW'].index)
save_final(info.join(P['RAW']), 'all_datasets_species_shared_raw.csv')
save_final(info.join(P['CLR']), 'all_datasets_species_shared_clr.csv')
save_final(info.join(P['CENT']), 'all_datasets_species_shared_clr_centered.csv')
save_final(P['UNION'], 'all_datasets_species_union_raw.csv')
print(f"{len(P['shared'])} species shared by all datasets, {len(P['RAW'])} samples; union table {P['UNION'].shape}")

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 7. הדגימות המלאות וה-ground truth
# ה-ground truth של הקורס: מינים + מטבוליטים (ערכים גולמיים, תא חסר בודד = 0) → StandardScaler → PCA(2) →
# מרחק אוקלידי. נשמרים 2 ה-PCs של כל דגימה מלאה, כדי שכל מודל (כולל ה-GNN) יוכל לחשב את המרחקים בעצמו.
#
# </div>

# %%
COMPLETE = du.complete_samples(D, T, NAMES)
rows = []
for n in NAMES:
    sp, mtb = COMPLETE[n]['sp'], COMPLETE[n]['mtb']
    _, pcs = au.ground_truth(sp, mtb)
    pcs = pd.DataFrame(pcs, index=sp.index, columns=['PC1', 'PC2'])
    save_final(pcs, n, 'ground_truth_pcs.csv')
    rows.append({'Dataset': du.SHORT_NAMES[n], 'complete samples': len(sp),
                 'subjects': COMPLETE[n]['meta']['Subject'].nunique(), 'features': sp.shape[1] + mtb.shape[1]})
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'complete_samples')

# %% [markdown]
# ## Files written to `data/final_data`

# %%
man = pd.DataFrame([{'file': str(p.relative_to(FINAL)), 'rows': len(pd.read_csv(p, usecols=[0])),
                     'size_kb': round(p.stat().st_size / 1024)} for p in WRITTEN])
RES.table(man, 'final_data_manifest', index=False, show=False)
print(f'{len(WRITTEN)} files written to {FINAL}')
display(man.head(30))
RES.summary()
