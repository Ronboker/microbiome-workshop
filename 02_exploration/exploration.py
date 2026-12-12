# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק 2: אקספלורציה - מיקרוביום ומטבולום עם omic חסר
#
# **המשימה:** בכל דאטהסט לכ-40% מהדגימות חסר המיקרוביום או המטבולום. צריך להעריך את המרחקים בין כל הדגימות,
# כאילו שני ה-omics היו קיימים. המחברת הזו מרכזת את כל האקספלורציה שהרצנו בקולב
# (`Copy_of_סדנה_מיקרוביום.ipynb` ו-`explore_colab.ipynb`, עכשיו ב-`02_project/archive`, מחוץ ל-repository).
#
# | חלק | מה |
# |---|---|
# | א | היכרות: נתונים יבשים, התפלגות המינים, מפות חום של מינים, התפלגות קבוצות המחקר |
# | ב | אקספלורציה לפי קבוצות: הרכב, diversity, זמן, PCA, PCoA + PERMANOVA |
# | ג | differential abundance (genus, מטבוליטים לפי KEGG) ועקביות בין דאטהסטים |
# | ד | קורלציות מיקרוביום-מטבולום ודמיון בתוך נבדק |
# | ה | batch effect: כל הדאטהסטים ביחד |
# | ו | בדיקות שמכוונות את המודל: ground truth, omic יחיד, מנגנון החוסר, תורמים מאותו נבדק, משקל הפיצ'רים, עקביות קורלציות, העברה Yachida → Erawijantari |
# | ז | רשתות co-occurrence (בריאים מול חולים) |
# | ח | גרפים למצגת |
#
# כל גרף נשמר ל-`results/figures` וכל טבלה ל-`results/tables`.
#
# **הרצה:** `python exploration.py` (כדקה). הקובץ בנוי מתאים (`# %%`), כך שאפשר גם להריץ אותו תא אחרי תא
# ב-VS Code / Spyder / Jupyter, או להעתיק תאים לקולב.
#
# </div>

# %%
import os
import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform
from scipy.stats import chi2_contingency, kruskal, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / '01_data_processing')]
if 'ipykernel' not in sys.modules:              # run as a script: no windows, figures only go to files
    import matplotlib
    matplotlib.use('Agg')
import config
import data_utils as du
import analysis_utils as au
from analysis_utils import display, mantel_r, permanova, pcoa, diff_abundance, ground_truth, single_modality_distance
from data_utils import clr, log_z

warnings.filterwarnings('ignore')
pd.set_option('display.width', 220, 'display.max_columns', 40)
RES = au.Results(HERE / 'results')
short_names = du.SHORT_NAMES

NAMES, D = du.load_all()
T = du.sample_tables(D, NAMES)
NORM = du.normalize_all(D, NAMES)
TAXA = du.taxa_tables(D, NAMES)
SM = du.summary_metrics(D, NAMES, NORM, TAXA, T)
COMPLETE = du.complete_samples(D, T, NAMES)
SP = {n: D[n]['sp'].dropna(how='all').rename(columns=du.short_species) for n in NAMES}
print('Loaded', len(NAMES), 'datasets from', config.RAW_DIR)

# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק א: היכרות עם הנתונים
# ## נתונים יבשים
#
# </div>

# %%
rows = []
for n in NAMES:
    meta, sp, mtb = D[n]['meta'], D[n]['sp'], D[n]['mtb']
    sp_missing, mtb_missing = sp.isna().all(axis=1), mtb.isna().all(axis=1)
    complete = ~sp_missing & ~mtb_missing
    rows.append({'Dataset': short_names[n], 'Samples': len(meta), 'Subjects (people)': meta['Subject'].nunique(),
                 'Species (features)': sp.shape[1], 'Metabolites (features)': mtb.shape[1],
                 'Samples with both omics': int(complete.sum()),
                 'Missing metabolome': int((~sp_missing & mtb_missing).sum()),
                 'Missing microbiome': int((sp_missing & ~mtb_missing).sum()),
                 'Metabolome zeros (%)': round(100 * (mtb[complete] == 0).mean().mean(), 1)})
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'A1_summary')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## התפלגות המינים
# המינים מוטים מאוד: רוב הערכים כמעט 0, ויש מעט דגימות עם ערכים קיצוניים (עד 17 סטיות תקן מהממוצע).
# הדגימות האלה עלולות לשלוט ב-PCA של ה-ground truth. בשני דאטהסטי ה-IBD הרבה דגימות נשלטות על ידי מין יחיד.
#
# </div>

# %%
rows = []
for n in NAMES:
    sp = SP[n]
    sk = sp.skew()
    z = (sp - sp.mean()) / sp.std()
    top = sp.mean().idxmax()
    rows.append({'Dataset': short_names[n], 'Median value': round(np.median(sp.values), 4),
                 'Max value': round(sp.values.max(), 2), 'Median skewness': round(sk.median(), 1),
                 'Species with skew > 3 (%)': round(100 * (sk > 3).mean()), 'Max z-score': round(z.max().max()),
                 'Most abundant species': top, 'Its mean abundance': round(sp[top].mean(), 3),
                 'Samples dominated by one species >30% (%)': round(100 * (sp.max(axis=1) > 0.3).mean(), 1)})
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'A2_species_distribution')

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, n in zip(axes.flat, NAMES):
    sp = SP[n]
    top = sp.mean().idxmax()
    ax.hist(sp[top], bins=40, color='steelblue')
    ax.axvline(sp[top].mean(), color='red', linestyle='--', label=f'mean = {sp[top].mean():.3f}')
    ax.set_title(f'{short_names[n]}\n{top}', fontsize=10)
    ax.set_xlabel('Relative abundance'); ax.set_ylabel('Number of samples'); ax.legend()
plt.suptitle('Distribution of the most abundant species in each dataset', fontsize=14)
plt.tight_layout()
RES.fig('A2_species_hist')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## מפות חום: מתאם Spearman בין 40 המינים עם השונות הגבוהה ביותר
# ב-Franzosa יש בלוק dysbiosis מול בלוק Firmicutes בריאים (ציר בריא/חולה). ב-Mars המתאמים חלשים בהרבה.
# בכל דאטהסט יש זוגות מינים מאותו genus עם ρ > 0.85, כלומר פיצ'רים כמעט כפולים.
#
# </div>

# %%
for n in ['FRANZOSA_IBD_2019', 'MARS_IBS_2020']:
    sp = SP[n]
    top40 = sp.var().sort_values(ascending=False).head(40).index
    g = sns.clustermap(sp[top40].corr(method='spearman'), cmap='RdBu_r', vmin=-1, vmax=1,
                       figsize=(12, 12), xticklabels=True, yticklabels=True)
    g.fig.suptitle(f'{short_names[n]}: Spearman correlation, top-40 variable species', y=1.02)
    g.ax_heatmap.tick_params(labelsize=7)
    RES.fig(f'A3_species_clustermap_{n}', fig=g.fig)

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## התפלגות הדגימות לפי קבוצת מחקר
# כל הדגימות, ואז רק הדגימות המלאות (שני ה-omics). ב-Erawijantari יש נבדק בריא אחד בלבד.
#
# </div>

# %%
for title, only_complete in [('all samples', False), ('complete samples only', True)]:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, n in zip(axes.flat, NAMES):
        df = T[n][T[n]['complete'] == 1] if only_complete else T[n]
        counts = df['Study.Group'].value_counts()
        sns.barplot(x=counts.index, y=counts.values, ax=ax, palette='viridis', hue=counts.index, legend=False)
        ax.set_title(f"{short_names[n]}\n({len(df)} / {len(T[n])} samples)", fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of samples'); ax.set_xlabel('Study group'); ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.tick_params(axis='x', rotation=30)
        for i, v in enumerate(counts.values):
            ax.text(i, v + counts.max() * 0.01, str(v), ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.suptitle(f'Samples per study group ({title})', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    RES.fig(f"A4_study_groups_{'complete' if only_complete else 'all'}")

# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק ב: אקספלורציה לפי קבוצות
# ## הרכב ברמת phylum לפי קבוצת מחקר
#
# </div>

# %%
all_ph = pd.concat([TAXA[n]['phylum'].mean() for n in NAMES], axis=1).mean(axis=1)
top = [c.replace('p__', '') for c in all_ph.sort_values(ascending=False).index[:6]]
colors = dict(zip(top + ['Other'], sns.color_palette('tab10', len(top) + 1)))
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for ax, n in zip(axes.flat, NAMES):
    ph = TAXA[n]['phylum'].copy()
    ph.columns = [c.replace('p__', '') for c in ph.columns]
    avg = ph.groupby(T[n].loc[ph.index, 'Study.Group']).mean().reindex(columns=top, fill_value=0)
    avg['Other'] = 1 - avg.sum(axis=1)
    avg.plot.bar(stacked=True, ax=ax, color=[colors[c] for c in avg.columns], legend=(n == NAMES[0]))
    ax.set_title(short_names[n]); ax.set_ylabel('Mean relative abundance'); ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
RES.fig('B1_phylum_composition')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## מדדי סיכום לפי קבוצות (ממוצע לכל אדם)
# Shannon לפי קבוצת גיל ולפי קבוצת מחקר, PC1 של המטבולום לפי קבוצת מחקר, ו-Shannon לאורך הזמן בדאטהסטים האורכיים.
#
# </div>

# %%
for by, color in [('Age_group', 'skyblue'), ('Study.Group', 'salmon')]:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, n in zip(axes.flat, NAMES):
        per_person = SM[n].groupby('Subject').agg({'shannon': 'mean', by: 'first'})
        g = per_person.groupby(by, observed=False)['shannon']
        avg, sem, cnt = g.mean(), g.sem(), g.size()
        ax.bar(avg.index.astype(str), avg.values, yerr=sem.values, color=color, capsize=4)
        for i, c in enumerate(cnt.values):
            ax.text(i, 0, f'n={c}', ha='center', va='bottom', fontsize=8)
        ax.set_title(short_names[n]); ax.set_ylabel('Average Shannon'); ax.tick_params(axis='x', rotation=30)
        ax.grid(True, axis='y')
    plt.suptitle(f'Shannon diversity by {by} (one value per person)'); plt.tight_layout()
    RES.fig(f"B2_shannon_by_{by.replace('.', '_')}")

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, n in zip(axes.flat, NAMES):
    sns.boxplot(data=SM[n].dropna(subset=['mtb_PC1']), x='Study.Group', y='mtb_PC1', ax=ax)
    ax.set_title(short_names[n]); ax.tick_params(axis='x', rotation=30)
plt.suptitle('Metabolome PC1 by study group'); plt.tight_layout()
RES.fig('B3_mtb_PC1_by_study_group')

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
s = SM['MARS_IBS_2020'].copy()
order = sorted([t for t in s['Timepoint'].astype(str).unique() if t.isdigit()], key=int) + ['Flare']
s['Timepoint'] = pd.Categorical(s['Timepoint'].astype(str), categories=order, ordered=True)
for grp, gg in s.groupby('Study.Group'):
    avg = gg.groupby('Timepoint', observed=False)['shannon'].mean()
    axes[0].plot(avg.index.astype(str), avg.values, marker='o', label=grp)
axes[0].set_title('Mars (IBS): by Timepoint'); axes[0].set_xlabel('Timepoint')
s = SM['iHMP_IBDMDB_2019'].copy()
s['week_bin'] = pd.cut(s['week_num'], bins=range(0, int(s['week_num'].max()) + 9, 8), right=False)
for grp, gg in s.groupby('Study.Group'):
    avg = gg.groupby('week_bin', observed=False)['shannon'].mean()
    axes[1].plot(avg.index.astype(str), avg.values, marker='o', label=grp)
axes[1].set_title('iHMP (IBD): by 8-week window'); axes[1].set_xlabel('Weeks'); axes[1].tick_params(axis='x', rotation=45)
for ax in axes:
    ax.set_ylabel('Average Shannon'); ax.legend(); ax.grid(True)
plt.tight_layout()
RES.fig('B4_longitudinal_shannon_over_time')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## בריאים מול חולים: 12 המטבוליטים שהכי מבדילים (Franzosa)
#
# </div>

# %%
name, omic = 'FRANZOSA_IBD_2019', 'mtb'
X = NORM[name][omic]
y = T[name].loc[X.index, 'is_healthy']
diff = (X[y == 0].mean() - X[y == 1].mean()).abs().sort_values(ascending=False)
fig, axes = plt.subplots(3, 4, figsize=(20, 12))
for ax, col in zip(axes.flat, diff.head(12).index):
    ax.hist(X.loc[y == 1, col], bins=30, alpha=0.6, density=True, label='Healthy')
    ax.hist(X.loc[y == 0, col], bins=30, alpha=0.6, density=True, label='Disease')
    ax.set_title(str(col).split(';')[-1][:40], fontsize=9); ax.legend(fontsize=8)
plt.suptitle(f'{short_names[name]} ({omic}, normalized): top-12 metabolites, healthy vs disease'); plt.tight_layout()
RES.fig('B5_franzosa_top12_metabolites_healthy_vs_disease')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## PCA על הדאטה המנורמל, צבוע לפי קבוצת מחקר
#
# </div>

# %%
for omic, title in [('sp', 'Microbiome (CLR)'), ('mtb', 'Metabolome (log + z)')]:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, n in zip(axes.flat, NAMES):
        X = NORM[n][omic]
        pca = PCA(n_components=2).fit(X)
        pcs = pca.transform(X)
        lab = T[n].loc[X.index, 'Study.Group'].astype(str)
        for g in sorted(lab.unique()):
            m = (lab == g).values
            ax.scatter(pcs[m, 0], pcs[m, 1], s=12, alpha=0.7, label=g)
        ev = pca.explained_variance_ratio_
        ax.set_title(short_names[n], fontsize=10)
        ax.set_xlabel(f'PC1 ({ev[0]:.0%})'); ax.set_ylabel(f'PC2 ({ev[1]:.0%})'); ax.legend(fontsize=7)
    plt.suptitle(f'{title}, colored by Study.Group'); plt.tight_layout()
    RES.fig(f'B6_pca_{omic}_by_study_group')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## PCoA על מרחקי Bray-Curtis, PERMANOVA, ומרחק ממוצע בין קבוצות
#
# </div>

# %%
BC, rows = {}, []
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, n in zip(axes.flat, NAMES):
    sp = D[n]['sp'].dropna(how='all')
    Dm = squareform(pdist(sp.values, metric='braycurtis'))
    BC[n] = pd.DataFrame(Dm, index=sp.index, columns=sp.index)
    coords, ev = pcoa(Dm)
    lab = T[n].loc[sp.index, 'Study.Group'].astype(str).values
    for g in sorted(set(lab)):
        m = lab == g
        ax.scatter(coords[m, 0], coords[m, 1], s=12, alpha=0.7, label=g)
    ax.set_title(short_names[n]); ax.set_xlabel(f'PCo1 ({ev[0]:.0%})'); ax.set_ylabel(f'PCo2 ({ev[1]:.0%})')
    ax.legend(fontsize=7)
    if len(set(lab)) > 1 and min(pd.Series(lab).value_counts()) > 1:
        f, r2, p = permanova(Dm, lab)
        rows.append({'Dataset': short_names[n], 'PERMANOVA pseudo-F': round(f, 2), 'R2': round(r2, 3), 'p': round(p, 3)})
plt.suptitle('PCoA, Bray-Curtis (microbiome)'); plt.tight_layout()
RES.fig('B7_pcoa_braycurtis')
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'B7_permanova_study_group')

rows = []
for n in NAMES:
    Dm = BC[n]
    lab = T[n].loc[Dm.index, 'Study.Group'].astype(str)
    groups = sorted(lab.unique())
    for a in groups:
        for b in groups:
            sub = Dm.loc[lab == a, lab == b].values
            rows.append({'dataset': du.SHORT[n], 'group A': a, 'group B': b,
                         'mean Bray-Curtis': sub[np.triu_indices_from(sub, 1)].mean() if a == b else sub.mean()})
BCG = pd.DataFrame(rows)
RES.table(BCG.pivot_table(index=['dataset', 'group A'], columns='group B', values='mean Bray-Curtis'),
          'B8_braycurtis_between_groups', round_=3)

# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק ג: differential abundance
# Mann-Whitney בין חולים לבריאים (ממוצע לכל אדם), עם תיקון FDR (Benjamini-Hochberg). רק דאטהסטים עם 5 נבדקים
# בריאים לפחות. genus ב-CLR; מטבוליטים ב-log+z, ומותאמים בין דאטהסטים לפי KEGG.
#
# </div>

# %%
DA_NAMES = [n for n in NAMES if T[n].drop_duplicates('Subject')['is_healthy'].sum() >= 5]
print('datasets with enough controls:', DA_NAMES)
DA_genus, rows = {}, []
for n in DA_NAMES:
    DA_genus[n] = diff_abundance(clr(TAXA[n]['genus']), T[n])
    RES.table(DA_genus[n], f'per_dataset/{n}_diff_abundance_genus', show=False)
    rows.append({'Dataset': short_names[n], 'genera q<0.05': int((DA_genus[n]['q'] < 0.05).sum()),
                 'of': len(DA_genus[n])})
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'C1_diff_abundance_genus_counts')
display(DA_genus['FRANZOSA_IBD_2019'].head(10).round(4))

score = pd.DataFrame({short_names[n]: np.sign(r['effect']) * -np.log10(r['q']) for n, r in DA_genus.items()})
sig = (pd.DataFrame({n: r['q'] for n, r in DA_genus.items()}) < 0.05).sum(axis=1)
top = sig.sort_values(ascending=False).index[:30]
plt.figure(figsize=(9, 11))
sns.heatmap(score.loc[top].rename(index=lambda s: s.replace('g__', '')), cmap='RdBu_r', center=0,
            vmin=-5, vmax=5, cbar_kws={'label': 'sign(effect) x -log10(q)'})
plt.title('Genera most often significant (red = higher in disease)'); plt.tight_layout()
RES.fig('C2_genus_consistency_heatmap')

# %%
MAP = {n: du.load_mtb_map(n) for n in NAMES}
DA_mtb, kegg_score, rows = {}, {}, []
for n in DA_NAMES:
    res = diff_abundance(NORM[n]['mtb'], T[n])
    DA_mtb[n] = res
    RES.table(res, f'per_dataset/{n}_diff_abundance_mtb', show=False)
    kegg = MAP[n]['KEGG'].reindex(res.index) if MAP[n] is not None else pd.Series(index=res.index, dtype=object)
    r = res.assign(KEGG=kegg.values).dropna(subset=['KEGG'])
    r = r.loc[r.groupby('KEGG')['p'].idxmin()].set_index('KEGG')
    kegg_score[short_names[n]] = np.sign(r['effect']) * -np.log10(r['q'])
    rows.append({'Dataset': short_names[n], 'metabolites q<0.05': int((res['q'] < 0.05).sum()),
                 'of': len(res), 'with KEGG id': len(r)})
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'C3_diff_abundance_mtb_counts')

K = pd.DataFrame(kegg_score)
RES.table(K, 'C4_mtb_kegg_consistency', show=False)
shared = K[K.notna().sum(axis=1) >= 3]
names = {}
for n, m in MAP.items():
    if m is not None:
        m = m.dropna(subset=['KEGG'])
        names.update({k: str(c).split('_', 1)[-1].split('__')[-1][:35] for c, k in zip(m.index, m['KEGG'])})
top = shared.abs().max(axis=1).sort_values(ascending=False).index[:30]
plt.figure(figsize=(9, 11))
sns.heatmap(shared.loc[top].rename(index=lambda k: f'{k} {names.get(k, "")}'), cmap='RdBu_r', center=0,
            vmin=-5, vmax=5, cbar_kws={'label': 'sign(effect) x -log10(q)'})
plt.title('Metabolites (by KEGG) found in >=3 datasets'); plt.tight_layout()
RES.fig('C4_mtb_kegg_consistency_heatmap')

# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק ד: קורלציות מיקרוביום-מטבולום ודמיון בתוך נבדק
# Spearman בין genus (CLR, prevalence ≥ 20%) למטבוליטים (log+z) על הדגימות המלאות, ו-Mantel r בין מרחקי
# המיקרוביום למרחקי המטבולום. הקשר בין שני ה-omics חלש: Mantel r ≤ 0.37 בכל הדאטהסטים.
#
# </div>

# %%
CORR, rows = {}, []
for n in NAMES:
    idx = T[n].index[T[n]['complete'] == 1]
    G = clr(TAXA[n]['genus'].loc[idx])
    M = NORM[n]['mtb'].loc[idx]
    G = G.loc[:, (TAXA[n]['genus'].loc[idx] > 0).mean() >= 0.2]
    rho = pd.concat([G.rank(), M.rank()], axis=1).corr().loc[G.columns, M.columns]
    CORR[n] = rho
    RES.table(rho, f'per_dataset/{n}_spearman_genus_x_mtb', show=False)
    flat = rho.stack()
    D_sp, D_mt = squareform(pdist(G.values)), squareform(pdist(M.values))
    rows.append({'Dataset': short_names[n], 'pairs': len(flat),
                 '|rho| > 0.3 (%)': round(100 * (flat.abs() > 0.3).mean(), 1),
                 '|rho| > 0.5 (%)': round(100 * (flat.abs() > 0.5).mean(), 1),
                 'max |rho|': round(flat.abs().max(), 2),
                 'Mantel r (microbiome vs metabolome distances)': round(mantel_r(D_sp, D_mt), 3)})
LINK = pd.DataFrame(rows).set_index('Dataset')
RES.table(LINK, 'D1_spearman_genus_x_mtb_summary')

flat = CORR['FRANZOSA_IBD_2019'].stack().rename('rho').reset_index()
flat.columns = ['genus', 'metabolite', 'rho']
RES.table(flat.reindex(flat['rho'].abs().sort_values(ascending=False).index).head(15).round(3),
          'D2_franzosa_top_pairs', index=False)

name = 'WANG_ESRD_2020'
rho = CORR[name]
r_ = rho.abs().max(axis=1).sort_values(ascending=False).index[:30]
c_ = rho.abs().max(axis=0).sort_values(ascending=False).index[:30]
g = sns.clustermap(rho.loc[r_, c_].rename(index=lambda s: s.replace('g__', ''), columns=lambda s: str(s)[:30]),
                   cmap='RdBu_r', vmin=-0.7, vmax=0.7, figsize=(14, 12), xticklabels=True, yticklabels=True)
g.fig.suptitle(f'{short_names[name]}: Spearman genus x metabolite', y=1.02)
RES.fig('D3_wang_genus_x_mtb_clustermap', fig=g.fig)

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for i, n in enumerate(du.LONGITUDINAL):
    for j, (omic, Dm) in enumerate([('Microbiome (Bray-Curtis)', BC[n]),
                                    ('Metabolome (Euclidean, log+z)',
                                     pd.DataFrame(squareform(pdist(NORM[n]['mtb'].values)),
                                                  index=NORM[n]['mtb'].index, columns=NORM[n]['mtb'].index))]):
        subj = T[n].loc[Dm.index, 'Subject'].astype(str).to_numpy(dtype=object)
        same = subj[:, None] == subj[None, :]
        iu = np.triu_indices(len(subj), 1)
        v = Dm.values[iu]
        df = pd.DataFrame({'distance': v, 'pair': np.where(same[iu], 'same person', 'different people')})
        sns.boxplot(data=df, x='pair', y='distance', ax=axes[i, j], order=['same person', 'different people'])
        w, b = v[same[iu]].mean(), v[~same[iu]].mean()
        axes[i, j].set_title(f'{short_names[n]} - {omic}\nwithin/between = {w / b:.2f}')
plt.tight_layout()
RES.fig('D4_within_vs_between_subject')

# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק ה: batch effect - כל הדאטהסטים ביחד
# מחברים את כל הדגימות על המינים המשותפים לכל 6 הדאטהסטים (CLR בתוך כל דאטהסט), לפני ואחרי מירכוז בתוך כל
# דאטהסט. PERMANOVA על מרחק אוקלידי ב-CLR (Aitchison) עם שתי תוויות: דאטהסט ובריא/חולה.
#
# </div>

# %%
P = du.pooled_species(D, T, NAMES)
ds, healthy = P['ds'], P['healthy']
print(f"{len(P['shared'])} shared species, {len(P['RAW'])} samples")
RES.table(pd.crosstab(ds, np.where(healthy == 1, 'healthy', 'case')), 'E1_dataset_x_health')

rows = []
for label, X in [('before centering', P['CLR'].values), ('after per-dataset centering', P['CENT'].values)]:
    Dm = squareform(pdist(X))
    for name_, lab in [('dataset', ds), ('healthy vs case', healthy)]:
        f, r2, p = permanova(Dm, lab, n_perm=99)
        rows.append({'data': label, 'label': name_, 'R2': round(r2, 3), 'pseudo-F': round(f, 1), 'p': p})
RES.table(pd.DataFrame(rows).set_index(['data', 'label']), 'E2_permanova_dataset_vs_disease')

views = {}
for title, X in [('PCA, CLR (before centering)', P['CLR'].values),
                 ('PCA, CLR (after per-dataset centering)', P['CENT'].values)]:
    pca = PCA(n_components=2).fit(X)
    views[title] = (pca.transform(X), pca.explained_variance_ratio_)
views['PCoA, Bray-Curtis (raw abundance)'] = pcoa(squareform(pdist(P['RAW'].values, metric='braycurtis')))
rows = []
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
for j, (title, (coords, ev)) in enumerate(views.items()):
    for i, (label_name, labels) in enumerate([('dataset', ds), ('health', np.where(healthy == 1, 'healthy', 'case'))]):
        ax = axes[i, j]
        for lab in sorted(set(labels)):
            m = labels == lab
            ax.scatter(coords[m, 0], coords[m, 1], s=6, alpha=0.5, label=lab)
        ax.set_title(f'{title}\ncolored by {label_name}', fontsize=10)
        ax.set_xlabel(f'axis 1 ({ev[0]:.0%})'); ax.set_ylabel(f'axis 2 ({ev[1]:.0%})')
        ax.legend(fontsize=7, markerscale=2)
    rows.append({'view': title, 'silhouette by dataset': round(silhouette_score(coords, ds), 3),
                 'silhouette by health': round(silhouette_score(coords, healthy), 3)})
plt.tight_layout()
RES.fig('E3_all_datasets_pca_pcoa')
RES.table(pd.DataFrame(rows).set_index('view'), 'E3_silhouette')

# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק ו: בדיקות שמכוונות את המודל
# מכאן הבדיקות קשורות ישירות למשימה. תזכורת ל-ground truth: מינים + מטבוליטים → StandardScaler → PCA(2) →
# מרחק אוקלידי, על הדגימות **המלאות** בלבד. מדד ההצלחה: Mantel r בין המרחק המשוער למרחק האמיתי.
#
# ## ו1: ה-ground truth - כמה שונות הוא מסביר ומי שולט בו
# סכום ריבועי ה-loadings של המינים בכל PC = החלק של המיקרוביום באותו PC.
#
# </div>

# %%
GT, rows = {}, []
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, n in zip(axes.flat, NAMES):
    sp, mtb, meta = COMPLETE[n]['sp'], COMPLETE[n]['mtb'], COMPLETE[n]['meta']
    D_gt, pcs = ground_truth(sp, mtb)
    GT[n] = D_gt
    pca = PCA(n_components=2).fit(StandardScaler().fit_transform(pd.concat([sp, mtb], axis=1).values))
    share_sp = (pca.components_ ** 2)[:, :sp.shape[1]].sum(axis=1)
    rows.append({'Dataset': short_names[n], 'Complete samples': len(sp),
                 'PC1 var (%)': round(100 * pca.explained_variance_ratio_[0], 1),
                 'PC2 var (%)': round(100 * pca.explained_variance_ratio_[1], 1),
                 'PC1 species share (%)': round(100 * share_sp[0]), 'PC2 species share (%)': round(100 * share_sp[1]),
                 'n species': sp.shape[1], 'n metabolites': mtb.shape[1]})
    for g in sorted(meta['Study.Group'].unique()):
        m = (meta['Study.Group'] == g).values
        ax.scatter(pcs[m, 0], pcs[m, 1], s=12, alpha=0.7, label=str(g))
    ax.set_title(f'{short_names[n]} (n={len(sp)})', fontsize=10); ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
    ax.legend(fontsize=7)
plt.suptitle('Ground-truth space'); plt.tight_layout()
RES.fig('F1_ground_truth_space')
GT_TAB = pd.DataFrame(rows).set_index('Dataset')
RES.table(GT_TAB, 'F1_ground_truth')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## ו2: כמה טוב כל omic לבד משחזר את ה-ground truth
# ה-omic עם ה-r הגבוה הוא ה-omic השולט. דגימה שחסר לה בדיוק ה-omic הזה היא המקרה הקשה.
#
# </div>

# %%
rows = []
for n in NAMES:
    D_sp, _ = single_modality_distance(COMPLETE[n]['sp'])
    D_mt, _ = single_modality_distance(COMPLETE[n]['mtb'])
    rows.append({'Dataset': short_names[n], 'Mantel r - species only': round(mantel_r(D_sp, GT[n]), 3),
                 'Mantel r - metabolites only': round(mantel_r(D_mt, GT[n]), 3)})
SINGLE = pd.DataFrame(rows).set_index('Dataset')
RES.table(SINGLE, 'F2_single_omic_vs_ground_truth')
SINGLE.plot.bar(figsize=(10, 5), rot=30, ylabel='Mantel r vs ground truth'); plt.grid(True, axis='y')
plt.tight_layout()
RES.fig('F2_single_omic_vs_ground_truth')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## ו3: האם דגימות של אותו אדם קרובות יותר גם במרחב ה-ground truth? (Mars, iHMP)
#
# </div>

# %%
rows = []
for n in du.LONGITUDINAL:
    subj = COMPLETE[n]['meta']['Subject'].astype(str).to_numpy(dtype=object)
    same = subj[:, None] == subj[None, :]
    iu = np.triu_indices(len(subj), k=1)
    D_sp, _ = single_modality_distance(COMPLETE[n]['sp'])
    D_mt, _ = single_modality_distance(COMPLETE[n]['mtb'])
    for lab, Dm in [('ground truth', GT[n]), ('species only', D_sp), ('metabolites only', D_mt)]:
        w, b = Dm[iu][same[iu]], Dm[iu][~same[iu]]
        rows.append({'dataset': du.SHORT[n], 'distance': lab, 'within': round(w.mean(), 3),
                     'between': round(b.mean(), 3), 'within/between': round(w.mean() / b.mean(), 2)})
RES.table(pd.DataFrame(rows).set_index(['dataset', 'distance']), 'F3_within_vs_between_subject_gt')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## ו4: האם החוסר אקראי?
# הסטטוס של כל דגימה (שני ה-omics / רק מינים / רק מטבוליטים) מול קבוצת המחקר (chi-square), הגיל
# (Kruskal-Wallis) והזמן. p גדול = אין עדות לקשר, והחוסר נראה אקראי (MCAR), כך שסימולציה של חוסר אקראי ב-CV מייצגת.
#
# </div>

# %%
rows = []
for n in NAMES:
    t = T[n]
    status = du.missing_status(t)
    row = {'Dataset': short_names[n], 'both': int((status == 'both').sum()),
           'species only': int((status == 'species only').sum()),
           'metabolites only': int((status == 'metabolites only').sum())}
    ct = pd.crosstab(t['Study.Group'], status)
    row['p: status vs Study.Group'] = round(chi2_contingency(ct)[1], 3) if ct.shape[0] > 1 else np.nan
    ages = [t.loc[status == s, 'Age'].dropna() for s in status.unique()]
    row['p: status vs Age'] = round(kruskal(*ages)[1], 3) if all(len(a) > 1 for a in ages) else np.nan
    if 'Timepoint' in t.columns:
        row['p: status vs time'] = round(chi2_contingency(pd.crosstab(t['Timepoint'].astype(str), status))[1], 3)
    elif 'week_num' in t.columns:
        weeks = [t.loc[status == s, 'week_num'].dropna() for s in status.unique()]
        row['p: status vs time'] = round(kruskal(*weeks)[1], 3)
    rows.append(row)
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'F4_missingness_mechanism')
RES.table(pd.crosstab(T['ERAWIJANTARI_GASTRIC_CANCER_2020']['Study.Group'],
                      du.missing_status(T['ERAWIJANTARI_GASTRIC_CANCER_2020'])), 'F4_erawijantari_group_x_status')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## ו5: האם ה-omic החסר קיים בדגימה אחרת של אותו נבדק? (Mars, iHMP)
# אם כמעט לכל דגימה חסרה יש "תורם" מאותו אדם, זה מקור מידע חזק יותר מהקשר החלש בין ה-omics.
# בגרף של ה-GNN זה מתורגם לצומת לכל נבדק.
#
# </div>

# %%
def time_value(t):
    if 'Timepoint' in t.columns:
        return pd.to_numeric(t['Timepoint'], errors='coerce')
    if 'week_num' in t.columns:
        return pd.to_numeric(t['week_num'], errors='coerce')
    return pd.Series(np.nan, index=t.index)


rows = []
for n in du.LONGITUDINAL:
    t = T[n]
    tv, status = time_value(t), du.missing_status(t)
    for s, r in t[status != 'both'].iterrows():
        need = 'has_mtb' if r['has_mtb'] == 0 else 'has_species'
        donors = t[(t['Subject'] == r['Subject']) & (t.index != s) & (t[need] == 1)]
        gap = (tv[donors.index] - tv[s]).abs().min() if len(donors) else np.nan
        rows.append({'dataset': short_names[n], 'sample': s,
                     'missing': 'metabolites' if need == 'has_mtb' else 'species',
                     'n donors': len(donors), 'nearest time gap': gap})
DONORS = pd.DataFrame(rows)
summary = DONORS.groupby(['dataset', 'missing']).agg(
    incomplete=('sample', 'size'), with_donor=('n donors', lambda x: int((x > 0).sum())),
    median_donors=('n donors', 'median'), median_time_gap=('nearest time gap', 'median'))
summary['with donor (%)'] = (100 * summary['with_donor'] / summary['incomplete']).round(1)
RES.table(summary, 'F5_same_subject_donors')
print('time gap units: Mars = timepoints, iHMP = weeks')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## ו6: אילו פיצ'רים קובעים את ה-ground truth?
# לכל פיצ'ר: החלק שלו בשונות של 2 ה-PCs, $w_j = \sum_k \lambda_k v_{jk}^2 / (\lambda_1 + \lambda_2)$.
# אם מעט פיצ'רים קובעים את רוב ה-PCs, שגיאה בהשלמה שלהם עולה הרבה, ואפשר להשתמש ב-$w_j$ כמשקל ב-loss.
#
# </div>

# %%
FEATURE_W, rows = {}, []
fig, ax = plt.subplots(figsize=(9, 5))
for n in NAMES:
    sp, mtb = COMPLETE[n]['sp'], COMPLETE[n]['mtb']
    X = pd.concat([sp, mtb], axis=1)
    pca = PCA(n_components=2).fit(StandardScaler().fit_transform(X.values))
    lam = pca.explained_variance_
    w = pd.Series((lam[:, None] * pca.components_ ** 2).sum(axis=0) / lam.sum(), index=X.columns)
    omic = pd.Series(np.where(X.columns.isin(sp.columns), 'species', 'metabolite'), index=X.columns)
    FEATURE_W[n] = pd.DataFrame({'weight': w, 'omic': omic}).sort_values('weight', ascending=False)
    RES.table(FEATURE_W[n], f'per_dataset/{n}_ground_truth_feature_weights', show=False)
    cum = FEATURE_W[n]['weight'].cumsum().values
    rows.append({'Dataset': short_names[n], 'features': len(w), 'top 5 share (%)': round(100 * cum[4]),
                 'top 10 share (%)': round(100 * cum[9]), 'features for 50%': int(np.searchsorted(cum, 0.5) + 1),
                 'features for 80%': int(np.searchsorted(cum, 0.8) + 1)})
    ax.plot(np.arange(1, len(cum) + 1) / len(cum), cum, label=short_names[n])
ax.plot([0, 1], [0, 1], 'k--', lw=0.7, label='all features equal')
ax.set_xlabel('fraction of features (sorted by weight)'); ax.set_ylabel('cumulative share of 2-PC variance')
ax.set_title('How concentrated is the ground truth?'); ax.legend(fontsize=7); ax.grid(True)
plt.tight_layout()
RES.fig('F6_ground_truth_feature_concentration')
RES.table(pd.DataFrame(rows).set_index('Dataset'), 'F6_ground_truth_feature_concentration')
top8 = pd.concat({du.SHORT[n]: FEATURE_W[n].head(8).rename(index=lambda c: str(c)[:60]) for n in NAMES},
                 names=['dataset', 'feature'])
RES.table(top8, 'F6_top8_features_per_dataset', round_=3)

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## ו7: האם קשרי מין-מטבוליט חוזרים בין דאטהסטים?
# לכל זוג דאטהסטים: מינים משותפים (prevalence ≥ 20% בשניהם) ומטבוליטים משותפים לפי KEGG. משווים את מטריצות
# ה-Spearman: קורלציה בין ערכי ה-ρ, ואחוז הזוגות עם אותו סימן (מבין אלה עם |ρ| > 0.2 בשניהם).
# בפועל רק Yachida ו-Erawijantari חולקים מספיק מזהי KEGG.
#
# </div>

# %%
KEGG = {n: du.kegg_of(n, D) for n in NAMES}


def assoc_matrix(n, species, keggs):
    idx = T[n].index[T[n]['complete'] == 1]
    S_ = clr(D[n]['sp'].loc[idx])[species]
    k = KEGG[n][KEGG[n].isin(keggs)]
    M = D[n]['mtb'].loc[idx, k.index].rename(columns=k).fillna(0)[keggs]
    return pd.concat([S_.rank(), M.rank()], axis=1).corr().loc[species, keggs]


def prevalent(n, min_prev=0.2):
    sp = D[n]['sp'].dropna(how='all')
    return set(sp.columns[(sp > 0).mean() >= min_prev])


rows, ASSOC = [], {}
for i, a in enumerate(NAMES):
    for b in NAMES[i + 1:]:
        keggs = sorted(set(KEGG[a]) & set(KEGG[b]))
        species = sorted(prevalent(a) & prevalent(b))
        if len(keggs) < 10 or len(species) < 10:
            continue
        Ra, Rb = assoc_matrix(a, species, keggs), assoc_matrix(b, species, keggs)
        ok = Ra.notna().values & Rb.notna().values
        va, vb = Ra.values[ok], Rb.values[ok]
        strong = (np.abs(va) > 0.2) & (np.abs(vb) > 0.2)
        ASSOC[(a, b)] = (Ra, Rb)
        rows.append({'A': du.SHORT[a], 'B': du.SHORT[b], 'shared species': len(species),
                     'shared metabolites': len(keggs), 'pairs': int(ok.sum()),
                     'Spearman(rho_A, rho_B)': round(spearmanr(va, vb)[0], 3),
                     'pairs |rho|>0.2 in both': int(strong.sum()),
                     'same sign among them (%)': round(100 * (np.sign(va[strong]) == np.sign(vb[strong])).mean(), 1)
                     if strong.any() else np.nan})
RES.table(pd.DataFrame(rows), 'F7_correlation_consistency_between_datasets', index=False)
if ASSOC:
    (a, b), (Ra, Rb) = max(ASSOC.items(), key=lambda kv: kv[1][0].size)
    plt.figure(figsize=(6, 6))
    plt.scatter(Ra.values.ravel(), Rb.values.ravel(), s=3, alpha=0.3)
    plt.axhline(0, color='k', lw=0.5); plt.axvline(0, color='k', lw=0.5)
    plt.xlabel(f'rho in {short_names[a]}'); plt.ylabel(f'rho in {short_names[b]}')
    plt.title('Same species-metabolite pair in two datasets'); plt.grid(True)
    RES.fig('F7_correlation_consistency_scatter')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## ו8: האם Yachida עוזר לנבא מטבוליטים ב-Erawijantari?
# שני המחקרים היפניים מדדו מטבולום באותה פלטפורמה. Ridge מנבא את המטבוליטים המשותפים (KEGG, log+z) מהמינים
# המשותפים (CLR), ותמיד מעריכים על Erawijantari (CV של 5 folds), Spearman לכל מטבוליט.
#
# </div>

# %%
A, B = 'YACHIDA_CRC_2019', 'ERAWIJANTARI_GASTRIC_CANCER_2020'
keggs = sorted(set(KEGG[A]) & set(KEGG[B]))
species = sorted(set(D[A]['sp'].columns) & set(D[B]['sp'].columns))


def xy(n):
    idx = T[n].index[T[n]['complete'] == 1]
    X = clr(D[n]['sp'].loc[idx])[species].values
    k = KEGG[n][KEGG[n].isin(keggs)]
    Y = log_z(D[n]['mtb'].loc[idx, k.index]).rename(columns=k)[keggs].fillna(0).values
    return X, Y


XA, YA = xy(A)
XB, YB = xy(B)
print(f'{len(species)} shared species, {len(keggs)} shared metabolites | Yachida n={len(XA)}, Erawijantari n={len(XB)}')
preds = {k: np.zeros_like(YB) for k in ['Erawijantari only', 'Yachida only', 'both']}
for tr, te in KFold(5, shuffle=True, random_state=0).split(XB):
    fits = {'Erawijantari only': (XB[tr], YB[tr]), 'Yachida only': (XA, YA),
            'both': (np.vstack([XA, XB[tr]]), np.vstack([YA, YB[tr]]))}
    for k, (Xtr, Ytr) in fits.items():
        sc = StandardScaler().fit(Xtr)
        model = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(sc.transform(Xtr), Ytr)
        preds[k][te] = model.predict(sc.transform(XB[te]))
rows, RHO_TRANSFER = [], {}
for k, Yhat in preds.items():
    rho = np.array([spearmanr(YB[:, j], Yhat[:, j])[0] if YB[:, j].std() > 0 else np.nan for j in range(YB.shape[1])])
    RHO_TRANSFER[k] = rho
    rows.append({'training data': k, 'median rho': round(np.nanmedian(rho), 3),
                 'metabolites rho > 0.3': int((rho > 0.3).sum()), 'of': int(np.isfinite(rho).sum())})
RES.table(pd.DataFrame(rows).set_index('training data'), 'F8_transfer_yachida_to_erawijantari')
plt.figure(figsize=(7, 4))
for k, rho in RHO_TRANSFER.items():
    sns.kdeplot(rho[np.isfinite(rho)], label=k)
plt.axvline(0, color='k', lw=0.5); plt.xlabel('Spearman rho per metabolite (Erawijantari)')
plt.legend(); plt.title('Does Yachida help predict Erawijantari metabolites?')
RES.fig('F8_transfer_yachida_to_erawijantari')

# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק ז: רשתות co-occurrence בין מיקרוביום למטבולום
# 50 המינים ו-50 המטבוליטים עם השונות הגבוהה ביותר (דאטה מנורמל, דגימות מלאות), קשת = Spearman |r| ≥ 0.6.
# ירוק = מין, טורקיז = מטבוליט, אדום = מתאם חיובי, כחול = שלילי. צמתים בלי קשת מוסרים.
# **הסתייגות:** הסף לא מתוקן לריבוי השוואות (~5,000 זוגות ברשת), ובקבוצות קטנות חלק מהקשרים מקריים.
#
# </div>

# %%
def cooccurrence_network(n, healthy_only=True, min_corr=0.6, top_n=50):
    meta, sp, mtb = T[n], NORM[n]['sp'], NORM[n]['mtb']
    hc = meta.loc[sp.index, 'is_healthy']
    status = 'Healthy' if healthy_only else 'Disease'
    idx = hc[hc == (1 if healthy_only else 0)].index.intersection(sp.index).intersection(mtb.index)
    if len(idx) < 5:
        print(f'{short_names[n]}: not enough complete {status} samples ({len(idx)})')
        return None
    sp_sub, mtb_sub = sp.loc[idx], mtb.loc[idx]
    top_sp = sp_sub.var().sort_values(ascending=False).head(top_n).index
    top_mtb = mtb_sub.var().sort_values(ascending=False).head(top_n).index
    F = pd.concat([sp_sub[top_sp], mtb_sub[top_mtb]], axis=1)
    C = F.corr(method='spearman')
    G = nx.Graph()
    for col in F.columns:
        is_sp = col in top_sp
        G.add_node(col, label=du.short_species(col) if is_sp else str(col)[:20], type='microbe' if is_sp else 'metabolite')
    cols = C.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = C.iloc[i, j]
            if abs(v) >= min_corr:
                G.add_edge(cols[i], cols[j], weight=v)
    G.remove_nodes_from(list(nx.isolates(G)))
    kinds = {'microbe-microbe': 0, 'microbe-metabolite': 0, 'metabolite-metabolite': 0}
    for u, v in G.edges():
        k = sorted([G.nodes[u]['type'], G.nodes[v]['type']])
        kinds[f'{k[0]}-{k[1]}' if k[0] == k[1] else 'microbe-metabolite'] += 1
    stats = {'dataset': du.SHORT[n], 'group': status, 'samples': len(idx), 'nodes': G.number_of_nodes(),
             'edges': G.number_of_edges(), **kinds,
             'positive edges': sum(d['weight'] > 0 for *_, d in G.edges(data=True))}
    if G.number_of_nodes() == 0:
        print(f'{short_names[n]} ({status}): no strong correlations')
        return stats
    fig = plt.figure(figsize=(16, 12))
    pos = nx.spring_layout(G, k=0.6, iterations=50, seed=42)
    mic = [v for v, a in G.nodes(data=True) if a['type'] == 'microbe']
    met = [v for v, a in G.nodes(data=True) if a['type'] == 'metabolite']
    nx.draw_networkx_nodes(G, pos, nodelist=mic, node_color='#a1dab4', node_size=400, edgecolors='grey')
    nx.draw_networkx_nodes(G, pos, nodelist=met, node_color='#41b6c4', node_size=400, edgecolors='grey')
    e = G.edges(data=True)
    nx.draw_networkx_edges(G, pos, edgelist=[(u, v) for u, v, d in e if d['weight'] > 0], edge_color='#f03b20', width=1.5, alpha=0.6)
    nx.draw_networkx_edges(G, pos, edgelist=[(u, v) for u, v, d in e if d['weight'] < 0], edge_color='#2b8cbe', width=1.5, alpha=0.6)
    nx.draw_networkx_labels(G, {k: (x, y + 0.04) for k, (x, y) in pos.items()}, nx.get_node_attributes(G, 'label'),
                            font_size=8, font_weight='bold', verticalalignment='bottom')
    plt.legend(handles=[Line2D([0], [0], color='#f03b20', lw=2, label=f'Positive (r >= {min_corr})'),
                        Line2D([0], [0], color='#2b8cbe', lw=2, label=f'Negative (r <= -{min_corr})'),
                        Line2D([0], [0], marker='o', color='w', markerfacecolor='#a1dab4', markersize=10, label='Microbes'),
                        Line2D([0], [0], marker='o', color='w', markerfacecolor='#41b6c4', markersize=10, label='Metabolites')],
               loc='upper left', fontsize=10)
    plt.title(f'Co-occurrence network: {short_names[n]} ({status})\n(Spearman |r| >= {min_corr}, n={len(idx)})', fontsize=14)
    plt.axis('off')
    RES.fig(f'G_network_{n}_{status.lower()}', fig=fig)
    return stats


net_rows = []
for n in NAMES:
    for healthy_only in (True, False):
        st = cooccurrence_network(n, healthy_only)
        if st:
            net_rows.append(st)
RES.table(pd.DataFrame(net_rows), 'G_network_summary', index=False)

# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק ח: גרפים למצגת
# שני הגרפים שהיו ב-`slide_figures.py` עם מספרים שהועתקו ידנית, עכשיו מחושבים ישירות מהטבלאות שלמעלה.
#
# </div>

# %%
plt.rcParams.update({'font.size': 16, 'axes.spines.top': False, 'axes.spines.right': False})
ds_short = [du.SHORT[n] for n in NAMES]
link = pd.Series(LINK['Mantel r (microbiome vs metabolome distances)'].values, index=ds_short).sort_values()
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.barh(link.index, link.values, color='#9A9A9A', height=0.6)
for y_, v in enumerate(link.values):
    ax.text(v + 0.02, y_, f'{v:.2f}', va='center')
ax.set_xlim(0, 1); ax.set_xlabel('Mantel r: microbiome vs\nmetabolome distances')
ax.set_title(f'At most {link.max():.2f} in any dataset', loc='left')
RES.fig('H1_slide_omics_link', dpi=300)

fig, ax = plt.subplots(figsize=(6, 5))
y_ = np.arange(len(NAMES))[::-1]; h = 0.38
ax.barh(y_ + h / 2, SINGLE['Mantel r - species only'], h, color='#2E8B57', label='species only')
ax.barh(y_ - h / 2, SINGLE['Mantel r - metabolites only'], h, color='#4682B4', label='metabolites only')
ax.set_yticks(y_, ds_short); ax.set_xlim(0, 1); ax.set_xlabel('Mantel r vs ground truth')
ax.set_title('Which omic carries the GT', loc='left'); ax.legend(loc='upper center', bbox_to_anchor=(0.4, -0.22))
RES.fig('H2_slide_single_omic_vs_gt', dpi=300)
plt.rcParams.update(plt.rcParamsDefault)

# %%
RES.summary()
