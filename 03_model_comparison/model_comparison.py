# %% [markdown]
# <div dir="rtl" align="right">
#
# # חלק 3: השוואת מודלים - baselines ו-benchmark
#
# כל ההשוואות בין מודלים פשוטים שהרצנו בקולב, על אותו ground truth ואותו מדד (Mantel r):
#
# | סעיף | מה | בקולב |
# |---|---|---|
# | 3.1 | baselines נאיביים על חוסר מדומה (10%–60%): mean / KNN / Ridge / PLS | בדיקה 3 |
# | 3.2 | benchmark עם CV לפי נבדק, 3 seeds, קלט raw מול log | בדיקה 4 |
# | 3.3 | אבחון: 3 מול 5 folds ו-ridge שמשלים מול ridge ישיר, מול המספרים מהמסמך | "אבחון" |
# | 3.4 | האם סימון אפסים/רצפה וחיתוך ערכים קיצוניים עוזרים? | בדיקה 4ב |
# | 3.5 | כל המודלים הפשוטים מהקורס, PCA כמו בהגשה, מבחן מנטל עם פרמוטציות, דירוג ומבחנים סטטיסטיים | בדיקה 4ד / 4 מלאה |
# | 3.6 | מידע מאותו נבדק (Mars, iHMP): subject_mean מול KNN / RF | בדיקה 11 |
# | 3.7 | בדיקות רובסטיות ושפיות (`imputation_checks.py`) | תאי imputation_checks |
#
# **ההערכה (בכל הסעיפים 3.2–3.6):** רק דגימות מלאות. ה-ground truth מחושב על כל הדגימות המלאות של הדאטהסט.
# בכל fold המודלים לומדים רק על ה-train, ובדגימות ה-test מסתירים omic אחד ומשחזרים אותו. שלושה תרחישים:
# רק מינים נצפו (`species_only`), רק מטבוליטים (`mtb_only`), וחצי-חצי (`mixed`, הכי דומה לסט הבדיקה).
#
# ⏱️ הרצה: `python model_comparison.py > results/model_comparison_log.txt` (כשעה על 2–4 מעבדים, רובה בסעיף 3.5).
#
# </div>

# %%
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression, MultiTaskElasticNetCV, MultiTaskLassoCV, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / '01_data_processing'), str(HERE)]
if 'ipykernel' not in sys.modules:              # run as a script: figures only go to files
    import matplotlib
    matplotlib.use('Agg')
import config
import data_utils as du
import analysis_utils as au
from analysis_utils import display, mantel_r, mantel_test, ground_truth, pc_distance, group_folds, n_folds_for, LogZ

warnings.filterwarnings('ignore')
pd.set_option('display.width', 220, 'display.max_columns', 40)
RES = au.Results(HERE / 'results')
short_names = du.SHORT_NAMES
SCENARIOS = ['mixed', 'species_only', 'mtb_only']

NAMES, D = du.load_all()
T = du.sample_tables(D, NAMES)
COMPLETE = du.complete_samples(D, T, NAMES)
GT = {n: ground_truth(COMPLETE[n]['sp'], COMPLETE[n]['mtb'])[0] for n in NAMES}
for n in NAMES:
    print(f"{du.SHORT[n]:13s} complete samples = {len(COMPLETE[n]['sp']):4d}, "
          f"subjects = {COMPLETE[n]['meta']['Subject'].nunique()}")

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 3.1 baselines נאיביים על חוסר מדומה
# על הדגימות המלאות מסתירים omic אחד (באקראי) ב-10%–60% מהדגימות, ומשלימים: **mean** ו-**KNN** (כמו במחברת
# הקורס), ו-**Ridge** / **PLS** שלומדים על הדגימות המלאות לחזות omic אחד מהשני. אחר כך PCA על הכול ומרחקים.
# כל אחוז חוזר 5 פעמים. **הערה:** ה-PCA מותאם מחדש על הדאטה המושלם, אז זה מעט אופטימי.
#
# </div>

# %%
rng = np.random.default_rng(0)
BLOCK_MODELS = {'ridge': lambda: RidgeCV(alphas=np.logspace(-1, 4, 12)),
                'pls': lambda: PLSRegression(n_components=5),
                'rf': lambda: RandomForestRegressor(100, n_jobs=-1, random_state=0)}


def block_impute(S, M, make_model):
    """For each omic: learn on the complete samples, predict the hidden omic from the observed one."""
    S, M = S.copy(), M.copy()
    full = ~np.isnan(S).any(axis=1) & ~np.isnan(M).any(axis=1)
    for A, B in [(S, M), (M, S)]:
        miss = np.isnan(A).all(axis=1)
        if miss.any():
            A[miss] = np.asarray(make_model().fit(B[full], A[full]).predict(B[miss]))
    return S, M


def simulate_and_impute(sp, mtb, frac, method):
    n = len(sp)
    hidden = rng.choice(n, size=max(2, int(round(frac * n))), replace=False)
    which = rng.integers(0, 2, size=len(hidden))
    sp_v, mt_v = sp.values.astype(float).copy(), mtb.values.astype(float).copy()
    sp_v[hidden[which == 0]] = np.nan
    mt_v[hidden[which == 1]] = np.nan
    Xs = StandardScaler().fit_transform(np.hstack([sp_v, mt_v]))
    if method in ('mean', 'knn'):
        imp = SimpleImputer(strategy='mean') if method == 'mean' else KNNImputer(n_neighbors=5)
        X = imp.fit_transform(Xs)
    else:
        k = sp_v.shape[1]
        S_, M_ = block_impute(Xs[:, :k], Xs[:, k:], BLOCK_MODELS[method])
        X = np.hstack([S_, M_])
    return pc_distance(X)[0]


rows = []
for n in NAMES:
    for frac in (0.1, 0.2, 0.4, 0.6):
        for method in ('mean', 'knn', 'ridge', 'pls'):
            rs = [mantel_r(simulate_and_impute(COMPLETE[n]['sp'], COMPLETE[n]['mtb'], frac, method), GT[n])
                  for _ in range(5)]
            rows.append({'dataset': n, 'missing %': int(frac * 100), 'method': method,
                         'mantel_r': np.mean(rs), 'sd': np.std(rs)})
BASE = pd.DataFrame(rows)
RES.table(BASE, '3_1_simulated_missingness_long', index=False, show=False)

fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
for ax, n in zip(axes.flat, NAMES):
    for method, g in BASE[BASE.dataset == n].groupby('method'):
        ax.errorbar(g['missing %'], g['mantel_r'], yerr=g['sd'], marker='o', label=method)
    ax.set_title(short_names[n]); ax.set_xlabel('% samples missing an omic'); ax.set_ylabel('Mantel r')
    ax.legend(); ax.grid(True)
plt.tight_layout()
RES.fig('3_1_simulated_missingness')
RES.table(BASE.pivot_table(index='dataset', columns=['method', 'missing %'], values='mantel_r'),
          '3_1_simulated_missingness', round_=3)

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 3.2 benchmark עם cross-validation לפי נבדק
# **GroupKFold עם ערבוב** (5 folds, פחות כשיש מעט נבדקים): אף נבדק לא מופיע גם ב-train וגם ב-test. 3 seeds = 3 חלוקות.
# * **Impute → project:** חוזים את ה-omic החסר (mean / KNN / RF / Ridge) ומטילים על ה-PCA של ה-train.
# * **Direct:** חוזים ישירות את 2 ה-PCs מה-omic הקיים (Ridge / PLS).
# * **oracle:** שני ה-omics נצפו. כאן ה-PCA מותאם על ה-train בלבד, ולכן גם oracle לא מגיע ל-1.
#
# **קלט:** `raw` (z-score) או `log` (log ואז z-score). המטרה תמיד במרחב הגולמי, כמו ה-ground truth.
#
# </div>

# %%
def make_models_basic(n_train, seed=0):
    k = max(1, min(5, n_train - 1))
    return {'mean': ('impute', None),
            'knn': ('impute', lambda: KNeighborsRegressor(n_neighbors=k)),
            'rf': ('impute', lambda: RandomForestRegressor(200, n_jobs=-1, random_state=seed)),
            'ridge_imp': ('impute', lambda: RidgeCV(alphas=np.logspace(-1, 4, 12))),
            'ridge': ('direct', lambda: RidgeCV(alphas=np.logspace(-1, 4, 12))),
            'rf_pc': ('direct', lambda: RandomForestRegressor(200, n_jobs=-1, random_state=seed)),
            'gboost_pc': ('direct', lambda: MultiOutputRegressor(GradientBoostingRegressor(
                n_estimators=100, max_depth=2, subsample=0.8, random_state=seed))),
            'pls': ('direct', lambda: PLSRegression(n_components=max(1, min(5, n_train - 2))))}


def run_fold(sp, mt, tr, te, D_gt, mode, seed=0, methods=None, pca_fit='train',
             make_models=make_models_basic, score=mantel_r):
    """One fold of the benchmark. Returns one row per (method, scenario).
    pca_fit='train': the test samples are projected on scaler + PCA fit on train only (bדיקה 4).
    pca_fit='all'  : like the submission and the ground truth: StandardScaler + PCA on train (true values)
                     + test (after imputation) together, so a perfect imputation gives exactly the GT (oracle = 1).
    Direct models predict train PCs, so they always use pca_fit='train'. The models always learn on train only."""
    n_sp, n_te = sp.shape[1], len(te)
    tgt = {'sp': StandardScaler().fit(sp[tr]), 'mt': StandardScaler().fit(mt[tr])}   # target space (raw z)
    inp = {'sp': LogZ(mode).fit(sp[tr]), 'mt': LogZ(mode).fit(mt[tr])}               # input space (maybe log)
    raw = {'sp': sp, 'mt': mt}
    Zt = {k: tgt[k].transform(v[tr]) for k, v in raw.items()}
    Itr = {k: inp[k].transform(v[tr]) for k, v in raw.items()}
    Ite = {k: inp[k].transform(v[te]) for k, v in raw.items()}
    X_tr_raw = np.hstack([sp[tr], mt[tr]])
    D_te = D_gt[np.ix_(te, te)]
    other = {'sp': 'mt', 'mt': 'sp'}
    even = (np.arange(n_te) % 2 == 0)[:, None]          # mixed: even = species kept, odd = metabolites kept
    pca_tr = PCA(n_components=2).fit(np.hstack([Zt['sp'], Zt['mt']]))
    pcs_tr = pca_tr.transform(np.hstack([Zt['sp'], Zt['mt']]))

    def pcs_test(X_te_raw):
        if pca_fit == 'train':
            Z_te = np.hstack([tgt['sp'].transform(X_te_raw[:, :n_sp]), tgt['mt'].transform(X_te_raw[:, n_sp:])])
            return pca_tr.transform(Z_te)
        X = np.vstack([X_tr_raw, X_te_raw])
        return PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))[len(tr):]

    rows = []

    def record(method, P_by_scen, secs, fit):
        for scen, P in P_by_scen.items():
            r = score(squareform(pdist(P)), D_te)
            r, p = r if isinstance(r, tuple) else (r, np.nan)
            rows.append(dict(inputs=mode, method=method, scenario=scen, pca_fit=fit,
                             mantel_r=r, mantel_p=p, seconds=secs))

    def record_raw(method, rec, secs):
        X_mixed = np.where(even, rec['sp'], rec['mt'])
        record(method, {'species_only': pcs_test(rec['sp']), 'mtb_only': pcs_test(rec['mt']),
                        'mixed': pcs_test(X_mixed)}, secs, pca_fit)

    X_te_true = np.hstack([sp[te], mt[te]])
    record_raw('oracle', {'sp': X_te_true, 'mt': X_te_true}, 0.0)
    for name, (kind, ctor) in make_models(len(tr), seed).items():
        if methods and name not in methods:
            continue
        t0 = time.time()
        if kind == 'direct':
            est = {obs: np.asarray(ctor().fit(Itr[obs], pcs_tr).predict(Ite[obs])).reshape(n_te, 2)
                   for obs in ('sp', 'mt')}
            record(name, {'species_only': est['sp'], 'mtb_only': est['mt'],
                          'mixed': np.where(even, est['sp'], est['mt'])}, time.time() - t0, 'train')
            continue
        rec = {}
        for obs in ('sp', 'mt'):
            oth = other[obs]
            if name == 'mean':
                Zhat = np.zeros((n_te, Zt[oth].shape[1]))
            else:
                Zhat = np.asarray(ctor().fit(Itr[obs], Zt[oth]).predict(Ite[obs])).reshape(n_te, -1)
            hat_raw = tgt[oth].inverse_transform(Zhat)
            rec[obs] = np.hstack([sp[te], hat_raw]) if obs == 'sp' else np.hstack([hat_raw, mt[te]])
        record_raw(name, rec, time.time() - t0)
    return rows


def run_cv(methods, modes, seeds=(0,), n_folds=5, pca_fit='train', make_models=make_models_basic,
           score=mantel_r, splitter='shuffled', skip=None, log_every=True):
    out, t_start = [], time.time()
    for seed in seeds:
        for n in NAMES:
            sp, mt, meta = COMPLETE[n]['sp'].values, COMPLETE[n]['mtb'].values, COMPLETE[n]['meta']
            groups = meta['Subject'].astype(str).to_numpy(dtype=object)
            folds = n_folds_for(groups, n_folds)
            split = (group_folds(groups, folds, seed) if splitter == 'shuffled'
                     else list(GroupKFold(n_splits=folds).split(sp, groups=groups)))
            for fold, (tr, te) in enumerate(split):
                assert not set(groups[tr]) & set(groups[te]), 'subject in both train and test'
                if len(te) < 4:
                    continue
                for mode in modes:
                    ms = [m for m in methods if not (skip and skip(m, mode))]
                    for row in run_fold(sp, mt, tr, te, GT[n], mode, seed=seed, methods=ms, pca_fit=pca_fit,
                                        make_models=make_models, score=score):
                        out.append(dict(dataset=n, seed=seed, fold=fold, n_folds=folds, n_test=len(te), **row))
        if log_every:
            print(f'seed {seed} done ({(time.time() - t_start) / 60:.1f} min)')
    return pd.DataFrame(out)


# sanity check: with pca_fit='all' the oracle must be exactly 1
_n = NAMES[0]
_g = COMPLETE[_n]['meta']['Subject'].astype(str).to_numpy(dtype=object)
_tr, _te = group_folds(_g, 3, 0)[0]
_r = [x for x in run_fold(COMPLETE[_n]['sp'].values, COMPLETE[_n]['mtb'].values, _tr, _te, GT[_n], 'log',
                          methods=['mean'], pca_fit='all') if x['method'] == 'oracle']
print('oracle Mantel r with pca_fit="all" (must be 1):', round(_r[0]['mantel_r'], 4))

# %%
SEEDS, MODES = ((0,) if os.environ.get('SMOKE_TEST') == '1' else (0, 1, 2)), ('raw', 'log')
# rf_pc and gboost_pc lost on every dataset in an earlier run and are slow, so (as in Colab) they are not run here.
METHODS = ['mean', 'knn', 'rf', 'ridge_imp', 'ridge', 'pls']
RES4 = run_cv(METHODS, MODES, seeds=SEEDS, skip=lambda m, mode: m == 'rf' and mode != 'raw')  # RF only on raw
RES.table(RES4, '3_2_benchmark_results', index=False, show=False)
print('rows:', len(RES4))

# %%
order = [m for m in ['oracle', 'mean', 'knn', 'rf', 'ridge_imp', 'ridge', 'pls'] if m in RES4['method'].unique()]
per_seed = RES4.groupby(['dataset', 'scenario', 'inputs', 'method', 'seed'])['mantel_r'].mean()
SUMMARY4 = per_seed.groupby(['dataset', 'scenario', 'inputs', 'method']).agg(['mean', 'std']).reset_index()
RES.table(SUMMARY4, '3_2_benchmark_summary_long', index=False, show=False)


def fmt_table(s):
    m = s.pivot(index='dataset', columns='method', values='mean').reindex(columns=order)
    sd = s.pivot(index='dataset', columns='method', values='std').reindex(columns=order)
    tab = pd.DataFrame({c: [f'{a:.2f} ± {b:.2f}' if pd.notna(a) else '' for a, b in zip(m[c], sd[c])]
                        for c in m.columns}, index=m.index.map(du.SHORT))
    tab['best (not oracle)'] = m.drop(columns='oracle').idxmax(axis=1).values
    return tab


for scen in SCENARIOS:
    for mode in MODES:
        print(f'\n=== scenario = {scen} | inputs = {mode}  (mean ± sd over {len(SEEDS)} seeds)')
        RES.table(fmt_table(SUMMARY4[(SUMMARY4.scenario == scen) & (SUMMARY4.inputs == mode)]),
                  f'3_2_benchmark_{scen}_{mode}')

mix = SUMMARY4[(SUMMARY4.scenario == 'mixed') & (SUMMARY4.method != 'oracle')].copy()
mix['model'] = mix['method'] + ' (' + mix['inputs'] + ')'
rows = []
for n, g in mix.groupby('dataset'):
    g = g.sort_values('mean', ascending=False)
    a, b = g.iloc[0], g.iloc[1]
    rows.append({'dataset': du.SHORT[n], 'best': a['model'], 'r': f"{a['mean']:.2f} ± {a['std']:.2f}",
                 'second': b['model'], 'r (second)': f"{b['mean']:.2f} ± {b['std']:.2f}",
                 'gap': round(a['mean'] - b['mean'], 3),
                 'gap larger than sd?': bool(a['mean'] - b['mean'] > max(a['std'], b['std']))})
print('\n=== mixed: best model per dataset')
RES.table(pd.DataFrame(rows).set_index('dataset'), '3_2_best_model_per_dataset_mixed')
print('\n=== seconds per fold (inputs = raw)')
RES.table(RES4[RES4.inputs == 'raw'].pivot_table(index='dataset', columns='method', values='seconds')
          .reindex(columns=order).rename(index=du.SHORT), '3_2_seconds_per_fold', round_=2)

fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharey=True)
for ax, n in zip(axes.flat, NAMES):
    allm = SUMMARY4[(SUMMARY4.scenario == 'mixed') & (SUMMARY4.dataset == n)]
    x = np.arange(len(order)); w = 0.4
    for k, mode in enumerate(MODES):
        g = allm[allm.inputs == mode].set_index('method').reindex(order)
        ax.bar(x + (k - 0.5) * w, g['mean'], w, yerr=g['std'], capsize=3, label=mode)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha='right')
    ax.set_title(short_names[n]); ax.set_ylabel('Mantel r (mixed)'); ax.grid(True, axis='y'); ax.legend(fontsize=8)
plt.tight_layout()
RES.fig('3_2_benchmark_mixed')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 3.3 אבחון: למה מספרי ה-baselines שונים מהמסמך?
# שתי השערות: (1) במסמך "ridge" הוא ridge שמשלים את ה-omic החסר (`ridge_imp`), ובמחברת הוא חוזה ישירות את
# ה-PCs; (2) במסמך היו 3 folds ולא 5. oracle תלוי רק בפיצול, ולכן הוא מראה איזה פיצול שימש. GroupKFold בלי ערבוב.
# בסוגריים: הערך מהמסמך.
#
# </div>

# %%
DOC = pd.DataFrame({'mean': [0.67, 0.74, 0.41, 0.50, 0.64, 0.50], 'knn': [0.69, 0.78, 0.48, 0.55, 0.66, 0.45],
                    'ridge': [0.68, 0.81, 0.52, 0.54, 0.70, 0.50], 'oracle': [0.78, 0.94, 0.93, 0.95, 0.81, 0.79]},
                   index=NAMES)
DIAG = pd.concat([run_cv(['mean', 'knn', 'ridge_imp', 'ridge'], ('raw', 'log'), n_folds=k, splitter='groupkfold',
                         log_every=False).assign(n_folds_wanted=k) for k in (3, 5)])
DIAG = DIAG[DIAG.scenario == 'mixed']
RES.table(DIAG, '3_3_diagnostic_long', index=False, show=False)
err_rows = []
for k in (3, 5):
    for mode in ('raw', 'log'):
        tab = (DIAG[(DIAG.n_folds_wanted == k) & (DIAG.inputs == mode)]
               .pivot_table(index='dataset', columns='method', values='mantel_r')[['oracle', 'mean', 'knn', 'ridge_imp', 'ridge']])
        show = tab.copy().astype(object)
        for col, doc_col in [('oracle', 'oracle'), ('mean', 'mean'), ('knn', 'knn'), ('ridge_imp', 'ridge'), ('ridge', 'ridge')]:
            show[col] = [f'{v:.2f} ({DOC.loc[i, doc_col]:.2f})' for i, v in tab[col].items()]
            err_rows.append({'folds': k, 'inputs': mode, 'method': col,
                             'mean |difference from doc|': (tab[col] - DOC[doc_col].reindex(tab.index)).abs().mean()})
        print(f'\n=== {k} folds | inputs = {mode}')
        RES.table(show.rename(index=du.SHORT), f'3_3_diagnostic_{k}folds_{mode}')
RES.table(pd.DataFrame(err_rows).pivot_table(index=['folds', 'inputs'], columns='method',
                                             values='mean |difference from doc|'), '3_3_diagnostic_error_vs_doc', round_=3)

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 3.4 האם סימון אפסים/רצפה וחיתוך ערכים קיצוניים עוזרים?
# `log+detect`: ערכי רצפה הופכים ל-0, ומוסיפים עמודת 0/1 "זוהה" לכל מטבוליט שזוהה ב-5%–95% מהדגימות.
# `log+clip`: חיתוך z ב-±4. המודלים המהירים בלבד, GroupKFold בלי ערבוב.
#
# </div>

# %%
ABL = run_cv(['mean', 'knn', 'ridge', 'pls'], ['log', 'log+detect', 'log+clip', 'log+detect+clip'],
             splitter='groupkfold', log_every=False)
RES.table(ABL, '3_4_logz_ablation_long', index=False, show=False)
for scen in SCENARIOS:
    print(f'\n=== {scen}')
    RES.table(ABL[(ABL.scenario == scen) & (ABL.method != 'oracle')]
              .pivot_table(index='dataset', columns=['method', 'inputs'], values='mantel_r').rename(index=du.SHORT),
              f'3_4_logz_ablation_{scen}', round_=3)

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 3.5 כל המודלים הפשוטים מהקורס, כמו בהגשה
# 1. כל המודלים מההרצאות (intro to ML, Gradient Boosting, final project): mean, median, KNN, רגרסיה לינארית,
#    Ridge, Lasso, Elastic net, עץ, Random Forest, AdaBoost, MLP, PLS, XGBoost, LightGBM, CatBoost.
# 2. `pca_fit='all'`: StandardScaler ו-PCA על ה-train + ה-test המושלם ביחד, כמו בהגשה (oracle = 1).
# 3. מבחן מנטל עם 999 פרמוטציות לכל fold, דירוג זוגי על אותן חלוקות, Friedman ו-Wilcoxon (Holm).
# 4. כל הדאטהסטים על סולם משותף: 0 = mean, 1 = oracle ("gap closed").
#
# הגדרות כמו בקולב: seed 0, 5 folds, קלט log.
#
# </div>

# %%
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

SEEDS_ALL, N_FOLDS_ALL, MODES_ALL, N_PERM, ALPHA = (0,), 5, ('log',), 999, 0.05
SMOKE = os.environ.get('SMOKE_TEST') == '1'          # quick check of the code only, not for results
if SMOKE:
    N_PERM = 19


class ConstSafe:
    """Target columns that are constant in train (small datasets) are predicted as constants."""

    def __init__(self, est):
        self.est = est

    def fit(self, X, Y):
        Y = np.asarray(Y)
        self.const = Y.std(axis=0) < 1e-12
        self.val = Y.mean(axis=0)
        if (~self.const).sum():
            Yv = Y[:, ~self.const]
            self.est.fit(X, Yv if Yv.shape[1] > 1 else Yv.ravel())
        return self

    def predict(self, X):
        out = np.tile(self.val, (len(X), 1))
        if (~self.const).sum():
            out[:, ~self.const] = np.asarray(self.est.predict(X)).reshape(len(X), -1)
        return out


def make_models_all(n_train, seed=0):
    k = max(1, min(5, n_train - 1))
    return {
        'mean': ('impute', None),
        'median': ('impute', lambda: DummyRegressor(strategy='median')),
        'knn': ('impute', lambda: KNeighborsRegressor(n_neighbors=k)),
        'knn_dist': ('impute', lambda: KNeighborsRegressor(n_neighbors=k, weights='distance')),
        'linreg_imp': ('impute', lambda: LinearRegression()),
        'ridge_imp': ('impute', lambda: RidgeCV(alphas=np.logspace(-1, 4, 12))),
        'lasso_imp': ('impute', lambda: MultiTaskLassoCV(alphas=np.logspace(-2, 0, 6), cv=3, tol=1e-3,
                                                         max_iter=1000, n_jobs=-1)),
        'enet_imp': ('impute', lambda: MultiTaskElasticNetCV(l1_ratio=[0.5], alphas=np.logspace(-2, 0, 6), cv=3,
                                                             tol=1e-3, max_iter=1000, n_jobs=-1)),
        'tree_imp': ('impute', lambda: DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=seed)),
        'rf': ('impute', lambda: RandomForestRegressor(200, min_samples_leaf=2, n_jobs=-1, random_state=seed)),
        'ada_imp': ('impute', lambda: MultiOutputRegressor(AdaBoostRegressor(DecisionTreeRegressor(max_depth=3),
                                                                             n_estimators=30, random_state=seed), n_jobs=-1)),
        'mlp_imp': ('impute', lambda: MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-2, early_stopping=True,
                                                   max_iter=500, random_state=seed)),
        'pls': ('direct', lambda: PLSRegression(n_components=max(1, min(5, n_train - 2)))),
        'xgb_imp': ('impute', lambda: ConstSafe(xgb.XGBRegressor(
            n_estimators=60, max_depth=3, learning_rate=0.15, subsample=0.8, colsample_bytree=0.5, tree_method='hist',
            multi_strategy='multi_output_tree', n_jobs=-1, random_state=seed, verbosity=0))),
        'lgbm_imp': ('impute', lambda: ConstSafe(MultiOutputRegressor(lgb.LGBMRegressor(
            n_estimators=60, num_leaves=4, learning_rate=0.1, min_child_samples=5, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, n_jobs=1, verbose=-1, random_state=seed), n_jobs=-1))),
        'cat_imp': ('impute', lambda: ConstSafe(cb.CatBoostRegressor(
            loss_function='MultiRMSE', iterations=100, depth=4, learning_rate=0.15, verbose=0, random_seed=seed,
            thread_count=-1))),
    }


METHODS_ALL = list(make_models_all(10).keys())
if SMOKE:
    METHODS_ALL = ['mean', 'knn', 'ridge_imp', 'pls', 'xgb_imp', 'lgbm_imp', 'cat_imp']
print('models:', METHODS_ALL)
# each Mantel test starts from the same random state (default_rng(0)), as in Colab
RES_ALL = run_cv(METHODS_ALL, MODES_ALL, seeds=SEEDS_ALL, n_folds=N_FOLDS_ALL, pca_fit='all',
                 make_models=make_models_all, score=lambda a, b: mantel_test(a, b, N_PERM))
RES_ALL['model'] = RES_ALL['method'] + ' (' + RES_ALL['inputs'] + ')'
RES.table(RES_ALL, '3_5_benchmark_all_simple_models', index=False, show=False)
print('rows:', len(RES_ALL))

# %%
def compare_models(res, scenario='mixed', min_gap=0.02):
    r = res[res.scenario == scenario]
    keys = ['dataset', 'seed', 'fold']
    base = r[r.method.isin(['oracle', 'mean'])].drop_duplicates(keys + ['method'])
    mean_r = base[base.method == 'mean'].set_index(keys)['mantel_r']
    orc_r = base[base.method == 'oracle'].set_index(keys)['mantel_r']
    W = r[~r.method.isin(['oracle', 'mean'])].pivot_table(index=keys, columns='model', values='mantel_r')
    W['mean'] = mean_r
    W = W.dropna(axis=1)
    gap = W.sub(mean_r, axis=0).div((orc_r - mean_r).clip(lower=min_gap), axis=0)
    ranks = W.rank(axis=1, ascending=False)
    summary = pd.DataFrame({
        'mean Mantel r': W.mean(), 'gain over mean': W.sub(mean_r, axis=0).mean(),
        'gap closed (median)': gap.median(), 'mean rank': ranks.mean(), 'wins': (ranks == 1).sum(),
        'beats mean (% blocks)': W.gt(mean_r, axis=0).mean() * 100,
        'sec / fold': r.groupby('model')['seconds'].mean().reindex(W.columns).fillna(0),
    }).sort_values('mean rank').round(3)
    print(f'\n=== {scenario} | blocks (dataset x seed x fold) = {len(W)}')
    RES.table(summary, f'3_5_ranking_{scenario}')
    fried = friedmanchisquare(*[W[c] for c in W.columns]).pvalue
    print(f'Friedman (any difference between the models?): p = {fried:.2g}')
    best = summary.index[0]
    rows = []
    for c in W.columns:
        if c == best:
            continue
        d = W[best] - W[c]
        rows.append({'model': c, 'mean diff': d.mean(), 'best wins': int((d > 0).sum()), 'of': len(d),
                     'p': wilcoxon(d).pvalue if (d != 0).any() else 1.0})
    out = pd.DataFrame(rows).sort_values('p')
    out['p (Holm)'] = np.maximum.accumulate(np.minimum(1, out['p'].values * np.arange(len(out), 0, -1)))
    out['significant'] = out['p (Holm)'] < ALPHA
    print(f'paired Wilcoxon: {best} vs every other model')
    RES.table(out.round(4).set_index('model'), f'3_5_wilcoxon_best_vs_others_{scenario}')
    per = W.groupby(level='dataset').mean()
    RES.table(pd.DataFrame({'winner': per.idxmax(axis=1), 'r': per.max(axis=1), best: per[best], 'mean': per['mean']})
              .rename(index=du.SHORT).round(3), f'3_5_winner_per_dataset_{scenario}')
    return summary, out, fried


COMPARE = {s: compare_models(RES_ALL, s) for s in SCENARIOS}
RES.table(pd.DataFrame({s: {'Friedman p': COMPARE[s][2], 'best model': COMPARE[s][0].index[0]} for s in SCENARIOS}).T,
          '3_5_friedman')

# %%
S = (RES_ALL.assign(sig=RES_ALL.mantel_p < ALPHA)
     .groupby(['scenario', 'dataset', 'model', 'method'])
     .agg(mantel_r=('mantel_r', 'mean'), pct_sig=('sig', 'mean')).reset_index())
S['pct_sig'] *= 100
ref = (S[S.method.isin(['mean', 'oracle'])].groupby(['scenario', 'dataset', 'method']).mantel_r.first()
       .unstack().rename(columns={'mean': 'r_mean', 'oracle': 'r_oracle'}).reset_index())
S = S.merge(ref, on=['scenario', 'dataset'])
S['gap_closed'] = (S.mantel_r - S.r_mean) / (S.r_oracle - S.r_mean).clip(lower=0.05)
RES.table(S, '3_5_mantel_summary_all', index=False, show=False)

order_all = COMPARE['mixed'][0].index.drop('mean', errors='ignore').tolist()
fig, axes = plt.subplots(1, 3, figsize=(24, 6), sharey=True)
for ax, scen in zip(axes, SCENARIOS):
    s = S[(S.scenario == scen) & S.model.isin(order_all)]
    g = s.pivot(index='dataset', columns='model', values='gap_closed').reindex(columns=order_all)
    r = s.pivot(index='dataset', columns='model', values='mantel_r').reindex(columns=order_all)
    sig = s.pivot(index='dataset', columns='model', values='pct_sig').reindex(columns=order_all)
    annot = r.round(2).astype(str) + np.where(sig >= 100, '*', '')
    g.index = g.index.map(du.SHORT)
    sns.heatmap(g, annot=annot.values, fmt='', cmap='RdBu', center=0, vmin=-1, vmax=1, ax=ax,
                cbar_kws={'label': 'gap closed (0 = mean, 1 = oracle)'}, annot_kws={'fontsize': 8})
    ax.set_title(scen); ax.set_xlabel(''); ax.set_ylabel(''); ax.tick_params(axis='x', rotation=60)
plt.suptitle('color = share of the mean-to-oracle gap closed | number = Mantel r | * = Mantel p<0.05 in every fold')
plt.tight_layout()
RES.fig('3_5_gap_closed_heatmap')

fig, ax = plt.subplots(figsize=(11, 5))
s = S[(S.scenario == 'mixed') & S.model.isin(order_all)]
ds = list(dict.fromkeys(s.dataset))
for i, n in enumerate(ds):
    for _, row in s[s.dataset == n].iterrows():
        j = order_all.index(row.model)
        ax.scatter(np.clip(row.gap_closed, -1.05, 1.05), i + (j - len(order_all) / 2) * 0.05, s=60,
                   color=f'C{j % 10}', marker='o' if row.pct_sig >= 100 else 'x')
ax.axvline(0, color='gray', ls='--'); ax.axvline(1, color='gray', ls='--')
ax.text(0, -0.8, 'mean', ha='center', color='gray'); ax.text(1, -0.8, 'oracle', ha='center', color='gray')
ax.set_ylim(-1, len(ds) - 0.4); ax.set_xlim(-1.15, 1.15)
ax.set_yticks(range(len(ds))); ax.set_yticklabels([short_names[n] for n in ds])
ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=f'C{j % 10}', label=m) for j, m in enumerate(order_all)],
          loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8)
ax.set_xlabel('gap closed (mixed)'); ax.grid(True, axis='x')
ax.set_title('All datasets on one scale (o = significant in every fold, x = not always; clipped at -1)')
plt.tight_layout()
RES.fig('3_5_gap_closed_all_datasets_mixed')

# %% [markdown]
# <div dir="rtl" align="right">
#
# ### טבלאות מסוכמות לכל תרחיש
# Mantel r ממוצע על ה-folds לכל מודל ודאטהסט, הממוצע על כל הדאטהסטים, הרווח מעל mean, הדירוג הממוצע וזמן ריצה.
#
# </div>

# %%
res = RES_ALL.copy()
res['ds'] = res['dataset'].map(du.SHORT)
res = res.drop_duplicates(['dataset', 'seed', 'fold', 'scenario', 'method'])
SUMMARY_ALL = {}
for scen in SCENARIOS:
    s = res[res.scenario == scen]
    t = s.pivot_table(index='method', columns='ds', values='mantel_r', aggfunc='mean')
    t['ALL datasets'] = s.groupby('method')['mantel_r'].mean()
    t['gain over mean'] = t['ALL datasets'] - t.loc['mean', 'ALL datasets']
    t['mean rank'] = (s[s.method != 'oracle'].pivot_table(index=['dataset', 'seed', 'fold'], columns='method',
                                                         values='mantel_r').rank(axis=1, ascending=False).mean())
    t['sec / fold'] = s.groupby('method')['seconds'].mean()
    SUMMARY_ALL[scen] = t.sort_values('ALL datasets', ascending=False).round(3)
    print(f'\n=== {scen}')
    RES.table(SUMMARY_ALL[scen], f'3_5_benchmark_summary_{scen}')

# slide figure: mean vs the best simple model per dataset (mixed)
t = SUMMARY_ALL['mixed']
best = t.drop(['oracle', 'mean']).index[0]
ds_cols = [du.SHORT[n] for n in NAMES]
fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(ds_cols)); w = 0.38
ax.bar(x - w / 2, t.loc['mean', ds_cols], w, color='#9A9A9A', label='mean (no imputation)')
ax.bar(x + w / 2, t.loc[best, ds_cols], w, color='#D55E00', label=f'{best} (best simple model)')
ax.set_xticks(x, ds_cols, rotation=30); ax.set_ylim(0, 1); ax.set_ylabel('Mantel r vs GT (mixed)')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2)
for s_ in ['top', 'right']:
    ax.spines[s_].set_visible(False)
RES.fig('3_5_slide_mean_vs_best', dpi=300)

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 3.6 כמה עוזר מידע מאותו נבדק? (Mars, iHMP)
# כאן הפיצול הוא **לפי דגימה** (KFold), בכוונה: לנבדק של דגימת test יש דגימות אחרות ב-train, כמו בסט הבדיקה
# האמיתי. `subject_mean` = ממוצע ה-omic בדגימות ה-train של אותו נבדק (ואם אין, ממוצע כללי),
# `subject+knn` = ממוצע של subject_mean ו-KNN. זה baseline שה-GNN (עם צומת לכל נבדק) צריך לנצח.
#
# </div>

# %%
def run_fold_subject(sp, mt, subj, tr, te, D_gt, seed=0):
    tgt = {'sp': StandardScaler().fit(sp[tr]), 'mt': StandardScaler().fit(mt[tr])}
    Zt = {'sp': tgt['sp'].transform(sp[tr]), 'mt': tgt['mt'].transform(mt[tr])}
    Zte = {'sp': tgt['sp'].transform(sp[te]), 'mt': tgt['mt'].transform(mt[te])}
    inp = {'sp': LogZ('log').fit(sp[tr]), 'mt': LogZ('log').fit(mt[tr])}
    Itr = {'sp': inp['sp'].transform(sp[tr]), 'mt': inp['mt'].transform(mt[tr])}
    Ite = {'sp': inp['sp'].transform(sp[te]), 'mt': inp['mt'].transform(mt[te])}
    pca = PCA(n_components=2).fit(np.hstack([Zt['sp'], Zt['mt']]))
    proj = lambda obs, Zo, Zm: pca.transform(np.hstack([Zo, Zm]) if obs == 'sp' else np.hstack([Zm, Zo]))
    other = {'sp': 'mt', 'mt': 'sp'}
    n_te, rows = len(te), []
    subj_tr, subj_te = subj[tr], subj[te]
    subj_mean = {k: pd.DataFrame(Zt[k]).groupby(subj_tr).mean() for k in ('sp', 'mt')}
    has_subj = np.isin(subj_te, subj_tr)

    def subject_fill(oth):
        out = np.zeros((n_te, Zt[oth].shape[1]))
        out[has_subj] = subj_mean[oth].loc[subj_te[has_subj]].values
        return out

    est = {m: {} for m in ['oracle', 'mean', 'knn', 'rf', 'subject_mean', 'subject+knn']}
    secs = {m: 0.0 for m in est}
    full = pca.transform(np.hstack([Zte['sp'], Zte['mt']]))
    for obs in ('sp', 'mt'):
        oth = other[obs]
        est['oracle'][obs] = full
        est['mean'][obs] = proj(obs, Zte[obs], np.zeros((n_te, Zt[oth].shape[1])))
        t0 = time.time()
        knn_hat = KNeighborsRegressor(5).fit(Itr[obs], Zt[oth]).predict(Ite[obs])
        secs['knn'] += time.time() - t0
        est['knn'][obs] = proj(obs, Zte[obs], knn_hat)
        t0 = time.time()
        rf_hat = RandomForestRegressor(200, n_jobs=-1, random_state=seed).fit(Itr[obs], Zt[oth]).predict(Ite[obs])
        secs['rf'] += time.time() - t0
        est['rf'][obs] = proj(obs, Zte[obs], rf_hat)
        sm = subject_fill(oth)
        est['subject_mean'][obs] = proj(obs, Zte[obs], sm)
        est['subject+knn'][obs] = proj(obs, Zte[obs], np.where(has_subj[:, None], (sm + knn_hat) / 2, knn_hat))
    D_te = D_gt[np.ix_(te, te)]
    for m, e in est.items():
        mixed = np.where((np.arange(n_te) % 2 == 0)[:, None], e['sp'], e['mt'])
        for scen, Pm in [('species_only', e['sp']), ('mtb_only', e['mt']), ('mixed', mixed)]:
            rows.append(dict(method=m, scenario=scen, mantel_r=mantel_r(squareform(pdist(Pm)), D_te),
                             seconds=secs[m], frac_with_subject=has_subj.mean()))
    return rows


rows = []
for n in du.LONGITUDINAL:
    sp, mt = COMPLETE[n]['sp'].values, COMPLETE[n]['mtb'].values
    subj = COMPLETE[n]['meta']['Subject'].astype(str).values
    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(sp)):
        for r in run_fold_subject(sp, mt, subj, tr, te, GT[n]):
            rows.append(dict(dataset=du.SHORT[n], fold=fold, **r))
SUBJ_RES = pd.DataFrame(rows)
RES.table(SUBJ_RES, '3_6_subject_baseline_long', index=False, show=False)
order15 = ['oracle', 'mean', 'knn', 'rf', 'subject_mean', 'subject+knn']
print('test samples whose subject has other samples in train:',
      SUBJ_RES.groupby('dataset')['frac_with_subject'].mean().round(2).to_dict())
for scen in SCENARIOS:
    print(f'\n=== scenario = {scen} (sample-level KFold, mean Mantel r)')
    RES.table(SUBJ_RES[SUBJ_RES.scenario == scen].pivot_table(index='dataset', columns='method', values='mantel_r')[order15],
              f'3_6_subject_baseline_{scen}', round_=3)

# %% [markdown]
# <div dir="rtl" align="right">
#
# ## 3.7 בדיקות רובסטיות ושפיות (`imputation_checks.py`)
# מודול נפרד עם מדד משלו (Mantel על log10 z-scored, ומסכה של תאים בודדים ולא omic שלם), כדי לבדוק שהמסקנות
# לא תלויות בהגדרות: דליפה בין folds (KFold מול GroupKFold), דליפה ב-preprocessing, בקרה שלילית (ערבוב עמודות),
# בקרה חיובית (דאטה סינתטי), מנגנון חוסר (MCAR/MNAR), עקומת למידה, העברה Franzosa ↔ iHMP, וסטטיסטיקה ברמת הדאטהסט.
# הגדרות כמו בקולב (הרצה מהירה): 3 folds, 150 פיצ'רים לבלוק, seed 0, בלי `lgbm_imp` ו-`ens_ridge_knn`.
#
# **תיקונים במודול:** (1) `load_dataset` מילא דגימות שחסר להן omic שלם ב-0 והתייחס אליהן כמלאות (כ-40% מהדגימות).
# עכשיו נלקחות רק הדגימות המלאות, ולכן המספרים שונים מההרצה בקולב. (2) מזהה הדגימה נלקח מעמודת `Sample`
# (ב-Erawijantari העמודה הראשונה היא `Dataset`). בקולב זה היה patch בתוך התא, ועכשיו זה חלק מהמודול.
#
# </div>

# %%
import io
import contextlib
import imputation_checks as ic

ic.DATA_DIR = str(config.RAW_DIR)
ic.OUT_DIR = str(RES.tab_dir)
ic.load_dataset.__defaults__ = (ic.DATA_DIR,)
models = ic.default_models()
for k in ['lgbm_imp', 'ens_ridge_knn']:
    models.pop(k, None)
fast = dict(n_splits=3, max_features_per_block=150, seeds=[0],
            missingness_grid=dict(rates=[0.3], mechanisms=['mcar', 'mnar']), learning_fracs=[0.5, 1.0])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    IC = ic.main(models=models, cfg=fast, quick=True)
log = buf.getvalue()
(RES.root / 'imputation_checks_report.txt').write_text(log)
print(log[log.find('\n', max(0, log.rfind('saved'))):] if 'saved' in log else log[-6000:])

# %%
RES.summary()
