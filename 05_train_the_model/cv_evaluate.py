"""Evaluation of the cross validation (run_cv.py): GRAPE and the baselines on the same folds,
every omic separately, then the mean of the two omics.

Run from this folder (no GPU needed):
    python cv_evaluate.py --runs <the --out folder of run_cv.py>    GRAPE + baselines
    python cv_evaluate.py                                           baselines only

Input   ../04_data_processing_kegg/09_cv_folds/output/fold<k>/   graph.npz, nodes.tsv, zscore_stats.tsv
        ../04_data_processing_kegg/05_train_validation_test_split/output/{train,validation}.tsv
                    raw values of the CV pool (for Mantel; the test part is not read)
        <runs>/cv/fold<k>/predictions.npz (folds 1-4) and <runs>/grid/hide_frac_<winner>/predictions.npz
                    (fold 0, the grid fold; winner from <runs>/cv/cv_settings.json)
Output  results/cv/cv_long.tsv        fold x method x scenario x dataset x omic x metric
        results/cv/cv_per_fold.tsv    the main scores of every fold and method
        results/cv/cv_summary.tsv     mean +- sd over folds 1-4 (fold 0 apart: it chose hide_frac)
        results/cv/cv_mantel_per_dataset.tsv
        results/cv/cv_per_omic.png

Methods (all predict the same hidden edges of the fold's validation patients, all learn on the
fold's 'fit' patients only)
    grape   predictions of run_cv.py (weights of the best early-stopping epoch)
    mean    0 = the fit mean of the feature (in z)
    ridge   per dataset: RidgeCV(alphas = logspace(-1, 4, 12)) from the visible omic's z to the
            hidden omic's z (as in step 3)
    oracle  the true values: only a ceiling for Mantel (PCA is fit on the fit patients, so it is
            not exactly 1)
Scenarios   sp_hidden (species hidden for every validation patient), mtb_hidden (metabolites
            hidden), mixed (half / half, val_hide_mixed of step 4/09)
Metrics
    MAE, RMSE   on the hidden z values, per omic (sp_hidden -> species, mtb_hidden -> metabolites),
                over all datasets together and per dataset.
                balanced = mean of the two omics: (MAE species hidden + MAE metabolites hidden) / 2
    Mantel r    the project score, per dataset: the hidden omic back to raw values
                (x = exp(z * std + mean) - c, with the fold's numbers; features that were constant
                in fit get the fit mean), with the true visible omic -> 2 PCs -> distances between
                the dataset's validation patients, against the course ground truth (StandardScaler
                on both raw omics, PCA(2), Euclidean) computed on all the pool samples of the dataset.
                Two ways to fit StandardScaler + PCA (as pca_fit in step 3):
                  mantel           (main) on all the pool samples of the dataset together: the
                                   fit + inner patients with their true values, the validation
                                   patients imputed. This is how the course scores a submission;
                                   a perfect imputation gives exactly the ground truth (oracle = 1).
                  mantel_trainpca  on the fit patients only, validation projected (step 3.2). Here
                                   the oracle is far below 1 in some datasets (iHMP ~0.35, below the
                                   mean imputation), so it is reported only as a second view.
                balanced = mean of sp_hidden and mtb_hidden; then the mean over datasets.
                Erawijantari has 4-5 validation patients per fold (6-10 pairs): its Mantel is noisy.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEP4 = ROOT / '04_data_processing_kegg'
FOLD_DIR = STEP4 / '09_cv_folds' / 'output'
STEP5 = STEP4 / '05_train_validation_test_split' / 'output'
STEP3 = STEP4 / '03_merge_all_datasets' / 'output'
sys.path.insert(0, str(ROOT / '01_data_processing'))
from analysis_utils import ground_truth, mantel_r            # noqa: E402

OUT_DIR = HERE / 'results' / 'cv'
N_FOLDS = 5
REPORT_FOLDS = [1, 2, 3, 4]          # fold 0 chose hide_frac (grid): reported apart
SCENARIOS = {'sp_hidden': 0, 'mtb_hidden': 1, 'mixed': None}
OMIC = {0: 'species', 1: 'metabolites'}
METHODS = ['grape', 'ridge', 'mean', 'oracle']


def read(path):
    return pd.read_csv(path, sep='\t', quoting=csv.QUOTE_NONE, low_memory=False)


class Fold:
    """Everything of one fold: the z matrix, roles, feature nodes, z-score numbers."""

    def __init__(self, k, fold_dir):
        d = Path(fold_dir) / f'fold{k}'
        g = np.load(d / 'graph.npz')
        nodes = read(d / 'nodes.tsv')
        self.k, self.stats = k, read(d / 'zscore_stats.tsv')
        self.n_pat = int(g['n_patients'])
        pat = nodes.iloc[:self.n_pat]
        self.sample, self.dataset = pat['name'].to_numpy(), pat['Dataset'].to_numpy()
        feat = nodes.iloc[self.n_pat:]
        self.features = feat['name'].tolist()
        self.feat_pos = {f: i for i, f in enumerate(self.features)}
        self.feat_omic = (feat['type'] == 'metabolite').to_numpy().astype(int)
        E = len(g['edge_omic'])
        self.src = g['edge_index'][0, :E]
        self.fpos = g['edge_index'][1, :E] - self.n_pat
        self.val = g['edge_attr'][:E, 0].astype(float)
        self.omic = g['edge_omic'].astype(int)
        self.role, self.hide_mixed = g['patient_role'], g['val_hide_mixed']
        self.Z = np.full((self.n_pat, len(self.features)), np.nan)
        self.Z[self.src, self.fpos] = self.val

    def hide_of_patient(self, scenario):
        o = SCENARIOS[scenario]
        return self.hide_mixed.astype(int) if o is None else np.full(self.n_pat, o)

    def targets(self, scenario):
        """Mask over the edges: the hidden edges of the validation patients in this scenario."""
        return (self.role[self.src] == 1) & (self.omic == self.hide_of_patient(scenario)[self.src])


def ridge_matrix(f):
    """[n_pat x n_feat] z predicted from the other omic (per dataset), for the validation patients."""
    P = np.full(f.Z.shape, np.nan)
    for ds in np.unique(f.dataset):
        fit = np.nonzero((f.role == 0) & (f.dataset == ds))[0]
        val = np.nonzero((f.role == 1) & (f.dataset == ds))[0]
        has = ~np.isnan(f.Z[fit]).any(axis=0)              # the features the dataset has edges to
        for o in (0, 1):
            cin, cout = np.nonzero(has & (f.feat_omic == 1 - o))[0], np.nonzero(has & (f.feat_omic == o))[0]
            m = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(f.Z[np.ix_(fit, cin)], f.Z[np.ix_(fit, cout)])
            P[np.ix_(val, cout)] = m.predict(f.Z[np.ix_(val, cin)])
    return P


def grape_matrices(f, path):
    """{scenario: [n_pat x n_feat] GRAPE predictions} from predictions.npz."""
    p = np.load(path)
    out = {}
    for s in SCENARIOS:
        M = np.full(f.Z.shape, np.nan)
        M[p[s + '_patient'], p[s + '_feature'] - f.n_pat] = p[s + '_pred']
        t = f.targets(s)
        assert len(p[s + '_pred']) == t.sum(), f'fold {f.k} {s}: not the edges of this fold graph'
        assert np.allclose(p[s + '_true'], f.Z[p[s + '_patient'], p[s + '_feature'] - f.n_pat], atol=1e-5)
        out[s] = M
    return out


def edge_metrics(f, method, s, pred, rows):
    t = f.targets(s)
    err = pred - f.val[t]
    ds, om = f.dataset[f.src[t]], f.omic[t]
    for o in np.unique(om):
        for d in ['all'] + sorted(np.unique(ds)):
            m = (om == o) & ((ds == d) if d != 'all' else True)
            rows += [dict(fold=f.k, method=method, scenario=s, dataset=d, omic=OMIC[o], metric=name, value=v, n=int(m.sum()))
                     for name, v in (('mae', np.abs(err[m]).mean()), ('rmse', np.sqrt((err[m] ** 2).mean())))]


def mantel_metrics(f, method, s, Zhat, pool, gt, ds_cols, rows):
    hide = f.hide_of_patient(s)
    for ds in sorted(np.unique(f.dataset)):
        cols, col_omic = ds_cols[ds]
        val = np.nonzero((f.role == 1) & (f.dataset == ds))[0]
        fit = np.nonzero((f.role == 0) & (f.dataset == ds))[0]
        raw_fit = pool.loc[f.sample[fit], cols].to_numpy(float)
        raw_true = pool.loc[f.sample[val], cols].to_numpy(float)
        st = f.stats[f.stats['Dataset'] == ds].set_index('feature').reindex(cols)
        fp = np.array([f.feat_pos.get(c, -1) for c in cols])
        has = (fp >= 0) & st['std'].notna().to_numpy()
        H = hide[val][:, None] == col_omic[None, :]                     # hidden cells
        Zp = np.full(raw_true.shape, np.nan)
        Zp[:, has] = Zhat[np.ix_(val, fp[has])]
        back = np.clip(np.exp(Zp * st['std'].to_numpy() + st['mean'].to_numpy()) - st['c'].to_numpy(), 0, None)
        raw_hat = np.where(H & has, back, raw_true)
        raw_hat = np.where(H & ~has, raw_fit.mean(axis=0)[None, :], raw_hat)
        assert np.isfinite(raw_hat).all(), (f.k, method, s, ds)
        D_gt, pos = gt[ds]
        idx = [pos[x] for x in f.sample[val]]
        # main: StandardScaler + PCA on the whole pool of the dataset (rest true, validation imputed)
        rest = np.nonzero((f.role != 1) & (f.dataset == ds))[0]
        X = np.vstack([pool.loc[f.sample[rest], cols].to_numpy(float), raw_hat])
        pcs = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))[len(rest):]
        # second view: fit on the fit patients only, validation projected
        sc = StandardScaler().fit(raw_fit)
        pca = PCA(n_components=2).fit(sc.transform(raw_fit))
        for metric, P in (('mantel', pcs), ('mantel_trainpca', pca.transform(sc.transform(raw_hat)))):
            r = mantel_r(D_gt[np.ix_(idx, idx)], squareform(pdist(P))) if len(val) >= 4 else np.nan
            rows.append(dict(fold=f.k, method=method, scenario=s, dataset=ds, omic='both', metric=metric, value=r, n=len(val)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=None)                  # run_cv.py --out folder (None: baselines only)
    ap.add_argument('--fold_dir', default=str(FOLD_DIR))
    ap.add_argument('--out', default=str(OUT_DIR))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- raw values of the pool, the features of every dataset, the ground truth per dataset
    pool = pd.concat([read(STEP5 / 'train.tsv'), read(STEP5 / 'validation.tsv')], ignore_index=True).set_index('Sample')
    feats = read(STEP3 / 'feature_table.tsv')
    feats['datasets'] = feats['datasets'].str.split(';')
    ds_cols, gt = {}, {}
    for ds in sorted(pool['Dataset'].unique()):
        sp = [c for c, t, d in zip(feats['column'], feats['type'], feats['datasets']) if ds in d and t == 'species']
        mt = [c for c, t, d in zip(feats['column'], feats['type'], feats['datasets']) if ds in d and t == 'metabolite']
        ds_cols[ds] = (sp + mt, np.array([0] * len(sp) + [1] * len(mt)))
        rows = pool[pool['Dataset'] == ds]
        D, _ = ground_truth(rows[sp].astype(float), rows[mt].astype(float))
        gt[ds] = (D, {x: i for i, x in enumerate(rows.index)})

    # ---- GRAPE runs
    grape = {}
    if args.runs:
        runs = Path(args.runs)
        for k in REPORT_FOLDS:
            p = runs / 'cv' / f'fold{k}' / 'predictions.npz'
            if p.exists():
                grape[k] = p
        settings = runs / 'cv' / 'cv_settings.json'
        if settings.exists():
            h = json.loads(settings.read_text())['hide_frac']
            p = runs / 'grid' / f'hide_frac_{h}' / 'predictions.npz'
            if p.exists():
                grape[0] = p
        print('GRAPE predictions found for folds', sorted(grape))

    rows = []
    for k in range(N_FOLDS):
        f = Fold(k, args.fold_dir)
        R = ridge_matrix(f)
        G = grape_matrices(f, grape[k]) if k in grape else None
        for s in SCENARIOS:
            t = f.targets(s)
            tp, tf = f.src[t], f.fpos[t]
            preds = {'mean': np.zeros(t.sum()), 'ridge': R[tp, tf], 'oracle': f.val[t]}
            if G is not None:
                preds['grape'] = G[s][tp, tf]
            for method, pred in preds.items():
                assert np.isfinite(pred).all(), (k, method, s)
                if method != 'oracle':
                    edge_metrics(f, method, s, pred, rows)
                Zhat = f.Z.copy()
                Zhat[tp, tf] = pred
                mantel_metrics(f, method, s, Zhat, pool, gt, ds_cols, rows)
        print(f'fold {k} done')
    long = pd.DataFrame(rows)
    long.to_csv(out / 'cv_long.tsv', sep='\t', index=False)

    # ---- main scores per fold: per omic, then the mean of the two omics
    def pick(metric, scenario, omic, dataset='all'):
        q = long[(long.metric == metric) & (long.scenario == scenario) & (long.omic == omic) & (long.dataset == dataset)]
        return q.set_index(['fold', 'method'])['value']

    def mantel(scenario, metric='mantel'):
        q = long[(long.metric == metric) & (long.scenario == scenario)]
        return q.groupby(['fold', 'method'])['value'].mean()            # mean over datasets

    per_fold = pd.DataFrame({
        'mae_species_hidden': pick('mae', 'sp_hidden', 'species'),
        'mae_metabolites_hidden': pick('mae', 'mtb_hidden', 'metabolites'),
        'rmse_species_hidden': pick('rmse', 'sp_hidden', 'species'),
        'rmse_metabolites_hidden': pick('rmse', 'mtb_hidden', 'metabolites'),
        'mantel_species_hidden': mantel('sp_hidden'),
        'mantel_metabolites_hidden': mantel('mtb_hidden'),
        'mantel_mixed': mantel('mixed'),
        'mantel_trainpca_species_hidden': mantel('sp_hidden', 'mantel_trainpca'),
        'mantel_trainpca_metabolites_hidden': mantel('mtb_hidden', 'mantel_trainpca')})
    per_fold.insert(0, 'balanced_mae', per_fold[['mae_species_hidden', 'mae_metabolites_hidden']].mean(axis=1))
    per_fold.insert(1, 'balanced_rmse', per_fold[['rmse_species_hidden', 'rmse_metabolites_hidden']].mean(axis=1))
    per_fold.insert(2, 'balanced_mantel', per_fold[['mantel_species_hidden', 'mantel_metabolites_hidden']].mean(axis=1))
    per_fold['balanced_mantel_trainpca'] = per_fold[['mantel_trainpca_species_hidden',
                                                     'mantel_trainpca_metabolites_hidden']].mean(axis=1)
    per_fold = per_fold.reset_index()
    per_fold.to_csv(out / 'cv_per_fold.tsv', sep='\t', index=False)

    # ---- summary: mean +- sd over folds 1-4, fold 0 apart
    scores = [c for c in per_fold.columns if c not in ('fold', 'method')]
    rep = per_fold[per_fold.fold.isin(REPORT_FOLDS)]
    summary = []
    for method in [m for m in METHODS if m in set(per_fold.method)]:
        r = rep[rep.method == method]
        f0 = per_fold[(per_fold.method == method) & (per_fold.fold == 0)]
        for c in scores:
            summary.append(dict(method=method, score=c, mean=r[c].mean(), sd=r[c].std(ddof=1), n_folds=r[c].notna().sum(),
                                fold0=f0[c].iloc[0] if len(f0) else np.nan))
    summary = pd.DataFrame(summary)
    summary.to_csv(out / 'cv_summary.tsv', sep='\t', index=False)
    mpd = (long[long.metric.str.startswith('mantel') & long.fold.isin(REPORT_FOLDS)]
           .groupby(['metric', 'dataset', 'scenario', 'method']).agg(mean=('value', 'mean'), sd=('value', 'std'),
                                                           n_val_per_fold=('n', 'mean')).reset_index())
    mpd.to_csv(out / 'cv_mantel_per_dataset.tsv', sep='\t', index=False)

    table = summary.assign(v=[f'{m:.3f} +- {s:.3f}' for m, s in zip(summary['mean'], summary['sd'])]).pivot(
        index='score', columns='method', values='v').reindex(scores)
    print(f'\nmean +- sd over folds {REPORT_FOLDS} (fold 0 chose hide_frac; in cv_summary.tsv):')
    print(table[[m for m in METHODS if m in table.columns]].to_string())
    plot(per_fold, out / 'cv_per_omic.png')


def plot(per_fold, path):
    """Two panels (no dual axis): MAE and Mantel r, per omic hidden and their mean (balanced).
    Bars = mean over folds 1-4, dots = the single folds. Static image, light surface."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    color = {'grape': '#257de0', 'ridge': '#f47230', 'mean': '#00b894'}      # categorical slots 1-3
    label = {'grape': 'GRAPE', 'ridge': 'Ridge', 'mean': 'Mean (fit mean)'}
    ink, ink2, grid, axis = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
    methods = [m for m in color if m in set(per_fold.method)]
    rep = per_fold[per_fold.fold.isin(REPORT_FOLDS)]
    panels = [('MAE on the hidden values (z), lower is better',
               ['mae_species_hidden', 'mae_metabolites_hidden', 'balanced_mae']),
              ('Mantel r with the ground truth, higher is better',
               ['mantel_species_hidden', 'mantel_metabolites_hidden', 'balanced_mantel'])]
    groups = ['species hidden', 'metabolites hidden', 'mean of the two']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    w = 0.8 / len(methods)
    ax_top = {t: np.nanmax(rep[cols].to_numpy()) for t, cols in panels}
    for ax, (title, cols) in zip(axes, panels):
        for i, m in enumerate(methods):
            r = rep[rep.method == m]
            xs = np.arange(len(cols)) + (i - (len(methods) - 1) / 2) * w
            means = [r[c].mean() for c in cols]
            ax.bar(xs, means, width=w - 0.03, color=color[m], label=label[m], zorder=2)
            for x, c, v in zip(xs, cols, means):
                ax.scatter(np.full(len(r), x), r[c], s=14, color=ink, alpha=0.55, zorder=3, linewidths=0)
                ax.text(x, 0.015 * ax_top[title], f'{v:.3f}', ha='center', va='bottom', fontsize=7.5,
                        color='#ffffff', zorder=4)       # value inside the bar foot, clear of the dots
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(groups, color=ink)
        ax.set_title(title, fontsize=10, color=ink, loc='left')
        ax.yaxis.grid(True, color=grid, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(axis)
        ax.tick_params(colors=ink2, length=0)
    fig.suptitle(f'Cross validation, folds {REPORT_FOLDS} (bars = mean, dots = single folds; '
                 'oracle Mantel = 1)', fontsize=10, color=ink2, x=0.01, ha='left')
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=len(methods),
               loc='upper right', bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
