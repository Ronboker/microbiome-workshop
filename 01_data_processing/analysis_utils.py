"""Shared analysis functions: the course ground truth, Mantel, PCoA, PERMANOVA, differential abundance,
the LogZ input transform of the benchmark, subject-grouped folds, and a helper that saves every
figure and table of a notebook into its results/ folder."""
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu, pearsonr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

try:
    from IPython.display import display
except ImportError:                     # outside Jupyter
    display = print


# ------------------------------------------------------------------ distances and the ground truth
def pc_distance(X, n_components=2):
    """PCA to 2 components, then the Euclidean distance between every pair of samples."""
    pcs = PCA(n_components=n_components).fit_transform(X)
    return squareform(pdist(pcs)), pcs


def ground_truth(sp, mt):
    """The course ground truth: StandardScaler on both omics (raw values) -> 2 PCs -> Euclidean distance."""
    X = pd.concat([sp, mt], axis=1).values
    return pc_distance(StandardScaler().fit_transform(X))


def single_modality_distance(df):
    """The same as ground_truth, on one omic only."""
    return pc_distance(StandardScaler().fit_transform(df.values))


def mantel_r(D1, D2):
    """Pearson correlation between the upper triangles of two distance matrices (the course score)."""
    return pearsonr(squareform(D1, checks=False), squareform(D2, checks=False))[0]


def mantel_test(D1, D2, n_perm=999, rng=None):
    """Mantel r and a one-sided permutation p (rows + columns of D2 permuted together)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    iu = np.triu_indices_from(D1, k=1)
    x = (D1[iu] - D1[iu].mean()) / D1[iu].std()
    y0 = D2[iu]
    r_obs = np.mean(x * (y0 - y0.mean()) / y0.std())
    n, hits = D1.shape[0], 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        y = D2[np.ix_(p, p)][iu]
        hits += np.mean(x * (y - y.mean()) / y.std()) >= r_obs
    return r_obs, (hits + 1) / (n_perm + 1)


# ------------------------------------------------------------------ ordination and group tests
def pcoa(Dm, k=2):
    n = len(Dm)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (Dm ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(vals)[::-1][:k]
    coords = vecs[:, idx] * np.sqrt(np.maximum(vals[idx], 0))
    explained = vals[idx] / vals[vals > 0].sum()
    return coords, explained


def permanova(Dm, labels, n_perm=199, seed=0):
    """Returns pseudo-F, R2 and the permutation p."""
    labels = np.asarray(labels)
    D2, N = Dm ** 2, len(labels)

    def pseudo_f(lab):
        groups = np.unique(lab)
        ss_t = D2[np.triu_indices(N, 1)].sum() / N
        ss_w = sum(D2[np.ix_(lab == g, lab == g)][np.triu_indices((lab == g).sum(), 1)].sum() / (lab == g).sum()
                   for g in groups)
        a = len(groups)
        return ((ss_t - ss_w) / (a - 1)) / (ss_w / (N - a)), 1 - ss_w / ss_t

    f0, r2 = pseudo_f(labels)
    rng = np.random.default_rng(seed)
    perm = [pseudo_f(rng.permutation(labels))[0] for _ in range(n_perm)]
    p = (1 + sum(f >= f0 for f in perm)) / (n_perm + 1)
    return f0, r2, p


def bh_fdr(p):
    """Benjamini-Hochberg: p-values -> q-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def diff_abundance(X, meta):
    """X: samples x features (normalized). One mean per person, Mann-Whitney disease vs healthy, BH q.
    effect = mean(disease) - mean(healthy)."""
    df = X.join(meta[['Subject', 'is_healthy']]).groupby('Subject').mean()
    y = df.pop('is_healthy').round().astype(int)
    rows = []
    for c in df.columns:
        a, b = df.loc[y == 0, c], df.loc[y == 1, c]
        p = mannwhitneyu(a, b).pvalue if a.nunique() + b.nunique() > 2 else 1.0
        rows.append({'feature': c, 'effect': a.mean() - b.mean(), 'p': p})
    res = pd.DataFrame(rows).set_index('feature')
    res['q'] = bh_fdr(res['p'].values)
    return res.sort_values('p')


# ------------------------------------------------------------------ benchmark helpers
FLOOR_ORDERS = 4   # a value 10^4 times smaller than the metabolite median is a "floor", not a measurement


def floor_mask(X, floor_orders=FLOOR_ORDERS):
    pos = np.where(X > 0, X, np.nan)
    med = np.nanmedian(pos, axis=0)
    thr = np.where(np.isfinite(med), med / 10 ** floor_orders, 0)
    return (X > 0) & (X < thr)


class LogZ:
    """Input transform of the benchmark models, fit on train only.
    mode: 'raw' / 'log' / 'log+detect' / 'log+clip' / 'log+detect+clip'"""

    def __init__(self, mode, clip_z=4.0, floor_orders=FLOOR_ORDERS, min_frac=0.05, max_frac=0.95):
        self.mode = mode
        self.use_log, self.detect, self.clip = 'log' in mode, 'detect' in mode, 'clip' in mode
        self.clip_z, self.floor_orders, self.min_frac, self.max_frac = clip_z, floor_orders, min_frac, max_frac

    def _detected(self, X):
        return (X > 0) & (X >= self.thr)

    def _prep(self, X):
        return np.where(self._detected(X) | (X == 0), X, 0.0) if self.detect else X

    def _t(self, X):
        return np.log(np.clip(X, self.eps, None)) if self.use_log else X

    def fit(self, X):
        med = np.nanmedian(np.where(X > 0, X, np.nan), axis=0)
        self.thr = np.where(np.isfinite(med), med / 10 ** self.floor_orders, 0)
        Xp = self._prep(X)
        if self.use_log:
            m = np.where(Xp > 0, Xp, np.inf).min(axis=0)
            self.eps = np.where(np.isfinite(m), m / 2, 1e-12)
        self.sc = StandardScaler().fit(self._t(Xp))
        if self.detect:
            und = 1 - self._detected(X).mean(axis=0)
            self.det_cols = np.where((und >= self.min_frac) & (und <= self.max_frac))[0]
        return self

    def transform(self, X):
        Z = self.sc.transform(self._t(self._prep(X)))
        if self.clip:
            Z = np.clip(Z, -self.clip_z, self.clip_z)
        if self.detect and len(self.det_cols):
            Z = np.hstack([Z, self._detected(X)[:, self.det_cols].astype(float)])
        return Z


def group_folds(groups, n_splits, seed):
    """Subject-grouped folds with shuffling: each subject is entirely in one fold; the split depends on the seed."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.unique(groups))
    fold_of = {g: i % n_splits for i, g in enumerate(order)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n_splits)]


def n_folds_for(groups, wanted=5):
    """Fewer subjects -> fewer folds (the rule used in the Colab notebook)."""
    return max(2, min(wanted, len(np.unique(groups)) // 8 or 2))


# ------------------------------------------------------------------ saving results
def _slug(name):
    """'per_dataset/X Y' -> 'per_dataset/X_Y' (a '/' makes a subfolder)."""
    return '/'.join(re.sub(r'[^A-Za-z0-9._+-]+', '_', p).strip('_') for p in name.split('/'))


class Results:
    """res = Results(folder); res.fig('name') saves the current figure as results/figures/name.png and shows it;
    res.table(df, 'name') saves results/tables/name.csv and displays it."""

    def __init__(self, folder):
        self.root = Path(folder)
        self.fig_dir = self.root / 'figures'
        self.tab_dir = self.root / 'tables'
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.tab_dir.mkdir(parents=True, exist_ok=True)
        self.saved = []
        self.t0 = time.time()

    def fig(self, name, fig=None, dpi=150, show=True):
        fig = fig or plt.gcf()
        path = self.fig_dir / f'{_slug(name)}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        self.saved.append(path)
        if show:
            plt.show()
        plt.close(fig)
        return path

    def table(self, df, name, index=True, show=True, round_=None):
        path = self.tab_dir / f'{_slug(name)}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=index)
        self.saved.append(path)
        if show:
            display(df.round(round_) if round_ is not None else df)
        return path

    def summary(self):
        figs = sorted(p.name for p in self.saved if p.suffix == '.png')
        tabs = sorted(p.name for p in self.saved if p.suffix == '.csv')
        print(f'{len(figs)} figures in {self.fig_dir}\n{len(tabs)} tables in {self.tab_dir}')
        print(f'run time: {(time.time() - self.t0) / 60:.1f} min')
