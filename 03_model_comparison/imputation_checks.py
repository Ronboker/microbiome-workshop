"""
imputation_checks.py
====================
Sanity / robustness checks for the microbiome-metabolome imputation benchmark
(Mantel r between distance matrices of imputed vs. true test samples).

Checks (each one can be switched on/off in CONFIG):
  1. baseline        - all datasets x conditions x seeds; also feeds checks 9-10
  2. leakage_cv      - longitudinal datasets: KFold vs GroupKFold(subject)
  3. leakage_prep    - preprocessing fit on train only vs on train+test
  4. negative_ctrl   - train columns shuffled independently -> models must fall to ~mean
  5. positive_ctrl   - synthetic low-rank data -> models must clearly beat mean
  6. missingness     - masking rate x mechanism (MCAR / MNAR: low values masked more)
  7. learning_curve  - fraction of train samples used
  8. transfer        - train on dataset A, impute dataset B (shared columns only)
  9. stats           - dataset-level Friedman / Wilcoxon / cluster bootstrap / mixed model
 10. metric_robust   - do model rankings survive other distances + per-feature Spearman?
 11. code_sanity     - non-finite predictions, below-detection predictions, timing per condition

Usage in Colab:
    !pip -q install lightgbm statsmodels
    import imputation_checks as ic
    res = ic.main()                         # real data (edit DATA_DIR / DATASETS below)
    res = ic.main(use_synthetic=True)       # smoke test, ~2-4 min

To test YOUR OWN imputers instead of the built-in ones, pass
    ic.main(models={"name": factory, ...})
where factory(p) returns an object with .fit(X_train) and .transform(X_test_with_nan)
(X are z-scored log10 matrices, samples x features; NaN = masked).
"""

import time
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr, friedmanchisquare, wilcoxon, kendalltau
from sklearn.model_selection import KFold, GroupKFold
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import RidgeCV
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    from statsmodels.tools.sm_exceptions import ConvergenceWarning as _SMCW
    warnings.filterwarnings("ignore", category=_SMCW)
except ImportError:
    pass

# =============================================================================
# CONFIG - edit here
# =============================================================================
DATA_DIR = "/content/drive/MyDrive/Workshop in Microbiome/data"  # set from config.RAW_DIR in model_comparison.py
OUT_DIR = DATA_DIR  # CSVs are written here

# short name -> folder under DATA_DIR. Folder layout assumed (borenstein-lab
# curated format): species.tsv, mtb.tsv, metadata.tsv, samples as rows, first column = sample id.
DATASETS = {
    "Erawijantari": "ERAWIJANTARI_GASTRIC_CANCER_2020",
    "Franzosa": "FRANZOSA_IBD_2019",
    "Mars": "MARS_IBS_2020",
    "Wang": "WANG_ESRD_2020",
    "Yachida": "YACHIDA_CRC_2019",
    "iHMP": "iHMP_IBDMDB_2019",
}
SUBJECT_COL = "Subject"  # metadata column with the subject id (for GroupKFold)

CONDITIONS = {
    "mixed": ["species", "mtb"],
    "species_only": ["species"],
    "mtb_only": ["mtb"],
}

CONFIG = dict(
    n_splits=5,
    seeds=[0, 1, 2],             # baseline seeds; other checks use seeds[0]
    mask_rate=0.2,               # fraction of test entries / features hidden
    mask_mechanism="mcar",       # "mcar" or "mnar"
    mask_mode="entry",           # "entry" (random cells) or "feature" (whole columns hidden in test)
    fit_on="complete",           # imputers fit on complete train ("complete") or on masked train ("masked")
    min_prevalence=0.1,          # feature filter, computed on TRAIN only
    max_features_per_block=300,  # keep top-variance features per block (TRAIN only); None = all
    run=dict(baseline=True, leakage_cv=True, leakage_prep=True, negative_ctrl=True,
             positive_ctrl=True, missingness=True, learning_curve=True, transfer=True),
    missingness_grid=dict(rates=[0.1, 0.3, 0.5], mechanisms=["mcar", "mnar"]),
    learning_fracs=[0.25, 0.5, 1.0],
    transfer_pairs=[("Franzosa", "iHMP"), ("iHMP", "Franzosa")],
    focus_condition="mixed",     # condition used by checks 3, 4, 6, 7, 8
    main_metric="mantel_euclid_z",
)


# =============================================================================
# Data loading
# =============================================================================
def _read_tsv(path):
    # the sample id is the "Sample" column when there is one (in Erawijantari's metadata the first column
    # is "Dataset"); otherwise the first column. This was a patch in the Colab cell, now part of the module.
    df = pd.read_csv(path, sep="\t")
    df = df.set_index("Sample") if "Sample" in df.columns else df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    return df


def load_dataset(short_name, base=DATA_DIR):
    """Return dict(species=DataFrame, mtb=DataFrame, groups=Series|None), rows aligned.
    ADAPT THIS if your files are named or shaped differently."""
    d = f"{base}/{DATASETS.get(short_name, short_name)}"
    sp = _read_tsv(f"{d}/species.tsv")
    mt = _read_tsv(f"{d}/mtb.tsv")
    meta = _read_tsv(f"{d}/metadata.tsv")
    idx = sp.index.intersection(mt.index).intersection(meta.index)
    # FIX (2026-12-12): samples whose species or metabolite row is entirely NaN are the samples that are
    # missing an omic. Before this fix they were filled with 0 below and treated as complete samples.
    complete = sp.loc[idx].notna().any(axis=1) & mt.loc[idx].notna().any(axis=1)
    idx = idx[complete.values]
    sp = sp.loc[idx].apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    mt = mt.loc[idx].apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    groups = None
    if SUBJECT_COL in meta.columns:
        g = meta.loc[idx, SUBJECT_COL].astype(str)
        if g.nunique() < len(g):  # repeated subjects -> longitudinal
            groups = g
    return dict(species=sp, mtb=mt, groups=groups)


def make_synthetic(n_subj=40, per_subj=3, n_sp=120, n_mtb=80, k=5, subj_effect=1.5,
                   noise=0.6, seed=0, structure=True):
    """Low-rank species+metabolite data with a subject effect. structure=False -> pure noise."""
    rng = np.random.default_rng(seed)
    n = n_subj * per_subj
    subj = np.repeat(np.arange(n_subj), per_subj)
    Z = rng.normal(size=(n, k))
    if subj_effect:
        Z += subj_effect * rng.normal(size=(n_subj, k))[subj]
    if not structure:
        Z = rng.normal(size=(n, k))
        Lsp, Lmt = rng.normal(size=(n, n_sp)), rng.normal(size=(n, n_mtb))
    else:
        Lsp = Z @ rng.normal(size=(k, n_sp)) + noise * rng.normal(size=(n, n_sp))
        Lmt = Z @ rng.normal(size=(k, n_mtb)) + noise * rng.normal(size=(n, n_mtb))
    sp = np.exp(Lsp)
    sp[rng.random(sp.shape) < 0.4] = 0          # sparsity
    sp = sp / sp.sum(1, keepdims=True)
    mt = np.exp(2 + Lmt)
    idx = [f"s{i}" for i in range(n)]
    return dict(
        species=pd.DataFrame(sp, index=idx, columns=[f"sp{j}" for j in range(n_sp)]),
        mtb=pd.DataFrame(mt, index=idx, columns=[f"m{j}" for j in range(n_mtb)]),
        groups=pd.Series([f"subj{s}" for s in subj], index=idx),
    )


# =============================================================================
# Preprocessing (fit on TRAIN only unless told otherwise)
# =============================================================================
class Prep:
    """Per block: prevalence filter, pseudocount = half min positive, log10, top-variance cap;
    then z-score of the concatenated log matrix. All parameters come from the data given to fit()."""

    def __init__(self, min_prev=0.1, max_feat=300):
        self.min_prev, self.max_feat = min_prev, max_feat

    def fit(self, blocks):
        self.cols, self.pc, self.slices = {}, {}, {}
        logs, start = [], 0
        for b, df in blocks.items():
            v = df.values.astype(float)
            keep = (v > 0).mean(0) >= self.min_prev
            if keep.sum() < 2:
                keep = (v > 0).mean(0) > 0
            pos = v[v > 0]
            self.pc[b] = pos.min() / 2 if pos.size else 1e-6
            lv = np.log10(v[:, keep] + self.pc[b])
            cols = df.columns[keep]
            if self.max_feat and lv.shape[1] > self.max_feat:
                top = np.argsort(lv.var(0))[::-1][: self.max_feat]
                cols, lv = cols[top], lv[:, top]
            self.cols[b] = cols
            self.slices[b] = slice(start, start + len(cols))
            start += len(cols)
            logs.append(lv)
        L = np.hstack(logs)
        self.mu = L.mean(0)
        sd = L.std(0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        return self

    def log(self, blocks):
        return np.hstack([np.log10(blocks[b][self.cols[b]].values.astype(float) + self.pc[b])
                          for b in self.cols])

    def transform(self, blocks):
        return (self.log(blocks) - self.mu) / self.sd

    def inverse_log(self, Z):
        return Z * self.sd + self.mu

    def to_raw(self, Z):
        """Back to the raw scale per block. Returns (dict block->array, frac of values < 0 before clipping)."""
        L = self.inverse_log(Z)
        out, neg, tot = {}, 0, 0
        for b, s in self.slices.items():
            r = 10 ** L[:, s] - self.pc[b]
            neg += (r < -1e-12 * self.pc[b]).sum()
            tot += r.size
            out[b] = np.clip(r, 0, None)
        return out, neg / max(tot, 1)


# =============================================================================
# Models (replace with your own via main(models=...))
# =============================================================================
class Ensemble:
    def __init__(self, members):
        self.members = members

    def fit(self, X):
        for m in self.members:
            m.fit(X)
        return self

    def transform(self, X):
        return np.mean([m.transform(X) for m in self.members], axis=0)


def default_models():
    m = {
        "mean": lambda p: SimpleImputer(strategy="mean"),
        "median": lambda p: SimpleImputer(strategy="median"),
        "knn": lambda p: KNNImputer(n_neighbors=5),
        "ridge_imp": lambda p: IterativeImputer(RidgeCV(alphas=np.logspace(-1, 3, 9)), max_iter=5,
                                                n_nearest_features=min(50, p - 1), random_state=0),
    }
    try:
        from lightgbm import LGBMRegressor

        m["lgbm_imp"] = lambda p: IterativeImputer(
            LGBMRegressor(n_estimators=40, num_leaves=15, learning_rate=0.1, verbose=-1, n_jobs=-1),
            max_iter=2, n_nearest_features=min(30, p - 1), random_state=0)
    except ImportError:
        print("lightgbm not installed - skipping lgbm_imp")
    m["ens_ridge_knn"] = lambda p: Ensemble([m["ridge_imp"](p), m["knn"](p)])
    return m


# =============================================================================
# Masking and metrics
# =============================================================================
def make_mask(L_test, rate, mechanism, mode, rng):
    n, p = L_test.shape
    if mode == "feature":
        mask = np.zeros((n, p), bool)
        mask[:, rng.choice(p, max(1, int(round(rate * p))), replace=False)] = True
        return mask
    if mechanism == "mcar":
        return rng.random((n, p)) < rate
    if mechanism == "mnar":  # low values (incl. zeros) more likely to be missing; mean prob ~= rate
        ranks = pd.DataFrame(L_test).rank(pct=True).values
        prob = np.clip(rate * 2 * (1 - ranks + 0.5 / n), 0, 1)
        return rng.random((n, p)) < prob
    raise ValueError(mechanism)


def mantel_r(A, B, metric="euclidean"):
    da, db = pdist(A, metric), pdist(B, metric)
    ok = np.isfinite(da) & np.isfinite(db)
    if ok.sum() < 3 or da[ok].std() == 0 or db[ok].std() == 0:
        return np.nan
    return pearsonr(da[ok], db[ok])[0]


def compute_metrics(X_true, P, mask, prep):
    out = {}
    out["mantel_euclid_z"] = mantel_r(X_true, P)
    # imputed part only. Defined only when whole columns are hidden (mask_mode='feature'):
    # with random-cell masking, distances on masked cells track the mask pattern itself
    # (how many cells each pair has hidden) and give spurious 'signal' even on noise.
    cols = mask.all(0)
    feature_mask = cols.any() and np.array_equal(mask, np.broadcast_to(cols, mask.shape))
    out["mantel_masked_only"] = mantel_r(X_true[:, cols], P[:, cols]) if feature_mask else np.nan
    # Aitchison (CLR per block on log scale)
    Lt, Lp = prep.inverse_log(X_true), prep.inverse_log(P)
    clr = lambda L: np.hstack([L[:, s] - L[:, s].mean(1, keepdims=True) for s in prep.slices.values()])
    out["mantel_aitchison"] = mantel_r(clr(Lt), clr(Lp))
    # Bray-Curtis on raw scale, per block, averaged
    raw_t, _ = prep.to_raw(X_true)
    raw_p, frac_neg = prep.to_raw(P)
    out["mantel_bray"] = np.nanmean([mantel_r(raw_t[b], raw_p[b], "braycurtis") for b in raw_t])
    out["frac_pred_below_detection"] = frac_neg
    # per-feature Spearman on masked cells
    rhos = []
    for j in range(X_true.shape[1]):
        m = mask[:, j]
        if m.sum() >= 5 and np.ptp(X_true[m, j]) > 0 and np.ptp(P[m, j]) > 0:
            rhos.append(spearmanr(X_true[m, j], P[m, j])[0])
    rhos = np.array(rhos)
    out["feat_spearman_median"] = np.nanmedian(rhos) if rhos.size else np.nan
    out["feat_frac_rho_gt_0.3"] = np.nanmean(rhos > 0.3) if rhos.size else np.nan
    return out


# =============================================================================
# Core runner
# =============================================================================
def run_block(train_blocks, test_blocks, models, cfg, rng, prep_scope="train",
              shuffle_train=False, rate=None, mechanism=None):
    rate = cfg["mask_rate"] if rate is None else rate
    mechanism = cfg["mask_mechanism"] if mechanism is None else mechanism
    prep = Prep(cfg["min_prevalence"], cfg["max_features_per_block"])
    if prep_scope == "train":
        prep.fit(train_blocks)
    else:  # deliberately leaky
        prep.fit({b: pd.concat([train_blocks[b], test_blocks[b]]) for b in train_blocks})
    Xtr, Xte = prep.transform(train_blocks), prep.transform(test_blocks)
    if shuffle_train:
        Xtr = np.column_stack([rng.permutation(c) for c in Xtr.T])
    mask = make_mask(prep.log(test_blocks), rate, mechanism, cfg["mask_mode"], rng)
    Xte_m = np.where(mask, np.nan, Xte)
    Xfit = Xtr
    if cfg["fit_on"] == "masked":
        Xfit = np.where(make_mask(prep.log(train_blocks) if not shuffle_train else Xtr, rate,
                                  mechanism, cfg["mask_mode"], rng), np.nan, Xtr)
    p = Xtr.shape[1]
    recs = []
    for name, fac in models.items():
        t0 = time.perf_counter()
        try:
            mdl = fac(p)
            mdl.fit(Xfit)
            P = np.asarray(mdl.transform(Xte_m), float)
            err = ""
        except Exception as e:  # keep going, report it
            P, err = np.zeros_like(Xte), repr(e)[:200]
        dt = time.perf_counter() - t0
        if P.shape != Xte.shape:
            err = err or f"shape {P.shape} != {Xte.shape} (imputer dropped columns?)"
            P = np.zeros_like(Xte)
        P = np.where(mask, P, Xte)  # observed cells untouched
        nonfinite = int((~np.isfinite(P)).sum())
        P[~np.isfinite(P)] = 0.0
        rec = dict(model=name, sec=dt, n_nonfinite=nonfinite, error=err,
                   n_train=len(Xtr), n_test=len(Xte), n_features=p, frac_masked=mask.mean())
        rec.update(compute_metrics(Xte, P, mask, prep))
        recs.append(rec)
    return recs


def _splits(n, groups, cv, n_splits, seed):
    if cv == "group":
        try:
            sp = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        except TypeError:  # sklearn < 1.6
            sp = GroupKFold(n_splits=n_splits)
        return list(sp.split(np.zeros(n), groups=groups))
    return list(KFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(n)))


def run_cv(data, condition, models, cfg, cv="kfold", seed=0, train_frac=1.0, tag="", **kw):
    blocks = {b: data[b] for b in CONDITIONS[condition]}
    n = len(data["species"])
    groups = data.get("groups")
    if cv == "group" and groups is None:
        cv = "kfold"
    recs = []
    for fold, (tr, te) in enumerate(_splits(n, groups, cv, cfg["n_splits"], seed)):
        rng = np.random.default_rng(1000 * seed + fold)
        if train_frac < 1.0:
            tr = rng.choice(tr, max(10, int(len(tr) * train_frac)), replace=False)
        trb = {b: df.iloc[tr] for b, df in blocks.items()}
        teb = {b: df.iloc[te] for b, df in blocks.items()}
        for r in run_block(trb, teb, models, cfg, rng, **kw):
            r.update(condition=condition, cv=cv, seed=seed, fold=fold, train_frac=train_frac, check=tag)
            recs.append(r)
    return recs


def run_transfer(dA, dB, condition, models, cfg, seed=0):
    blocks = CONDITIONS[condition]
    common = {b: dA[b].columns.intersection(dB[b].columns) for b in blocks}
    if any(len(c) < 5 for c in common.values()):
        return [], {b: len(c) for b, c in common.items()}
    trb = {b: dA[b][common[b]] for b in blocks}
    teb = {b: dB[b][common[b]] for b in blocks}
    recs = run_block(trb, teb, models, cfg, np.random.default_rng(seed))
    return recs, {b: len(c) for b, c in common.items()}


# =============================================================================
# Statistics and reports
# =============================================================================
def _gain_table(df, metric, by):
    piv = df.groupby(by + ["model"])[metric].mean().unstack("model")
    return piv.sub(piv["mean"], axis=0) if "mean" in piv else piv


def dataset_level_stats(df, metric, n_boot=5000, seed=0):
    """Treat the dataset (not the fold) as the unit."""
    per = df.groupby(["dataset", "model"])[metric].mean().unstack()
    best = per.mean().idxmax()
    print(f"\n  per-dataset means ({metric}); best on average = {best}")
    print(per.round(3).to_string())
    if per.shape[0] >= 2 and per.shape[1] >= 3:
        print(f"  Friedman over {per.shape[0]} datasets: p = {friedmanchisquare(*per.T.values).pvalue:.3g}")
    rng = np.random.default_rng(seed)
    rows = []
    for m in per.columns.drop(best):
        d = (per[best] - per[m]).dropna()
        boot = [d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(n_boot)]
        try:
            pw = wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan
        except ValueError:
            pw = np.nan
        rows.append(dict(model=m, mean_diff=d.mean(), ci_low=np.percentile(boot, 2.5),
                         ci_high=np.percentile(boot, 97.5), datasets_best_wins=int((d > 0).sum()),
                         n_datasets=len(d), wilcoxon_p=pw))
    out = pd.DataFrame(rows).set_index("model").sort_values("mean_diff")
    print(f"\n  {best} minus each model, dataset-level (cluster-bootstrap 95% CI over datasets):")
    print(out.round(4).to_string())
    print("  -> CI that crosses 0 = no evidence that the best model is better. With 6 datasets the "
          "smallest possible two-sided Wilcoxon p is 0.031.")
    try:
        import statsmodels.formula.api as smf

        d = df[["dataset", "model", metric]].dropna().rename(columns={metric: "y"})
        fit = smf.mixedlm(f"y ~ C(model, Treatment('{best}'))", d, groups=d["dataset"]).fit(reml=True)
        tab = pd.DataFrame({"coef": fit.params, "p": fit.pvalues}).filter(like="C(model", axis=0)
        tab.index = tab.index.str.extract(r"\[T\.(.*)\]")[0].values
        print(f"\n  mixed model (random intercept per dataset), coef = model - {best}:")
        print(tab.round(4).to_string())
    except Exception as e:
        print(f"  (mixed model skipped: {e!r})")
    return per, out


def metric_robustness(df):
    metrics = ["mantel_euclid_z", "mantel_aitchison", "mantel_bray", "mantel_masked_only",
               "feat_spearman_median", "feat_frac_rho_gt_0.3"]
    means = df.groupby("model")[metrics].mean()
    print("\n  model means per metric:")
    print(means.round(3).sort_values("mantel_euclid_z", ascending=False).to_string())
    ref = means["mantel_euclid_z"]
    print("\n  Kendall tau of model ranking vs mantel_euclid_z (1 = same order):")
    for m in metrics[1:]:
        print(f"    {m:24s} tau = {kendalltau(ref, means[m], nan_policy='omit')[0]:.2f}")
    return means


def code_sanity(df):
    print("\n  errors:", "none" if (df["error"] == "").all() else "")
    errs = df[df["error"] != ""][["dataset", "condition", "model", "error"]].drop_duplicates(["model", "error"])
    if len(errs):
        print(errs.to_string(index=False))
    s = df.groupby("model").agg(nonfinite=("n_nonfinite", "sum"),
                                below_detect=("frac_pred_below_detection", "mean"))
    print("\n  non-finite predictions (should be 0) and mean fraction of predictions below the "
          "detection level (back-transform < 0, clipped):")
    print(s.round(4).to_string())
    t = df.groupby(["model", "condition"])["sec"].mean().unstack().round(3)
    print("\n  sec/fold per model x condition (should DIFFER across conditions):")
    print(t.to_string())


# =============================================================================
# Main
# =============================================================================
QUICK = dict(seeds=[0], missingness_grid=dict(rates=[0.3], mechanisms=["mcar", "mnar"]),
             learning_fracs=[0.5, 1.0])


def main(models=None, cfg=None, use_synthetic=False, datasets=None, save=True, quick=False):
    """quick=True: 1 seed, smaller missingness grid / learning curve (roughly 1/3 of the runtime)."""
    cfg = {**CONFIG, **(QUICK if quick else {}), **(cfg or {})}
    models = models or default_models()
    if use_synthetic:
        data = {f"syn{i}": make_synthetic(seed=i, n_subj=30) for i in range(4)}
        for k in ("syn2", "syn3"):                             # cross-sectional
            data[k]["groups"] = None
        cfg["seeds"] = cfg["seeds"][:1]
        cfg["transfer_pairs"] = [("syn0", "syn1")]
    else:
        names = datasets or list(DATASETS)
        data = {n: load_dataset(n) for n in names}
    for n, d in data.items():
        print(f"{n}: n={len(d['species'])}, species={d['species'].shape[1]}, mtb={d['mtb'].shape[1]}, "
              f"longitudinal={'yes' if d['groups'] is not None else 'no'}")
    run, focus, metric = cfg["run"], cfg["focus_condition"], cfg["main_metric"]
    s0 = cfg["seeds"][0]
    recs = []

    def add(rs, dataset, **extra):
        for r in rs:
            r.update(dataset=dataset, **extra)
        recs.extend(rs)

    def stamp(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # 1 baseline: GroupKFold where subjects repeat, KFold otherwise
    if run.get("baseline"):
        for n, d in data.items():
            for c in CONDITIONS:
                for s in cfg["seeds"]:
                    stamp(f"baseline {n} {c} seed {s}")
                    add(run_cv(d, c, models, cfg, cv="group", seed=s, tag="baseline"), n)
    # 2 leakage across folds (only longitudinal datasets)
    if run.get("leakage_cv"):
        for n, d in data.items():
            if d["groups"] is not None:
                for c in CONDITIONS:
                    stamp(f"leakage_cv {n} {c}")
                    add(run_cv(d, c, models, cfg, cv="kfold", seed=s0, tag="leakage_cv_kfold"), n)
    # 3 preprocessing leakage
    if run.get("leakage_prep"):
        for n, d in data.items():
            stamp(f"leakage_prep {n}")
            add(run_cv(d, focus, models, cfg, cv="group", seed=s0, tag="leakage_prep_all",
                       prep_scope="all"), n)
    # 4 negative control
    if run.get("negative_ctrl"):
        for n, d in data.items():
            stamp(f"negative_ctrl {n}")
            add(run_cv(d, focus, models, cfg, cv="group", seed=s0, tag="negative_ctrl",
                       shuffle_train=True), n)
    # 5 positive control
    if run.get("positive_ctrl"):
        stamp("positive_ctrl")
        syn = make_synthetic(seed=99, subj_effect=0)
        syn["groups"] = None
        add(run_cv(syn, "mixed", models, cfg, seed=s0, tag="positive_ctrl"), "synthetic_lowrank")
        noise = make_synthetic(seed=98, structure=False, subj_effect=0)
        noise["groups"] = None
        add(run_cv(noise, "mixed", models, cfg, seed=s0, tag="positive_ctrl_noise"), "synthetic_noise")
    # 6 missingness grid
    if run.get("missingness"):
        g = cfg["missingness_grid"]
        for n, d in data.items():
            for rate in g["rates"]:
                for mech in g["mechanisms"]:
                    stamp(f"missingness {n} rate={rate} {mech}")
                    add(run_cv(d, focus, models, cfg, cv="group", seed=s0, tag="missingness",
                               rate=rate, mechanism=mech), n, rate=rate, mechanism=mech)
    # 7 learning curve
    if run.get("learning_curve"):
        for n, d in data.items():
            for f in cfg["learning_fracs"]:
                if f < 1.0:
                    stamp(f"learning_curve {n} frac={f}")
                    add(run_cv(d, focus, models, cfg, cv="group", seed=s0, train_frac=f,
                               tag="learning_curve"), n)
    # 8 transfer
    transfer_info = {}
    if run.get("transfer"):
        for a, b in cfg["transfer_pairs"]:
            if a in data and b in data:
                stamp(f"transfer {a} -> {b}")
                rs, info = run_transfer(data[a], data[b], focus, models, cfg, seed=s0)
                transfer_info[(a, b)] = info
                for r in rs:
                    r.update(condition=focus, check="transfer", train_on=a)
                add(rs, b)

    df = pd.DataFrame(recs)
    if save:
        path = f"{OUT_DIR}/imputation_checks_{'synthetic' if use_synthetic else 'real'}.csv"
        try:
            df.to_csv(path, index=False)
            print(f"\nsaved {path}")
        except OSError:
            df.to_csv("imputation_checks.csv", index=False)
            print("\nsaved ./imputation_checks.csv")
    report(df, cfg, transfer_info)
    return df


def report(df, cfg, transfer_info=None):
    metric, focus = cfg["main_metric"], cfg["focus_condition"]
    H = lambda t: print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)
    base = df[df.check == "baseline"]

    if len(base):
        H("9. STATS AT DATASET LEVEL (unit = dataset, not fold)")
        for c in CONDITIONS:
            print(f"\n--- {c}")
            dataset_level_stats(base[base.condition == c], metric)
        H("10. METRIC ROBUSTNESS (baseline, all conditions)")
        metric_robustness(base)
        H("11. CODE SANITY")
        code_sanity(df[df.check.isin(["baseline"])])

    lk = df[df.check == "leakage_cv_kfold"]
    if len(lk):
        H("2. LEAKAGE ACROSS FOLDS: KFold minus GroupKFold (longitudinal datasets, seed 0)")
        g = base[(base.seed == cfg["seeds"][0]) & base.dataset.isin(lk.dataset.unique())]
        diff = (lk.groupby(["dataset", "condition", "model"])[metric].mean()
                - g.groupby(["dataset", "condition", "model"])[metric].mean()).unstack("model")
        print(diff.round(3).to_string())
        print("  -> >0.02 for model-based imputers (and ~0 for mean) = subject leakage inflates KFold results.")

    lp = df[df.check == "leakage_prep_all"]
    if len(lp):
        H(f"3. PREPROCESSING LEAKAGE: prep fit on train+test minus train-only ({focus})")
        g = base[(base.seed == cfg["seeds"][0]) & (base.condition == focus)]
        d = (lp.groupby(["dataset", "model"])[metric].mean()
             - g.groupby(["dataset", "model"])[metric].mean()).unstack()
        print(d.round(3).to_string())
        print("  -> large differences mean results depend on where pseudocount/filter/scaling are fit; "
              "make sure your pipeline fits them inside the fold.")

    nc = df[df.check == "negative_ctrl"]
    if len(nc):
        H(f"4. NEGATIVE CONTROL: train columns shuffled ({focus}); gain over mean should be <= ~0")
        print(f"\n  [{metric}, gain over mean]")
        print(_gain_table(nc, metric, ["dataset"]).round(3).to_string())
        print("\n  [feat_spearman_median on masked cells; should be ~0 for every model]")
        print(nc.groupby(["dataset", "model"])["feat_spearman_median"].mean().unstack().round(3).to_string())
        if nc["mantel_masked_only"].notna().any():
            print("\n  [mantel_masked_only = FLOOR for the hidden-columns Mantel]")
            print(nc.groupby(["dataset", "model"])["mantel_masked_only"].mean().unstack().round(3).to_string())
            print("  -> Mantel r is scale-invariant: even near-zero predictions that are a random projection of\n"
                  "     the observed features get r > 0 on structured data. Judge real results against this\n"
                  "     floor, not against 0; per-feature Spearman has no such floor.")
        print("  -> any model clearly > 0 here learns something it should not (leakage or bug).")

    pc = df[df.check.str.startswith("positive_ctrl")]
    if len(pc):
        H("5. POSITIVE CONTROL: synthetic low-rank (should beat mean clearly) vs pure noise (should not)")
        print(f"\n  [{metric}, gain over mean]")
        print(_gain_table(pc, metric, ["check"]).round(3).to_string())
        print("\n  [feat_spearman_median on masked cells; low-rank >> 0, noise ~ 0]")
        print(pc.groupby(["check", "model"])["feat_spearman_median"].mean().unstack().round(3).to_string())
        print("  -> on the full matrix Mantel saturates (observed cells dominate); the per-feature "
              "Spearman looks at the imputed cells alone. (mean/median are constant -> NaN.)")

    ms = df[df.check == "missingness"]
    if len(ms):
        H(f"6. MISSINGNESS: gain over mean by rate x mechanism ({focus}, averaged over datasets)")
        print(_gain_table(ms, metric, ["mechanism", "rate"]).round(3).to_string())

    lc = df[df.check == "learning_curve"]
    if len(lc):
        H(f"7. LEARNING CURVE: {metric} by train fraction ({focus}, averaged over datasets)")
        g = base[(base.seed == cfg["seeds"][0]) & (base.condition == focus)].assign(train_frac=1.0)
        both = pd.concat([lc, g])
        print(both.groupby(["train_frac", "model"])[metric].mean().unstack().round(3).to_string())
        print("  -> still rising at 1.0 = models are data-limited; more samples would help.")

    tr = df[df.check == "transfer"]
    if len(tr):
        H(f"8. TRANSFER: train on one dataset, impute another ({focus}, shared columns only)")
        print("  shared features:", transfer_info)
        print(tr.groupby(["train_on", "dataset", "model"])[metric].mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main(use_synthetic=True)
