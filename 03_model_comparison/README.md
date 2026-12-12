# 03 · Model comparison

Every comparison of simple models that we ran in Colab, on the same ground truth and score (Mantel r).

```bash
cd 03_model_comparison
python model_comparison.py > results/model_comparison_log.txt     # about 1 hour on 2–4 CPUs (most of it in 3.5)
```

`model_comparison.py` is one script, organized in cells (`# %%`). Every table is in `results/tables`, every figure
in `results/figures`, and everything it printed in `results/model_comparison_log.txt`.

**Evaluation (3.2–3.6).** Complete samples only. The ground truth is computed on all complete samples of the
dataset. In each fold the models learn on train only; in the test samples one omic is hidden and recovered.
Scenarios: `species_only` (metabolites hidden), `mtb_only` (species hidden), `mixed` (alternating, closest to the
real test set). Folds are subject-grouped (no subject in both train and test): 5 folds, fewer when there are
few subjects (Erawijantari: 3).

## Sections

| | What | Colab | Main outputs |
|---|---|---|---|
| 3.1 | Naive baselines on simulated missingness (10–60% of samples): mean / KNN / Ridge / PLS, 5 repeats | בדיקה 3 | `3_1_simulated_missingness.{png,csv}` |
| 3.2 | Benchmark, subject CV, 3 seeds, input raw vs log: mean, KNN, RF, ridge_imp (impute then project), ridge / PLS (predict the 2 PCs directly), oracle. PCA fit on train only | בדיקה 4 | `3_2_benchmark_{scenario}_{raw,log}.csv`, `3_2_best_model_per_dataset_mixed.csv`, `3_2_benchmark_mixed.png`, `3_2_benchmark_results.csv` (every fold) |
| 3.3 | Diagnostic: why the baseline numbers differ from the project document (3 vs 5 folds; ridge_imp vs direct ridge) | אבחון | `3_3_diagnostic_*.csv` |
| 3.4 | Does the input transform help? `log` vs `log+detect` (floor values → 0 + 0/1 "detected" columns) vs `log+clip` (z clipped at ±4) | בדיקה 4ב | `3_4_logz_ablation_{scenario}.csv` |
| 3.5 | **All simple models from the course** (16 models: mean, median, KNN, distance-weighted KNN, linear regression, Ridge, Lasso, Elastic net, decision tree, RF, AdaBoost, MLP, PLS, XGBoost, LightGBM, CatBoost), **scored like the submission** (scaler + PCA on train + imputed test, oracle = 1), Mantel permutation test (999) per fold, ranking, Friedman, paired Wilcoxon with Holm, "gap closed" (0 = mean, 1 = oracle) | בדיקה 4ד / בדיקה 4 מלאה | `3_5_benchmark_summary_{scenario}.csv`, `3_5_ranking_{scenario}.csv`, `3_5_wilcoxon_best_vs_others_{scenario}.csv`, `3_5_winner_per_dataset_{scenario}.csv`, `3_5_gap_closed_heatmap.png`, `3_5_gap_closed_all_datasets_mixed.png`, `3_5_slide_mean_vs_best.png`, `3_5_benchmark_all_simple_models.csv` (every fold) |
| 3.6 | Information from the same subject (Mars, iHMP), **sample split** on purpose: `subject_mean`, `subject+knn` vs mean / KNN / RF | בדיקה 11 | `3_6_subject_baseline_{scenario}.csv` |
| 3.7 | Robustness and sanity (`imputation_checks.py`, its own metric on log10 z-scored data with cell masking): leakage across folds, preprocessing leakage, negative control (shuffled columns), positive control (synthetic), MCAR/MNAR, learning curve, transfer Franzosa ↔ iHMP, dataset-level statistics | imputation_checks cells | `imputation_checks_real.csv`, `results/imputation_checks_report.txt` |

## Main results

* **3.5 (scored like the submission), mixed scenario, mean over the 6 datasets:** oracle 1.000, **AdaBoost 0.645**, Ridge (impute) 0.638, Elastic net 0.637, LightGBM 0.634, CatBoost 0.631, RF 0.629, Lasso 0.627, MLP 0.625, XGBoost 0.618, KNN 0.608, **mean 0.588**, median 0.561, tree 0.561, PLS 0.460, linear regression 0.296. Friedman p = 2e-22.
* **The top models are statistically tied.** AdaBoost vs Ridge / Elastic net / LightGBM / CatBoost / RF / Lasso / MLP: Holm-corrected p ≥ 0.13. It is significantly better than mean, KNN, XGBoost, tree, median, PLS and linear regression. **Ridge (impute) is effectively as good and takes 0.02 s per fold vs 15 s.**
* **The gain over mean is small:** +0.05–0.06 in mixed, +0.04 in `species_only`, +0.02 in `mtb_only`. Simple models close only ~15% of the mean-to-oracle gap (median "gap closed").
* **The winner differs by dataset** (mixed): Franzosa / Wang LightGBM, Mars CatBoost, Yachida Elastic net, iHMP AdaBoost, Erawijantari median (26 samples; every model is unstable there).
* **3.2 (PCA on train only):** ridge_imp with log input is best or tied for best in 5 of 6 datasets, but no gap between first and second place is larger than the SD across seeds. Log input ≥ raw. Directly predicting the PCs (ridge / PLS) is clearly worse in Erawijantari, Wang and iHMP.
* **3.3:** the document's oracle matches 3 folds (mean |difference| 0.013 vs 0.032 with 5), but its mean / KNN / ridge match 5 folds better (e.g. mean 0.057 vs 0.119). Its "ridge" is ridge_imp (impute then project): 0.054 vs 0.152 for direct ridge (5 folds, log). The difference is therefore not only the number of folds.
* **3.4:** `log+detect` / `log+clip` give no consistent gain (±0.02); plain `log` is enough.
* **3.6 (sample split, longitudinal):** in mixed, `subject_mean` beats every model: Mars 0.694 (RF 0.620, KNN 0.608, mean 0.523), iHMP 0.723 (mean 0.650, KNN 0.619). Information from the same subject is the strongest signal there is.
* **3.7 sanity:** no leakage across folds (KFold − GroupKFold ≤ 0.008) or in preprocessing (≤ 0.010); the negative control is ≤ 0 (shuffled train columns give nothing); the positive control recovers synthetic structure (per-feature Spearman 0.41–0.46 vs ~0 for noise); MCAR and MNAR give the same gain.

## Changes from the Colab version

* One `run_fold(..., pca_fit='train' | 'all')` instead of redefining the function between cells, and the model list and the Mantel function are passed as arguments instead of swapping globals.
* 3.5 runs exactly the Colab settings (seed 0, 5 folds, log input, 999 permutations; each Mantel test starts from `default_rng(0)` as before).
* `imputation_checks.py`, two fixes: (1) samples missing a whole omic were filled with 0 and treated as complete (about 40% of the samples); now only complete samples are used, so the numbers differ from the Colab run; (2) the sample id is read from the `Sample` column (in Erawijantari the first metadata column is `Dataset`). In Colab (2) was a patch inside the cell.
