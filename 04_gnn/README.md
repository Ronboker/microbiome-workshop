# 04 · GNN (GRAPE) — everything needed for the next run

This folder holds what the GNN run needs: this README and the knowledge-edge builder (`knowledge_edges/`).
The GRAPE code and the runs of 5.12 and 10.12 are in `02_project/archive/grape` and `02_project/archive/old_results/grape`
(next to the code folder, **not in the repository**).
Their main results and lessons are summarized below.

## 1. The task and how it is scored

* **Input:** 6 datasets. In each, ~40% of the samples are missing a whole omic (species or metabolites).
* **Goal:** distances between all samples, as if both omics were measured.
* **Ground truth (course):** species + metabolites (raw values; a single missing cell = 0) → `StandardScaler` → `PCA(2)` → Euclidean distance. It can only be computed on the complete samples, so every validation hides an omic in complete samples.
* **Score:** Mantel r = Pearson correlation between the upper triangles of the estimated and the true distance matrices.
* **Protocol to use (as in the submission):** fit `StandardScaler` + `PCA` on train (true values) + test (imputed) together (`pca_fit='all'` in `03_model_comparison/model_comparison.py`, `mantel_r_all` in `grape_pipeline_kg.py`). With a perfect imputation, oracle = 1.
* **Scenarios:** hide species (`mtb_only`), hide metabolites (`species_only`), or alternate (`mixed`, closest to the real test set; even test samples keep species, odd ones keep metabolites).
* **Split:** subject-grouped folds (no subject in both train and test), shuffled by seed. In addition, a **sample split** for Mars and iHMP, because in the real test set the same subject does have other samples.

## 2. Data to use

All in `data/` inside the repository. `final_data` and `knowledge_edges` are already there; `bash run_all.sh 1 4` rebuilds them:

| File (`data/final_data/<DATASET>/`) | Use |
|---|---|
| `sample_table.csv` | `Subject`, `Study.Group`, `is_healthy`, age group (0/1), `Timepoint`/`week_num`, `has_species`, `has_mtb`, `complete` |
| `species_clr.csv`, `mtb_log_z.csv` | normalized inputs (CLR + z; log + z), only the samples that have the omic |
| `ground_truth_pcs.csv` | the 2 GT PCs of every complete sample |
| `data/knowledge_edges/njc19_edges.csv` | species → metabolite edges (produces / consumes) from NJC19 |
| `data/raw/` | the target space is the **raw** values (z-scored), not the log / CLR values |

| Dataset | Complete | Subjects | Species | Metabolites | Notes |
|---|---|---|---|---|---|
| Erawijantari | 26 | 26 | 187 | 187 | smallest; 1 healthy subject; single missing cells → 0; same platform as Yachida |
| Franzosa | 132 | 132 | 147 | 147 | |
| Mars | 264 | 71 | 174 | 24 | longitudinal (Timepoint 0–6, Flare) |
| Wang | 173 | 173 | 157 | 157 | |
| Yachida | 209 | 209 | 159 | 159 | |
| iHMP | 230 | 97 | 107 | 107 | longitudinal (week_num); most metabolites unnamed |

## 3. What the exploration says about the model (`02_exploration`)

| Finding | Consequence for the GNN |
|---|---|
| The two omics are weakly linked: Mantel r between their distances is 0.04–0.37 (D1) | Little can be "translated" from one omic to the other; do not expect large gains over linear models |
| One omic dominates the GT, and it differs by dataset: metabolites in Erawijantari, Wang, Yachida (r ≈ 0.91–0.96 alone), species in Mars (0.95), balanced in Franzosa (F1, F2) | Report `species_only` and `mtb_only` separately; the hard case is a missing dominant omic |
| GT weight is spread over many features; in iHMP 20 features make 50% (F6) | Feature weights `w_j` (saved per dataset in `02_exploration/results/tables/per_dataset/*_ground_truth_feature_weights.csv`) can weight the loss — but a weighted loss did not help in GRAPE (B_joint_weighted) |
| Missingness looks random (F4) | Random block masking in training is representative of the test set |
| 95–99% of incomplete samples in Mars and iHMP have the missing omic in another sample of the same subject (F5); same-subject samples are closer (F3) | Subject node; in the sample split a plain subject mean is a strong baseline |
| Batch (dataset) effect ≫ disease effect; per-dataset centering removes it (E2) | Joint training across datasets needs per-dataset normalization; separate models were better |
| Yachida helps predict Erawijantari metabolites (F8) | Joint training / shared metabolite nodes may help **only** Erawijantari |

## 4. Baselines the GNN has to beat (`03_model_comparison`)

From `03_model_comparison` (5 subject-grouped folds, seed 0, log input, scored like the submission, oracle = 1).
Tables: `03_model_comparison/results/tables/3_5_benchmark_summary_{mixed,species_only,mtb_only}.csv`.

| Mixed | Erawijantari | Franzosa | Mars | Wang | Yachida | iHMP | mean |
|---|---|---|---|---|---|---|---|
| mean (floor) | 0.464 | 0.749 | 0.471 | 0.551 | 0.599 | 0.641 | 0.588 |
| ridge_imp (fast, ~tied for best) | 0.462 | 0.833 | 0.583 | 0.582 | 0.646 | 0.648 | 0.638 |
| AdaBoost (best mean) | 0.513 | 0.840 | 0.578 | 0.584 | 0.626 | 0.674 | 0.645 |
| best simple model per dataset | 0.613 (median) | 0.843 (LightGBM) | 0.603 (CatBoost) | 0.594 (LightGBM) | 0.656 (Elastic net) | 0.674 (AdaBoost) | |

* All the top simple models are tied (Holm p ≥ 0.13 vs AdaBoost). A GNN result is meaningful only if it beats **ridge_imp and AdaBoost** on the same folds, with a paired test over the dataset × fold blocks.
* `species_only`: best 0.571 vs mean 0.532. `mtb_only`: best 0.737 (ridge_imp) vs mean 0.715. Little room above mean in `mtb_only`, because metabolites alone already carry the GT in 3 datasets.
* **Sample split (Mars, iHMP):** `subject_mean` 0.694 / 0.723 (mixed) beats KNN, RF and mean (3.6). This is the baseline for the subject node.
* Note: GRAPE was scored with 3 folds (`GroupKFold(3)`), so its numbers below are not directly comparable to this table.

## 5. What we already learned from GRAPE (runs of 5.12 and 10.12)

**Model** (`../archive/grape/grape_pipeline_kg.py`, PyTorch only, no PyG, runs on CPU): bipartite graph of sample nodes and feature nodes (species, metabolites), plus a subject node and optionally a dataset node; edge value = the (normalized) feature value. EdgeSAGE layers (message = [neighbor, edge], mean aggregation, node update, edge update), 3 layers, dim 16 (edges 8), **residual + LayerNorm**, prediction head on [sample, feature, feature embedding]. Adam lr 0.005, 400 full-graph steps, 30% of the complete train samples masked per step, edge dropout 0.3, MSE normalized per dataset. About 30 s per dataset per fold on 2 CPUs.

**Results** (Mantel r, `mantel_r_all`, subject split, 3 folds, mean over the 6 datasets, seed 0):

| Method | Erawijantari | Franzosa | Mars | Wang | Yachida | iHMP | mean |
|---|---|---|---|---|---|---|---|
| oracle | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| ridge | 0.572 | 0.809 | 0.565 | 0.712 | 0.561 | 0.329 | **0.591** |
| A_block (GRAPE, block masking) | 0.737 | 0.764 | 0.587 | 0.657 | 0.497 | 0.283 | 0.588 |
| A_block_subj (+ subject node) | 0.737 | 0.764 | 0.588 | 0.657 | 0.497 | 0.261 | 0.584 |
| A_block_subj + NJC19 edges | 0.750 | 0.745 | 0.575 | 0.674 | 0.487 | 0.253 | 0.581 |
| knn | 0.627 | 0.787 | 0.522 | 0.707 | 0.516 | 0.301 | 0.577 |
| B_joint (all datasets together) | 0.659 | 0.642 | 0.547 | 0.659 | 0.535 | 0.287 | 0.555 |
| mean | 0.550 | 0.697 | 0.433 | 0.683 | 0.515 | 0.292 | 0.528 |
| A_random (original GRAPE masking) | 0.103 | 0.706 | 0.566 | 0.610 | 0.437 | 0.130 | 0.425 |

Sample split (same subject may be in train): ridge 0.653, A_block_subj 0.639, subject_mean 0.630, knn 0.626, mean 0.592; subject_mean is best in Mars (0.681) and iHMP (0.795).

**Lessons**

1. **Block masking is essential.** Hiding a whole omic per sample during training (not random edges) takes GRAPE from 0.425 to 0.588.
2. **GRAPE ≈ ridge, not better.** 0.584 vs 0.591; wins 7/18 dataset × fold blocks, Wilcoxon p = 0.25. Clear win only in Erawijantari (0.737 vs 0.572); loses in Franzosa, Wang, Yachida, iHMP.
3. **Shuffle control works:** shuffling edge values drops it to 0.444 (below mean), so the model learns from the data.
4. **No gain from:** NJC19 edges (0.576 ± 0.005, same as rewired edges 0.576 ± 0.010), 2 / 3 / 4 layers (0.586 / 0.584 / 0.585), joint training (0.555; ridge beats it, p = 0.03), loss weighting, fine-tuning.
5. **Leakage fix** (`grape_pipeline_noleak.py`): in the subject split, all other samples of a test subject are removed from the scalers, the graph and `subject_mean`, and test samples are not connected to their subject node. Keep this.
6. Two fixes were needed for the model to learn at all: residual + LayerNorm, and a head that gets the feature embedding.
7. **Link prediction:** GRAPE feature embeddings do not predict NJC19 species–metabolite links (AUROC 0.51–0.53); NJC19 structure itself is predictable (paths of length 3: AUROC 0.79).

## 6. Next run — checklist

- [ ] `data/final_data` and `data/knowledge_edges` are in the repository; if the data processing changes, rebuild them with `bash run_all.sh 1 4`.
- [ ] Start from `../archive/grape/grape_pipeline_kg.py` (latest, includes the leak fix, NJC19 option and `mantel_r_all`). Run stages `baselines`, `ablation`, `seeds`, `controls` into a new `04_gnn/results/run_<date>/`, then `../archive/grape/summarize.py`.
- [ ] Score with `mantel_r_all` and the **same folds as `03_model_comparison`** (5 subject-grouped folds, shuffled by seed) so the numbers are directly comparable to section 4. GRAPE used `GroupKFold(3)`.
- [ ] Always report: oracle, mean, ridge_imp / ridge, the best simple model per dataset, the shuffle control, 3 seeds, Wilcoxon over dataset × fold blocks.
- [ ] Report `mixed`, `species_only` and `mtb_only`, and the sample split for Mars / iHMP (vs `subject_mean`).
- [ ] Ideas with the best chance: (a) combine GRAPE with `subject_mean` in the sample split (weighted by time gap); (b) larger model on a GPU (dim 32–64, more steps, early stopping on a validation fold); (c) choose per dataset between separate and joint training (joint only for Erawijantari + Yachida); (d) a learned blend of GRAPE and ridge.
- [ ] KEGG edges were never built (`rest.kegg.jp` is blocked outside Colab): run `knowledge_edges/kegg_fetch.py` in Colab if needed.

## Files

| File | What |
|---|---|
| `knowledge_edges/` | `build_njc19_edges.py` (NJC19 species ↔ metabolite edges, offline), `kegg_fetch.py` + `build_kegg_edges.py` (KEGG, needs internet), README with all mapping decisions |
| `knowledge_edges/results/` | `njc19_coverage.csv` (mapped species / metabolites and edges per dataset) and the build log |
