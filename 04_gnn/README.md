# 04 – GNN (GRAPE)

Notes for the next GNN run, including what we learned from the GRAPE runs so far.

## Evaluation

- Ground truth: species + metabolites (raw values) → StandardScaler → PCA(2) → Euclidean distance, on complete samples only.
- Hide one omic in test samples, impute it, then fit the scaler and PCA on train + imputed test together (as in the submission; oracle = 1).
- Scenarios: species only, metabolites only, and mixed (alternating).
- Folds by subject. For Mars and iHMP also a split by sample, since the real test set has other samples of the same subject.

## Data

From `data/final_data/<dataset>/`: `sample_table.csv`, `species_clr.csv`, `mtb_log_z.csv`, `ground_truth_pcs.csv`.
Knowledge edges: `data/knowledge_edges/njc19_edges.csv`.

| Dataset | Complete samples | Subjects | Species | Metabolites |
|---|---|---|---|---|
| Erawijantari | 26 | 26 | 187 | 187 |
| Franzosa | 132 | 132 | 147 | 147 |
| Mars | 264 | 71 | 174 | 24 |
| Wang | 173 | 173 | 157 | 157 |
| Yachida | 209 | 209 | 159 | 159 |
| iHMP | 230 | 97 | 107 | 107 |

## What the exploration suggests

- The two omics are weakly linked, so large gains over linear models are unlikely.
- The dominant omic differs by dataset, so report each scenario separately.
- In Mars and iHMP almost every incomplete sample has the missing omic in another sample of the same subject → subject node.
- Batch effect is much larger than disease effect → training per dataset worked better than joint training.
- Yachida helps predict Erawijantari metabolites → joint training may help Erawijantari only.

## Baselines to beat

Mixed scenario, 5 folds by subject (`03_model_comparison`):

| | Erawijantari | Franzosa | Mars | Wang | Yachida | iHMP | Mean |
|---|---|---|---|---|---|---|---|
| mean | 0.464 | 0.749 | 0.471 | 0.551 | 0.599 | 0.641 | 0.588 |
| Ridge | 0.462 | 0.833 | 0.583 | 0.582 | 0.646 | 0.648 | 0.638 |
| AdaBoost | 0.513 | 0.840 | 0.578 | 0.584 | 0.626 | 0.674 | 0.645 |

Split by sample (Mars, iHMP): the same-subject mean gives 0.694 / 0.723.

## GRAPE so far

Bipartite graph of samples and features, plus a subject node; 3 layers, dim 16, residual + LayerNorm; 400 steps; a whole omic is masked per sample during training.

Results (3 folds, average over datasets): GRAPE 0.584, Ridge 0.591, mean 0.528.

- Masking a whole omic during training is essential (random edge masking: 0.425).
- GRAPE is about equal to Ridge; it wins clearly only on Erawijantari.
- NJC19 edges, more layers, joint training and loss weighting did not help.
- The shuffle control drops to the mean level, so the model does learn from the data.
- Keep the leakage fix: in the subject split, other samples of a test subject must not be in the graph.

## Next steps

- Use the same folds as `03_model_comparison` so the numbers are comparable.
- Combine GRAPE with the same-subject mean for Mars and iHMP.
- Try a larger model on a GPU with early stopping.
- Joint training only for Yachida + Erawijantari.

`knowledge_edges/` builds the NJC19 (and KEGG) species–metabolite edges; see its README.
