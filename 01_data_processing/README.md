# 01 · Data processing

Turns the raw course data into the cleaned and normalized tables that every other part uses.

## Files

| File | What it does |
|---|---|
| `data_utils.py` | **The shared data functions.** Loading (`load_all`), sample table with 0/1 columns (`build_sample_table`), age groups (fixed / quantile), normalization (`clr`, `log_z`, `normalize_all`), taxonomic aggregation (`aggregate_taxa`), prevalence filter, arcsine sqrt, per-sample summary metrics (Shannon, Simpson, richness, F/B ratio, metabolome PC1), complete samples, pooled tables across datasets, KEGG id per metabolite column. |
| `analysis_utils.py` | **The shared analysis functions.** Course ground truth (`ground_truth`: StandardScaler → PCA(2) → Euclidean), `mantel_r`, `mantel_test` (permutations), `pcoa`, `permanova`, `bh_fdr`, `diff_abundance`, the benchmark input transform `LogZ` (raw / log / detect / clip), subject-grouped folds (`group_folds`), and `Results`, which saves every figure and table of a notebook into its `results/` folder. |
| `build_final_data.py` | The script (organized in `# %%` cells). Checks the data, normalizes, and writes `data/final_data`. |
| `results/` | Figures and tables of this part (below), and `build_final_data_log.txt` (everything it printed). |

`02_exploration` and `03_model_comparison` import `data_utils.py` and `analysis_utils.py`, so all parts load and normalize the data in exactly the same way.

## What the notebook does

| Section | Check / step | Output |
|---|---|---|
| 1 | Data validation: missing omics, single missing cells (only Erawijantari), subjects, rows summing to 1, index alignment; feature scales; distribution of all values (log10) | `data_validation.csv`, `feature_scales.csv`, `value_distributions_log10.png` |
| 2 | Sample table: age group (fixed `<30 / 30-44 / 45-59 / 60+` and per-dataset quartiles), `Study.Group`, Mars `Timepoint`, dataset, `is_healthy`, `has_species`, `has_mtb`, `complete`, `Age_missing` as 0/1 columns | `sample_table.csv`, `sample_table_age_quantile.csv`, `all_datasets_sample_table*.csv`; `age_groups_by_study_group_{fixed,quantile}.csv` |
| 3 | Normalization inside each dataset: species → CLR → z-score; metabolites → log (pseudocount per metabolite) → z-score, single missing cell → 0. Skewness before/after; zeros and "floor" values in the metabolome | `species_clr.csv`, `mtb_log_z.csv`; `normalization_skew_before_after.csv`, `normalization_top_metabolite_before_after.png`, `metabolome_zeros_and_floor.{csv,png}` |
| 4 | Taxonomic aggregation (phylum / family / genus), prevalence filter, arcsine sqrt | `{phylum,family,genus}_abundance.csv`; `taxonomic_levels_and_prevalence.csv` |
| 5 | Per-sample summary metrics | `sample_summary_metrics.csv` |
| 6 | Pooled tables: the 66 species shared by all datasets (raw, CLR, CLR centered per dataset) and the union of all species | `all_datasets_species_shared_{raw,clr,clr_centered}.csv`, `all_datasets_species_union_raw.csv` |
| 7 | Complete samples and the ground truth: the 2 PCs of every complete sample | `ground_truth_pcs.csv`; `complete_samples.csv` |

Files in `data/final_data/<DATASET>/` are per dataset; files directly in `data/final_data/` are pooled.
`results/tables/final_data_manifest.csv` lists every file written, with its number of rows.

## Run

```bash
cd 01_data_processing
python build_final_data.py > results/build_final_data_log.txt      # about 15 seconds
```

or `bash run_all.sh 1` from the code folder.

## Changes from the Colab version

* Paths come from `config.py` (no Google Drive paths). In Colab the data folder is found automatically.
* `final_data` now holds only data products. The analysis tables that Colab also wrote there (differential abundance, Spearman, benchmark results) are now in the `results/` folder of the part that makes them.
* The NJC19 / KEGG knowledge edges moved to `04_gnn/knowledge_edges`.
* New: `sample_table_age_quantile.csv` (was a separate script, `metadata_table.py`) and `ground_truth_pcs.csv`.
