# 01 – Data processing

```bash
python build_final_data.py
```

Reads `data/raw`, checks the data, normalizes each dataset separately (CLR for species, log + z-score for metabolites) and writes the processed tables to `data/final_data`.

- `data_utils.py` – loading, sample table (age groups, study group and time as 0/1 columns), normalization, taxonomic aggregation, summary metrics (Shannon, Simpson, F/B ratio, ...).
- `analysis_utils.py` – ground truth, Mantel test, PCoA, PERMANOVA, differential abundance, subject-grouped folds, and a helper that saves figures and tables.

Both files are imported by the other parts.

Output in `data/final_data/<dataset>/`: `sample_table.csv`, `species_clr.csv`, `mtb_log_z.csv`, `{phylum,family,genus}_abundance.csv`, `sample_summary_metrics.csv`, `ground_truth_pcs.csv`. Pooled tables of all datasets are in `data/final_data/`.

`results/` has the data checks (missing omics, feature scales, skewness before and after normalization, zeros in the metabolome).
