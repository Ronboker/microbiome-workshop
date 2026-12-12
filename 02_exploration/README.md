# 02 · Exploration

Every exploration we ran in Colab, in **one Python file**: `exploration.py`.

```bash
cd 02_exploration
python exploration.py          # about 30 seconds; prints all tables, saves every figure and table
```

The file is organized in cells (`# %%`), so it can also be run cell by cell in VS Code / Spyder / Jupyter,
or pasted into Colab. It loads the data with `01_data_processing/data_utils.py`, so it uses exactly the same
normalization as the rest of the project. The printed output of the last run is in `results/exploration_log.txt`.

## What is in it

| Part | Check | Figures (`results/figures`) | Tables (`results/tables`) |
|---|---|---|---|
| **A · first look** | Dry numbers per dataset | | `A1_summary` |
| | Species distribution: skew, extreme z-scores, dominant species | `A2_species_hist` | `A2_species_distribution` |
| | Spearman clustermap of the 40 most variable species (Franzosa, Mars) | `A3_species_clustermap_*` | |
| | Samples per study group (all / complete only) | `A4_study_groups_{all,complete}` | |
| **B · by group** | Phylum composition per study group | `B1_phylum_composition` | |
| | Shannon by age group and by study group (one value per person) | `B2_shannon_by_*` | |
| | Metabolome PC1 by study group | `B3_mtb_PC1_by_study_group` | |
| | Shannon over time (Mars timepoints, iHMP 8-week windows) | `B4_longitudinal_shannon_over_time` | |
| | Healthy vs disease: 12 most different metabolites (Franzosa) | `B5_*` | |
| | PCA of the normalized data, colored by group | `B6_pca_{sp,mtb}_by_study_group` | |
| | PCoA (Bray-Curtis) + PERMANOVA, Bray-Curtis between groups | `B7_pcoa_braycurtis` | `B7_permanova_study_group`, `B8_braycurtis_between_groups` |
| **C · differential abundance** | Mann-Whitney + FDR per person, genus (CLR) and metabolites (log+z); consistency across datasets (metabolites matched by KEGG) | `C2_genus_consistency_heatmap`, `C4_mtb_kegg_consistency_heatmap` | `C1_*`, `C3_*`, `C4_mtb_kegg_consistency`, `per_dataset/*_diff_abundance_{genus,mtb}` |
| **D · microbiome ↔ metabolome** | Spearman genus × metabolite and Mantel r between the two omics' distances | `D3_wang_genus_x_mtb_clustermap` | `D1_spearman_genus_x_mtb_summary`, `D2_franzosa_top_pairs`, `per_dataset/*_spearman_genus_x_mtb` |
| | Same person vs different people (Mars, iHMP) | `D4_within_vs_between_subject` | |
| **E · batch effect** | All datasets together on the 66 shared species: PERMANOVA dataset vs disease, PCA/PCoA before and after per-dataset centering, silhouette | `E3_all_datasets_pca_pcoa` | `E1_dataset_x_health`, `E2_permanova_dataset_vs_disease`, `E3_silhouette` |
| **F · checks for the model** | F1 ground truth: variance of the 2 PCs and which omic dominates each PC | `F1_ground_truth_space` | `F1_ground_truth` |
| | F2 how well one omic alone recovers the ground truth | `F2_single_omic_vs_ground_truth` | `F2_single_omic_vs_ground_truth` |
| | F3 same person vs different people in ground-truth space | | `F3_within_vs_between_subject_gt` |
| | F4 is the missingness random? (vs group, age, time) | | `F4_missingness_mechanism`, `F4_erawijantari_group_x_status` |
| | F5 does the same subject have the missing omic in another sample? | | `F5_same_subject_donors` |
| | F6 which features drive the ground truth (weight per feature) | `F6_ground_truth_feature_concentration` | `F6_*`, `per_dataset/*_ground_truth_feature_weights` |
| | F7 do species-metabolite correlations repeat across datasets? | `F7_correlation_consistency_scatter` | `F7_correlation_consistency_between_datasets` |
| | F8 does Yachida help predict Erawijantari metabolites? | `F8_transfer_yachida_to_erawijantari` | `F8_transfer_yachida_to_erawijantari` |
| **G · networks** | Co-occurrence networks (Spearman \|r\| ≥ 0.6), healthy vs disease, all datasets | `G_network_<dataset>_<group>` | `G_network_summary` |
| **H · slides** | Omics link and single omic vs GT, computed from the tables above (were hard-coded in `slide_figures.py`) | `H1_slide_omics_link`, `H2_slide_single_omic_vs_gt` | |

Numbered checks in Colab → here: בדיקה 1 → F1, 2 → F2, 5 → F4, 6 → F5, 7 → F6, 8 → E, 9 → F7, 10 → F8;
the baselines and benchmark (בדיקות 3, 4, 4ב, 4ד, 11) are in `03_model_comparison`.

## Main findings

* **The two omics are only weakly linked.** Mantel r between microbiome and metabolome distances is 0.04–0.37 (highest in Franzosa), and only 1–16% of genus × metabolite pairs have |ρ| > 0.3 (D1). Translating one omic into the other is hard.
* **One omic dominates the ground truth, and it differs by dataset.** Metabolites alone recover the GT with r = 0.91–0.96 in Erawijantari, Wang and Yachida (0.74 in iHMP); species alone with r = 0.95 in Mars (Mars has only 24 metabolites). Franzosa is balanced (0.71 / 0.70) (F1, F2). The hard case is a sample missing the dominant omic.
* **The 2 GT PCs explain little variance** (PC1 6–15%, PC2 5–10%), and the weight is spread over many features (20–64 features make up 50%) (F1, F6).
* **Missingness looks random** with respect to study group, age and time (p > 0.05), except Wang vs group (p = 0.025) and Yachida vs age (p = 0.006) (F4).
* **The same subject almost always has the missing omic in another sample**: 95–99% of incomplete samples in Mars and iHMP, with a median gap of 1 timepoint (Mars) / 8 weeks (iHMP) (F5). Samples of the same person are closer (within/between 0.70–0.77 in GT space, F3). → a subject node in the graph.
* **Batch effect > disease effect**: on the 66 shared species, dataset explains R² = 0.097 vs 0.005 for healthy/case; centering inside each dataset removes the batch and keeps the disease signal (E2).
* **Yachida helps Erawijantari**: predicting Erawijantari metabolites from species, median ρ = 0.18 when training on Yachida vs −0.33 on Erawijantari alone (26 samples) (F8). Correlations of shared species-metabolite pairs keep the same sign in 76–98% of the strong pairs (F7).
