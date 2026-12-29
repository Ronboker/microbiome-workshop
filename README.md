# Microbiome workshop – final project

Estimating distances between samples when one omic (microbiome or metabolome) is missing.
Six paired datasets from the course; in each, about 40% of the samples are missing one omic.
The score is the Mantel correlation with the course ground truth (StandardScaler on both omics, PCA with 2 components, Euclidean distance).

## Structure

```
01_data_processing/    loading, normalization, shared functions; writes data/final_data
02_exploration/        exploration of the data
03_model_comparison/   baselines and simple models (mean, KNN, Ridge, RF, boosting, ...)
04_data_processing_kegg/  metabolite columns -> KEGG IDs, tables per dataset and merged, train/validation/test split,
                          log + z-score per dataset, GRAPE graph matrices (one folder per step)
05_train_the_model/    GRAPE code (MIT, github.com/maxiaoba/GRAPE) with a whole-omic mask; run in Colab
data/                  raw course data, outside sources, and the processed data
```

Each part saves its figures and tables in its own `results/` folder.

## Running

```bash
pip install -r requirements.txt
bash run_all.sh          # everything; part 3 takes about an hour
bash run_all.sh 1 2      # only data processing and exploration
```

Or run a single part from its folder, e.g. `python exploration.py`.

## Main results

- The microbiome and metabolome are only weakly linked (Mantel r 0.04–0.37 between their distance matrices).
- Which omic carries the ground truth depends on the dataset: metabolites in Erawijantari, Wang and Yachida; species in Mars.
- Missingness looks random. In the longitudinal datasets (Mars, iHMP), almost every incomplete sample has the missing omic in another sample of the same subject.
- Simple models improve only a little over filling with the mean: 0.588 → 0.638 (Ridge) / 0.645 (AdaBoost), mixed scenario, average over datasets. The best models are statistically tied.
- GRAPE so far performs about the same as Ridge.
