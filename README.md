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
                          log + z-score per dataset, GRAPE graph matrices, 5 CV folds (one folder per step)
05_train_the_model/    GRAPE code (MIT, github.com/maxiaoba/GRAPE) with a whole-omic mask; run in Colab;
                       run_cv.py (cross validation) and cv_evaluate.py (GRAPE vs baselines, per omic)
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

## Cross validation of GRAPE

As in the GRAPE paper (5 trials, mean ± sd), with what our compute allows (≤ 90 min on a Colab GPU):
5 folds by subject on train + validation (step 4/09; the test part is not used). Fold 0 chooses
hide_frac (0.2 / 0.4 / 0.6); folds 1-4 are reported. Early stopping on an inner set (15% of each
fold's train subjects), never on the reported patients. Every omic is scored separately (species
hidden, metabolites hidden), then the two are averaged; MAE on the z values and the Mantel r of
the project. Baselines (mean, Ridge) on the same folds.

```bash
python run_cv.py --budget_min 85 --out /content/drive/MyDrive/grape_cv   # in Colab, from 05_train_the_model
python cv_evaluate.py --runs <that folder>                               # anywhere; results/cv/
```
