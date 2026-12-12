# Microbiome–metabolome distances with a missing omic

Workshop in Computational Analysis of the Microbiome — final project code.

**Task.** Six paired microbiome + metabolome datasets. In each, about 40% of the samples are missing a whole
omic (species or metabolites). The goal is to estimate the distances between all samples as if both omics had
been measured. Score: Mantel r between the estimated distances and the course ground truth
(StandardScaler on both omics → PCA(2) → Euclidean distance).

## Structure

```
code/
├── README.md                  ← this file
├── config.py                  ← where the data is (data/ by default, or $MICROBIOME_DATA, or Google Drive in Colab)
├── data/                      ← the course data + everything made from it (see below)
├── run_all.sh                 ← runs everything from the raw data, in order
├── requirements.txt
│
├── 01_data_processing/        ← loading, checks, normalization, data products → data/final_data
│   ├── data_utils.py              shared data functions (used by every part)
│   ├── analysis_utils.py          shared analysis functions: ground truth, Mantel, PERMANOVA, LogZ, folds, Results
│   ├── build_final_data.py        python build_final_data.py
│   └── results/                   figures, tables, build_final_data_log.txt
│
├── 02_exploration/            ← all the exploration, in one Python file
│   ├── exploration.py             python exploration.py
│   └── results/                   37 figures, 45 tables, exploration_log.txt
│
├── 03_model_comparison/       ← baselines, benchmark, all course models, robustness checks
│   ├── model_comparison.py        python model_comparison.py
│   ├── imputation_checks.py
│   └── results/                   figures, tables, model_comparison_log.txt
│
├── 04_gnn/                    ← everything for the GNN (GRAPE) run
│   ├── README.md                  task, data, findings, baselines to beat, GRAPE results and lessons, checklist
│   └── knowledge_edges/           NJC19 / KEGG species ↔ metabolite edges
```

The previous code and results (Colab notebooks, GRAPE code and runs, earlier result folders) are kept in
`02_project/archive`, next to this folder and **outside the repository**. See `archive/README.md` there.

Each folder has its own README with every check and output file listed.

## Data

All the data is inside the repository, so a clone has everything needed to run:

```
data/
├── raw/<DATASET>/{metadata,species,mtb,mtb.map}.tsv   ← the 6 course datasets (input, never written to)
├── external/NJC19/                                     ← NJC19 network (zip + extracted files + paper README)
├── final_data/                                         ← written by 01_data_processing (60 files)
└── knowledge_edges/                                    ← written by 04_gnn/knowledge_edges (NJC19 edges)
```

Another location can be set with `MICROBIOME_DATA=/path/to/data`.

## Run

```bash
pip install -r requirements.txt
bash run_all.sh            # 1 → 4 → 2 → 3; about 1–2 hours on 4 CPUs, almost all of it in part 3
bash run_all.sh 1 4 2      # without the model comparison: under a minute
```

| Part | Command | Time |
|---|---|---|
| 1 · data | `cd 01_data_processing && python build_final_data.py` | ~15 s |
| 4 · knowledge edges | `python 04_gnn/knowledge_edges/build_njc19_edges.py --data data/raw --njc19 data/external/NJC19/NJC19_network_data_and_code.zip --out data/knowledge_edges` | ~5 s |
| 2 · exploration | `cd 02_exploration && python exploration.py` | ~30 s |
| 3 · model comparison | `cd 03_model_comparison && python model_comparison.py` | 1–2 h |

All the code is in plain Python files. Each part is one script that saves every figure and table to its `results/`
folder; `run_all.sh` also saves everything it printed to `results/*_log.txt`. The scripts are organized in cells (`# %%`),
so they can also be run cell by cell in VS Code / Spyder / Jupyter. In Colab: mount Drive, `%cd` into the part's
folder and `!python <script>.py`; `config.py` finds the data in Drive.

## Main results

| | Result |
|---|---|
| **Data (01)** | 6 datasets, 26–264 complete samples each; ~40% of samples miss a whole omic; Mars and iHMP are longitudinal. Everything is normalized inside each dataset (CLR for species, log + z for metabolites) and saved to `data/final_data` (60 files). |
| **Exploration (02)** | The omics are weakly linked (Mantel r 0.04–0.37). One omic dominates the GT, and it differs by dataset (metabolites in Erawijantari / Wang / Yachida, species in Mars). Missingness looks random. 95–99% of incomplete longitudinal samples have the missing omic in another sample of the same subject. Batch ≫ disease effect. |
| **Simple models (03)** | Scored like the submission (mixed, mean over datasets): mean 0.588 → best 0.645 (AdaBoost), Ridge 0.638; the top ~8 models are statistically tied. In the sample split, the subject mean beats all models in Mars / iHMP. No leakage; the controls behave. |
| **GNN (04)** | GRAPE with block masking ≈ ridge (0.584 vs 0.591 on its own 3-fold protocol); clearly better only in Erawijantari. NJC19 edges, more layers and joint training did not help. Next steps are in `04_gnn/README.md`. |

## From the Colab notebook to here

| Colab (`02_project/archive/exploration/Copy_of_סדנה_מיקרוביום.ipynb`) | Here |
|---|---|
| Part 0, B, C (load, sample table, normalization, taxonomy, summary metrics, save to `final_data`) | `01_data_processing` |
| Part A, C2, D, check 1, 2, 5–10, networks, study-group plots | `02_exploration/exploration.py` |
| Checks 3, 4, diagnostic, 4b, 4d / full check 4, 11, `imputation_checks` | `03_model_comparison/model_comparison.py` |
| GRAPE (`grape_pipeline*.py`) and its runs | `02_project/archive/grape` and `02_project/archive/old_results/grape` (outside the repository), summarized in `04_gnn/README.md` |
