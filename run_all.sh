#!/usr/bin/env bash
# Runs the whole project from the raw data, in order. From the code folder:
#     bash run_all.sh            # everything (about 1-2 hours on 4 CPUs, most of it in part 3)
#     bash run_all.sh 1 2        # only parts 1 and 2
# The data is in data/ inside this folder (see config.py), or in $MICROBIOME_DATA.
set -euo pipefail
cd "$(dirname "$0")"
PARTS=${*:-1 4 2 3}
DATA=$(python3 -c "import config; print(config.DATA_DIR)")

for p in $PARTS; do
  case $p in
    1)
      echo "== 1. data processing"
      (cd 01_data_processing && mkdir -p results && python3 build_final_data.py > results/build_final_data_log.txt) ;;
    2)
      echo "== 2. exploration"
      (cd 02_exploration && mkdir -p results && python3 exploration.py > results/exploration_log.txt) ;;
    3)
      echo "== 3. model comparison"
      (cd 03_model_comparison && mkdir -p results && python3 model_comparison.py > results/model_comparison_log.txt) ;;
    4)
      echo "== 4. metabolite columns -> KEGG IDs; clinical + species + metabolites per dataset"
      (cd 04_data_processing_kegg/01_kegg_column_names && python3 kegg_column_names.py)
      (cd 04_data_processing_kegg/02_combine_clinical_species_metabolites && python3 combine_tables.py)
      (cd 04_data_processing_kegg/03_merge_all_datasets && python3 merge_all_datasets.py)
      (cd 04_data_processing_kegg/04_complete_samples_zero_filled && python3 complete_samples_zero_filled.py)
      (cd 04_data_processing_kegg/05_train_validation_test_split && python3 split_train_validation_test.py)
      (cd 04_data_processing_kegg/06_log_zscore_per_dataset && python3 log_zscore_per_dataset.py)
      (cd 04_data_processing_kegg/07_grape_graph_train && python3 grape_graph_train.py)
      (cd 04_data_processing_kegg/08_grape_graph_validation && python3 grape_graph_validation.py)
      (cd 04_data_processing_kegg/09_cv_folds && python3 cv_folds.py) ;;
  esac
done
