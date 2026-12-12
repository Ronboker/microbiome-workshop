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
      echo "== 4. GNN inputs: NJC19 knowledge edges"
      mkdir -p 04_gnn/knowledge_edges/results
      python3 04_gnn/knowledge_edges/build_njc19_edges.py --data "$DATA/raw" \
        --njc19 "$DATA/external/NJC19/NJC19_network_data_and_code.zip" --out "$DATA/knowledge_edges" \
        > 04_gnn/knowledge_edges/results/build_njc19_log.txt
      cp "$DATA/knowledge_edges/njc19_coverage.csv" 04_gnn/knowledge_edges/results/ ;;
  esac
done
