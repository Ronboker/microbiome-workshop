"""Paths shared by every part of the project.

The data is part of the repository, in the folder data/ inside the code folder:

    code/
        data/raw/             <- the 6 course datasets (metadata.tsv, species.tsv, mtb.tsv, mtb.map.tsv)
        data/external/        <- outside sources (NJC19; KEGG compound list, downloaded by 04_data_processing_kegg)
        data/final_data/      <- written by 01_data_processing
        data/knowledge_edges/ <- species <-> metabolite edges (NJC19)

Another location can be set with the environment variable MICROBIOME_DATA (the folder that holds
raw/, final_data/, external/). In Google Colab the folder is found automatically in Drive.
"""
import glob
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent


def _find_data_dir():
    env = os.environ.get('MICROBIOME_DATA')
    if env:
        return Path(env).expanduser().resolve()
    for cand in [CODE_DIR / 'data', CODE_DIR.parent / 'data']:
        if (cand / 'raw').is_dir():
            return cand
    # Google Colab: look for a species.tsv anywhere in Drive (data/raw/<dataset>/species.tsv)
    hits = glob.glob('/content/drive/MyDrive/**/raw/*/species.tsv', recursive=True)
    if hits:
        return Path(hits[0]).parents[2]
    raise FileNotFoundError(
        'Data folder not found. Put the course data in data/raw inside the code folder '
        'or set MICROBIOME_DATA=/path/to/data')


DATA_DIR = _find_data_dir()
RAW_DIR = DATA_DIR / 'raw'                    # the original course data (never written to)
FINAL_DIR = DATA_DIR / 'final_data'           # data products written by 01_data_processing
EXTERNAL_DIR = DATA_DIR / 'external'          # NJC19 and other outside sources
KNOWLEDGE_DIR = DATA_DIR / 'knowledge_edges'  # species <-> metabolite edges (01_data_processing/knowledge_edges)

DATASETS = ['ERAWIJANTARI_GASTRIC_CANCER_2020', 'FRANZOSA_IBD_2019', 'MARS_IBS_2020',
            'WANG_ESRD_2020', 'YACHIDA_CRC_2019', 'iHMP_IBDMDB_2019']
