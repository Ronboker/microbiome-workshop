# 4. Data processing: metabolite names → KEGG IDs

The metabolite columns of the six datasets are named differently (`C00086_Urea`, `HILIC-pos_Cluster_0152: acetylcholine`, `HILp_TF58__valine`, `Indole`, ...). This step renames them to KEGG compound IDs, so the same metabolite has the same name in every dataset. Only the metabolome is renamed; species and metadata are not touched.

```bash
python kegg_rename.py
```

Output:
- `data/final_data/mtb_kegg/<dataset>_mtb_kegg.tsv`: the original `mtb.tsv` with renamed columns. Only the header line changes; the values are byte-identical to the raw file.
- `results/<dataset>_kegg_mapping.tsv`: for every column, the old name, the new name, the metabolite name, and how the KEGG ID was found.
- `results/summary.tsv`: counts per dataset.

The KEGG compound list is downloaded on the first run (`https://rest.kegg.jp/list/compound`, into `data/external/kegg/`). It is not in the repository, because KEGG does not allow redistributing it.

## How a column gets its KEGG ID

The first rule that works:

1. **map**: the `KEGG` column of the dataset's own `mtb.map.tsv`.
2. **column name**: the column name starts with a KEGG ID (`C00898_Tartrate`). Used for 41 Erawijantari columns that are missing from its map file.
3. **name match**: the metabolite name inside the column name is looked up in the names of all six map files, then in KEGG's names and synonyms. The exact name is tried first, then standard spelling variants: `-ic acid` ↔ `-ate`, inverted GC-MS names (`Propanoic acid, 2-methyl-`), `2-deoxy` → `2'-deoxy`, `acetyl` → `acetyl-L-`, and the `L-` form. Case and spaces are ignored. A name that points to more than one KEGG ID is not used.
4. **none**: the original column name is kept, so no column is dropped.

If two columns of one dataset get the same KEGG ID, the second and third get `_2`, `_3`.

## Result

| dataset | metabolites | with KEGG | no chemical name | named, no KEGG |
|---|---|---|---|---|
| Erawijantari | 187 | 182 | 0 | 5 |
| Franzosa | 147 | 38 | 95 | 14 |
| Mars | 24 | 23 | 0 | 1 |
| Wang | 157 | 73 | 8 | 76 |
| Yachida | 159 | 156 | 0 | 3 |
| iHMP | 107 | 21 | 79 | 7 |

- **No chemical name**: columns that are only a measurement cluster (`...: NA`, `882_unknown`). They cannot be mapped.
- **Named, no KEGG**: mostly lipids without one structure (`C54:3 TAG`, `C36:2 DAG`) and volatile compounds from Wang's GC-MS (`2-Octanone`, `Methyl butyrate`) that KEGG does not list.
- **Duplicates**: Franzosa measures some metabolites with more than one method (cholate ×3, phenylalanine ×2, ...). In Wang, three different `Xylene` columns (probably isomers) all get the general KEGG ID for xylene, C19551.
