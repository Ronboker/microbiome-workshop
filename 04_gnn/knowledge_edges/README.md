# Knowledge edges (NJC19, KEGG)

Species–metabolite edges from prior biological knowledge, to add to the GRAPE graph.

- `build_njc19_edges.py` – edges from NJC19 (Lim et al. 2020). Runs offline.
- `kegg_fetch.py` – downloads pathway data from KEGG. Needs internet access to rest.kegg.jp, so run it in Colab. Not run yet.
- `build_kegg_edges.py` – builds edges from the KEGG download. Runs offline.

## Running

From the code folder:

```bash
python 04_gnn/knowledge_edges/build_njc19_edges.py --data data/raw \
    --njc19 data/external/NJC19/NJC19_network_data_and_code.zip --out data/knowledge_edges
```

KEGG:

```bash
python kegg_fetch.py --data ../../data/raw --out kegg_raw       # needs internet
python build_kegg_edges.py --data ../../data/raw --kegg kegg_raw --out ../../data/knowledge_edges
```

## NJC19 output (`data/knowledge_edges/`)

- `njc19_edges.csv` – the edges: dataset, species column, metabolite column, produces / consumes, number of sources
- `njc19_species_map.csv`, `njc19_metabolite_map.csv` – how each of our columns was mapped (or why not)
- `njc19_coverage.csv` – coverage per dataset
- `njc19_activities_raw.csv` – all NJC19 activities, unfiltered

| Dataset | Species mapped | Metabolites mapped | Edges |
|---|---|---|---|
| Erawijantari | 69/187 | 82/187 | 266 |
| Franzosa | 61/147 | 23/147 | 147 |
| Mars | 65/174 | 21/24 | 285 |
| Wang | 69/157 | 20/157 | 228 |
| Yachida | 67/159 | 74/159 | 257 |
| iHMP | 49/107 | 8/107 | 6 |

1,189 edges in total. Coverage is partial: many species are unnamed (e.g. `sp900548245`), NJC19 has only 266 small
molecules, and most iHMP metabolites are unidentified, so NJC19 does not help there.

## Main choices

- GTDB genus names are converted to NCBI names (e.g. Phocaeicola → Bacteroides), only when the NCBI name exists in NJC19.
- Only positive activities (produces / consumes) become edges.
- Unnamed species are not mapped.
- Metabolites are matched by KEGG id first, then by name (L-/D- prefixes removed, "X acid" = "X-ate").
- Edges are built within each dataset only.
- KEGG: global overview maps are removed, and metabolites in more than 30 pathways get no edges.

KEGG edges only mean that the species has genes of a pathway the metabolite is in, so they are denser and less specific than NJC19.
