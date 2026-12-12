# 02 – Exploration

```bash
python exploration.py
```

All the exploration in one script, divided into parts:

- **A** – basic numbers, species distributions, species correlation heatmaps, samples per study group
- **B** – composition, diversity, changes over time, PCA and PCoA with PERMANOVA
- **C** – differential abundance (genus and metabolites) and consistency across datasets
- **D** – microbiome–metabolome correlations, same subject vs. different subjects
- **E** – batch effect across datasets
- **F** – checks related to the task: what drives the ground truth, how much each omic alone recovers it, whether the missingness is random, same-subject samples, transfer from Yachida to Erawijantari
- **G** – co-occurrence networks, healthy vs. disease
- **H** – figures for the slides

Figures and tables are saved in `results/` with the same letter as the part.
