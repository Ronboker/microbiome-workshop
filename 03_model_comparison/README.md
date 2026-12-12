# 03 – Model comparison

```bash
python model_comparison.py      # about an hour
```

Compares simple ways to fill in the missing omic. We hide one omic in complete samples, recover it, and compare the distances to the ground truth. Folds are split by subject.

1. Naive baselines with 10–60% simulated missingness
2. Benchmark with 3 seeds, raw vs. log input
3. Comparison to the numbers in the project document
4. Input transforms (zero/floor indicators, clipping)
5. All the simple models from the course, evaluated as in the submission, with Mantel permutation tests and Friedman/Wilcoxon comparisons
6. Using other samples of the same subject (Mars, iHMP)
7. Robustness checks (`imputation_checks.py`): leakage, negative and positive controls, missingness mechanism, learning curve

Mixed scenario, average over datasets: mean 0.588, Ridge 0.638, AdaBoost 0.645. Most of the better models are not significantly different from each other. In Mars and iHMP, the mean of the same subject's other samples beats all the models.
