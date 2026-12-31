"""Step 5: split the samples into train (70%), validation (15%) and test (15%), by subject.

Run from this folder (or through run_all.sh), after step 4:
    python split_train_validation_test.py

Input   ../04_complete_samples_zero_filled/output/complete_samples_zero_filled.tsv   (step 4)
Output  output/train.tsv, output/validation.tsv, output/test.tsv
                          the rows of the step-4 table, columns unchanged
        output/split_assignment.tsv
                          Dataset, Sample, Subject, Study.Group, split  (one row per sample)

How the split is made
- By subject, not by sample: all the samples of one subject (the repeat visits in Mars and
  iHMP) go to the same part, so no subject is seen in two parts (no leakage).
- Separately in every dataset, and inside it separately in every Study.Group: each dataset,
  and each of its groups, is about 70/15/15. Every dataset is in every part, so each one can
  later be normalized per part.
- Subjects are shuffled with a fixed seed (SEED), then given one by one, largest subject
  first, to the part that is furthest below its target number of samples. Because a subject
  with several visits cannot be split, the parts are 70/15/15 in samples only approximately.

Nothing in the table changes: the file is read as text, and the script checks that the three
parts together are exactly the step-4 table, cell by cell.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEP4 = HERE.parent / '04_complete_samples_zero_filled' / 'output'
OUT_DIR = HERE / 'output'
FRACTIONS = {'train': 0.70, 'validation': 0.15, 'test': 0.15}
SEED = 42


def read_text(path):
    """A table with every cell kept as the exact text in the file."""
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


def split_subjects(sizes, rng, fractions=FRACTIONS):
    """sizes: number of samples of each subject (Series, index = subject).
    Returns {subject: part}, each part getting close to its fraction of the samples.
    (Also used by step 9 for the CV folds, with other fractions.)"""
    order = sizes.sample(frac=1, random_state=rng.integers(2**32)).sort_values(ascending=False, kind='stable')
    target = {p: f * sizes.sum() for p, f in fractions.items()}
    have = dict.fromkeys(fractions, 0)
    out = {}
    for subject, n in order.items():
        part = max(fractions, key=lambda p: target[p] - have[p])   # furthest below its target
        out[subject] = part
        have[part] += n
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = read_text(STEP4 / 'complete_samples_zero_filled.tsv')
    assert (table['Subject'] != '').all(), 'samples without Subject'
    assert not table['Sample'].duplicated().any(), 'duplicate Sample IDs'
    # a subject belongs to one dataset and one group (true in the course data)
    assert (table.groupby('Subject')[['Dataset', 'Study.Group']].nunique() == 1).all().all()

    rng = np.random.default_rng(SEED)
    part_of_subject = {}
    for _, rows in table.groupby(['Dataset', 'Study.Group'], sort=True):
        part_of_subject.update(split_subjects(rows.groupby('Subject').size(), rng))
    split = table['Subject'].map(part_of_subject)

    # ---- checks
    assert split.notna().all()
    assert (table.assign(split=split).groupby('Subject')['split'].nunique() == 1).all(), 'subject in two parts'
    parts = {p: table[split == p] for p in FRACTIONS}
    for p, rows in parts.items():
        missing = set(table['Dataset']) - set(rows['Dataset'])
        assert not missing, f'{p} has no samples of {missing}'
    rebuilt = pd.concat(parts.values()).sort_index()
    assert rebuilt.equals(table), 'the parts are not exactly the step-4 table'

    for p, rows in parts.items():
        rows.to_csv(OUT_DIR / f'{p}.tsv', sep='\t', index=False, quoting=csv.QUOTE_NONE)
        assert read_text(OUT_DIR / f'{p}.tsv').equals(rows.reset_index(drop=True)), f'{p}.tsv differs'
    table[['Dataset', 'Sample', 'Subject', 'Study.Group']].assign(split=split).to_csv(
        OUT_DIR / 'split_assignment.tsv', sep='\t', index=False)

    # ---- summary: samples (and subjects) per dataset and part
    samples = pd.crosstab(table['Dataset'], split)[list(FRACTIONS)]
    subjects = pd.crosstab(table.drop_duplicates('Subject')['Dataset'],
                           split[table.drop_duplicates('Subject').index])[list(FRACTIONS)]
    samples.loc['total'] = samples.sum()
    subjects.loc['total'] = subjects.sum()
    pct = samples.div(samples.sum(axis=1), axis=0).mul(100).round(1)
    print('samples per part (subjects in brackets, % of the dataset\'s samples after the slash)')
    print(pd.DataFrame({p: [f'{s} ({u}) / {c}%' for s, u, c in zip(samples[p], subjects[p], pct[p])]
                        for p in FRACTIONS}, index=samples.index).to_string())


if __name__ == '__main__':
    main()
