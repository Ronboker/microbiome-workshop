"""Cross validation of GRAPE on the 5 folds of step 4/09, in one command that fits a time budget.

In Colab (Runtime > Change runtime type > GPU), as in train_omics.py:
    !git clone https://github.com/Ronboker/microbiome-workshop.git
    %cd microbiome-workshop/05_train_the_model
    !pip install torch==2.8.0 torch_geometric
    from google.colab import drive; drive.mount('/content/drive')
    !python run_cv.py --budget_min 85 --out /content/drive/MyDrive/grape_cv
Then, on any computer, with the folder copied from Drive:
    python cv_evaluate.py --runs <the --out folder>

What it does (--stage all, the default), in order
1. time   a short run (--time_epochs) on fold 0 -> seconds per epoch.
2. grid   on fold 0 (train = folds 1-4 minus the inner set, validation = fold 0): one run per
          value of --grid (hide_frac), with early stopping, at most --grid_epochs epochs. The
          winner = the lowest balanced MAE on fold 0 (the mean of the MAE with species hidden and
          the MAE with metabolites hidden). -> grid/grid_results.tsv
3. E      the epoch cap of the CV runs, from the time left:
          E = 0.9 x time left / (folds to run x seconds per epoch), rounded down to 500.
          It depends only on times, never on validation results, and is the same for every fold.
4. cv     folds 1-4 (fold 0 was used by the grid) with the winner, --seed k, early stopping,
          at most E epochs. -> cv/cv_results.tsv
GRAPE's other settings are not changed (lr 0.001, 3 layers, 64 units, mean aggregation); ours
are train_omics.py's defaults (--mask_mode omic, --loss_mode 2).

Every run writes its own folder as soon as it ends (summary.json, predictions.npz, curves.png,
result.pkl); a run whose summary.json exists is not run again. So after a disconnect, the same
command goes on from where it stopped (a half-finished run is started again). The cv settings
(E and hide_frac) are saved in cv/cv_settings.json at the start of the cv stage and reused when
it continues, so all folds get the same ones. To set them yourself:
    !python run_cv.py --stage cv --hide_frac 0.4 --epochs 4000 --out ...
"""
import argparse
import json
import math
import os
import os.path as osp
import shlex
import shutil
import subprocess
import sys
import time

import pandas as pd

HERE = osp.dirname(osp.abspath(__file__))
FOLD_DIR = osp.join(HERE, '..', '04_data_processing_kegg', '09_cv_folds', 'output')


def run(fold, out_dir, epochs, hide_frac, seed, early_stop, args):
    """One train_omics.py run on the graph of a fold; returns its summary.json."""
    summary = osp.join(out_dir, 'summary.json')
    if osp.exists(summary):
        print(f'-- {out_dir}: already done, not run again')
    else:
        if osp.exists(out_dir):                        # half-finished (disconnect): start it again
            shutil.rmtree(out_dir)
        cmd = [sys.executable, osp.join(HERE, 'train_omics.py'),
               '--graph', osp.join(args.fold_dir, f'fold{fold}', 'graph.npz'), '--out_dir', out_dir,
               '--epochs', str(epochs), '--hide_frac', str(hide_frac), '--seed', str(seed),
               '--eval_every', str(args.eval_every), '--early_stop', str(early_stop),
               '--print_every', str(args.print_every)] + shlex.split(args.extra)
        print('-- ' + ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=HERE)
    with open(summary) as f:
        return json.load(f)


def row(s, **extra):
    m = s['metrics']
    return dict(**extra, balanced_mae=s['balanced_mae'], balanced_rmse=s['balanced_rmse'],
                mae_species_hidden=m['sp_hidden_species_mae'], mae_metabolites_hidden=m['mtb_hidden_metabolites_mae'],
                best_epoch=s['best_epoch'], epochs_run=s['epochs_run'], cap=s['epochs'],
                stopped_early=s['stopped_early'], minutes=round(s['train_seconds'] / 60, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', default='all', choices=['all', 'time', 'grid', 'cv'])
    p.add_argument('--out', default=osp.join(HERE, 'cv_runs'))       # in Colab: a folder in Drive
    p.add_argument('--fold_dir', default=FOLD_DIR)
    p.add_argument('--budget_min', type=float, default=85)            # whole run (from the start of
                                                                      # this command), install not included
    p.add_argument('--time_epochs', type=int, default=300)
    p.add_argument('--grid', default='0.2,0.4,0.6')                  # values of hide_frac
    p.add_argument('--grid_epochs', type=int, default=3000)           # epoch cap of every grid run
    p.add_argument('--folds', type=int, nargs='+', default=[1, 2, 3, 4])
    p.add_argument('--epochs', type=int, default=None)                # cv epoch cap (default: from the budget)
    p.add_argument('--hide_frac', type=float, default=None)           # cv hide_frac (default: the grid winner)
    p.add_argument('--eval_every', type=int, default=50)
    p.add_argument('--early_stop', type=int, default=10)              # patience, in evaluations (10 x 50 epochs)
    p.add_argument('--print_every', type=int, default=500)
    p.add_argument('--extra', default='')                             # more train_omics.py arguments, as one string
    args = p.parse_args()
    t0 = time.time()
    elapsed = lambda: (time.time() - t0) / 60                         # noqa: E731
    stages = ['time', 'grid', 'cv'] if args.stage == 'all' else [args.stage]

    # ---- 1. seconds per epoch
    if 'time' in stages:
        print(f'\n===== 1. timing: {args.time_epochs} epochs on fold 0', flush=True)
        s = run(0, osp.join(args.out, 'time'), args.time_epochs, 0.4, 0, 0, args)
        print(f'===== {s["sec_per_epoch"]:.3f} s per epoch ({elapsed():.1f} min so far)')

    # ---- 2. grid on fold 0
    if 'grid' in stages:
        values = [float(v) for v in args.grid.split(',')]
        print(f'\n===== 2. grid on fold 0: hide_frac {values}, early stopping, cap {args.grid_epochs}', flush=True)
        rows = [row(run(0, osp.join(args.out, 'grid', f'hide_frac_{h}'), args.grid_epochs, h, 0, args.early_stop, args),
                    hide_frac=h) for h in values]
        grid = pd.DataFrame(rows).sort_values('balanced_mae')
        grid.to_csv(osp.join(args.out, 'grid', 'grid_results.tsv'), sep='\t', index=False)
        print(grid.to_string(index=False))
        print(f'===== winner: hide_frac {grid.iloc[0]["hide_frac"]} ({elapsed():.1f} min so far)')

    # ---- 3 + 4. cv on folds 1-4
    if 'cv' in stages:
        cv_dir = osp.join(args.out, 'cv')
        settings_file = osp.join(cv_dir, 'cv_settings.json')
        settings = {}
        if osp.exists(settings_file):
            with open(settings_file) as f:
                settings = json.load(f)
        hide_frac = args.hide_frac if args.hide_frac is not None else settings.get('hide_frac')
        if hide_frac is None:
            grid_file = osp.join(args.out, 'grid', 'grid_results.tsv')
            assert osp.exists(grid_file), 'no grid results: run the grid stage first, or give --hide_frac'
            hide_frac = float(pd.read_csv(grid_file, sep='\t').sort_values('balanced_mae').iloc[0]['hide_frac'])
        epochs = args.epochs if args.epochs is not None else settings.get('epochs')
        if epochs is None:
            time_file = osp.join(args.out, 'time', 'summary.json')
            assert osp.exists(time_file), 'no timing run: run the time stage first, or give --epochs'
            with open(time_file) as f:
                spe = json.load(f)['sec_per_epoch']
            todo = [k for k in args.folds if not osp.exists(osp.join(cv_dir, f'fold{k}', 'summary.json'))]
            left = args.budget_min * 60 - (time.time() - t0)
            epochs = max(500, math.floor(0.9 * left / (max(1, len(todo)) * spe) / 500) * 500)
            print(f'\n===== 3. epoch cap: {left / 60:.1f} min left, {spe:.3f} s per epoch, {len(todo)} folds '
                  f'-> E = {epochs}' + ('  (budget too small for 500: still 500)' if 0.9 * left < 500 * len(todo) * spe else ''))
        os.makedirs(cv_dir, exist_ok=True)
        with open(settings_file, 'w') as f:
            json.dump(dict(hide_frac=hide_frac, epochs=epochs, early_stop=args.early_stop,
                           eval_every=args.eval_every, extra=args.extra), f, indent=2)

        print(f'\n===== 4. cv: folds {args.folds}, hide_frac {hide_frac}, early stopping, cap {epochs}', flush=True)
        rows = []
        for k in args.folds:
            rows.append(row(run(k, osp.join(cv_dir, f'fold{k}'), epochs, hide_frac, k, args.early_stop, args),
                            fold=k, hide_frac=hide_frac))
            print(f'===== fold {k} done ({elapsed():.1f} min so far)', flush=True)
        done = [k for k in range(5) if osp.exists(osp.join(cv_dir, f'fold{k}', 'summary.json'))]
        res = pd.DataFrame([row(json.load(open(osp.join(cv_dir, f'fold{k}', 'summary.json'))), fold=k,
                                hide_frac=hide_frac) for k in done])
        res.to_csv(osp.join(cv_dir, 'cv_results.tsv'), sep='\t', index=False)
        print(res.to_string(index=False))
        print(f'===== balanced MAE over folds {done}: {res["balanced_mae"].mean():.4f} +- '
              f'{res["balanced_mae"].std(ddof=1) if len(res) > 1 else float("nan"):.4f} '
              f'(total {elapsed():.1f} min). Full evaluation: python cv_evaluate.py --runs {args.out}')


if __name__ == '__main__':
    main()
