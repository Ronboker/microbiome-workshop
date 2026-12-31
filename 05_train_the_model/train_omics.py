"""Train GRAPE on our graph (step 4/08: train patients + validation patients), with the
whole-omic mask.

This file replaces GRAPE's train_mdi.py: the arguments and the run are the same, but the data
comes from our graph instead of a UCI table (GRAPE's uci/uci_data.py, get_data).
Everything that is ours, not GRAPE's, is marked with "CHANGED (microbiome-workshop)"
(here, in utils/utils.py, training/gnn_mdi.py, models/egsage.py and models/gnn_model.py).

In Colab (Runtime > Change runtime type > GPU):
    !git clone https://github.com/Ronboker/microbiome-workshop.git
    %cd microbiome-workshop/05_train_the_model
    !pip install torch_geometric
    !python train_omics.py --epochs 200 --log_dir test_run       # a quick check first
If the import fails with "module 'torch.jit' has no attribute 'script'", the PyTorch in Colab
is newer than torch_geometric supports: install a matching pair, e.g.
    !pip install torch==2.8.0 torch_geometric        (tested: torch 2.8.0 + torch_geometric 2.8.1)
Results go to omics/test/train/<log_dir>/ (a new --log_dir for every run: GRAPE refuses to
overwrite an existing one): result.pkl (curves and predictions), curves.png, cmd_input.txt,
and our heldout_edges.npz (which edges were predicted, to match the predictions in result.pkl).

What the model trains on and what it is tested on (default graph: graph_train_val.npz)
- Training: only the train patients' edges (edge_split 0). Every epoch, --hide_frac of the
  train patients get one whole omic hidden (drawn again every epoch, GRAPE: known_mask in
  training/gnn_mdi.py); the model predicts them and the loss is computed on them.
- Evaluation, every epoch: the model gets the train edges plus the VISIBLE omic of the
  validation patients (edge_split 1) and predicts their HIDDEN omic (edge_split 2: half of
  the validation samples lost their metabolites, half their species, chosen in step 4/08).
  It is printed as "test RMSE" / "test MAE" ("test" is GRAPE's name): here it is the error on our
  VALIDATION patients (step 5), not on the test split, which is not used yet.
  Baselines on the same hidden validation edges (one model per dataset, trained on the train
  patients, predicting the hidden omic from the visible one):
                                     RMSE     MAE     RMSE species  RMSE metabolites
      always 0 (= the train mean)    0.9975   0.7857  1.0091        0.9817
      KNN (k = 10)                   0.9908   0.7594  0.9955        0.9845
      Ridge                          0.9688   0.7433  0.9900        0.9394
  GRAPE has learned something only if it is below "always 0"; the target is Ridge.
- With the old graph_train.npz (--graph ...07_grape_graph_train/output/graph_train.npz)
  there are no validation patients: --test_frac of the train patients get one omic held out
  for the whole run instead, as before.

With a CV fold graph (step 4/09, 04_data_processing_kegg/09_cv_folds/output/fold<k>/graph.npz; run
them all with run_cv.py): training on the 'fit' patients only (edge_split 0). Evaluation on the
fold's validation patients in three scenarios, always with the fit edges + the visible omic:
sp_hidden (all their species hidden), mtb_hidden (all their metabolites hidden) and mixed (half /
half, val_hide_mixed; this one is GRAPE's per-epoch "test" curve). With --early_stop > 0 the run
stops when the balanced MSE on the inner patients (edge_split 3, species hidden and metabolites
hidden, the mean of the two) has not improved for --early_stop checks (one check every
--eval_every epochs), and the weights of the best check are restored before the final
evaluation. The final evaluation writes predictions.npz and summary.json (see training/gnn_mdi.py).

The loss (--loss_mode): 2 (our default) = MSE on the hidden edges, separately for species
and for metabolites, then the average of the two (each omic weighs the same). 1 = MSE on
the hidden edges only (GRAPE averages it over all train edges, so it looks small). 0 =
GRAPE's default, MSE on all train edges.
"""
import argparse
import os
import os.path as osp
import sys

import numpy as np
import torch
from torch_geometric.data import Data

from training.gnn_mdi import train_gnn_mdi
from utils.utils import auto_select_gpu, get_known_mask, get_omic_known_mask, mask_edge

HERE = osp.dirname(osp.abspath(__file__))
DEFAULT_GRAPH = osp.join(HERE, '..', '04_data_processing_kegg', '08_grape_graph_validation', 'output',
                         'graph_train_val.npz')


# ===== CHANGED (microbiome-workshop): replaces GRAPE's uci/uci_data.py get_data =====
def load_data(args):
    """Our graph -> the torch_geometric Data object that train_gnn_mdi expects."""
    g = np.load(args.graph)
    x = torch.tensor(g['x'], dtype=torch.float)                     # [N x F]
    edge_index = torch.tensor(g['edge_index'], dtype=torch.long)    # [2 x 2E], both directions
    edge_attr = torch.tensor(g['edge_attr'], dtype=torch.float)     # [2E x 1]
    edge_omic = torch.tensor(g['edge_omic'], dtype=torch.long)      # [E] 0 species, 1 metabolite
    n_patients = int(g['n_patients'])
    n_edges = edge_omic.shape[0]
    assert edge_index.shape[1] == 2 * n_edges == edge_attr.shape[0]

    def both(mask):                       # a mask over the E edges -> over the 2E directed edges
        return torch.cat((mask, mask), dim=0)

    torch.manual_seed(args.seed)
    eval_sets = None
    if 'patient_role' in g:
        # CV fold graph (step 4/09): 0 fit, 1 validation, 3 inner; nothing hidden yet
        split = torch.tensor(g['edge_split'], dtype=torch.long)
        edge_patient = edge_index[0, :n_edges]
        hide_mixed = torch.tensor(g['val_hide_mixed'], dtype=torch.long)[edge_patient]
        train_mask = split == 0

        def scenario(part, hide_of_edge):
            """part (1 validation / 3 inner) with omic hide_of_edge hidden: input = fit edges + the
            visible edges of part, target = the hidden ones."""
            hidden = (split == part) & (edge_omic == hide_of_edge)
            inp_index, inp_attr = mask_edge(edge_index, edge_attr, both(train_mask | ((split == part) & ~hidden)), True)
            return dict(input_edge_index=inp_index, input_edge_attr=inp_attr, mask=hidden,
                        target_edge_index=edge_index[:, :n_edges][:, hidden],
                        target_labels=edge_attr[:n_edges, 0][hidden], target_omic=edge_omic[hidden])

        eval_sets = {'sp_hidden': scenario(1, 0), 'mtb_hidden': scenario(1, 1), 'mixed': scenario(1, hide_mixed),
                     'inner_sp_hidden': scenario(3, 0), 'inner_mtb_hidden': scenario(3, 1)}
        test_mask = eval_sets['mixed']['mask']
        test_input_mask = train_mask | ((split == 1) & ~test_mask)
        role = g['patient_role']
        what = (f'fold {int(g["fold"])}: {int((role == 0).sum())} fit + {int((role == 3).sum())} inner + '
                f'{int((role == 1).sum())} validation patients')
    elif 'edge_split' in g:
        # graph with validation patients (step 4/08): 0 train, 1 validation visible, 2 hidden
        split = torch.tensor(g['edge_split'], dtype=torch.long)
        train_mask, test_mask, test_input_mask = split == 0, split == 2, split <= 1
        what = (f'{int(g["n_train_patients"])} train + {n_patients - int(g["n_train_patients"])} '
                f'validation patients')
    else:
        # train-only graph (step 4/07): hold out one omic of --test_frac of the train patients
        # (GRAPE: train_edge_mask in get_data)
        if args.mask_mode == 'omic':
            train_mask = get_omic_known_mask(edge_index[0, :n_edges], edge_omic, n_patients, args.test_frac)
        else:
            train_mask = get_known_mask(1 - args.test_frac, n_edges)
        test_mask, test_input_mask = ~train_mask, train_mask
        what = f'{n_patients} train patients (no validation patients in this graph)'

    train_edge_index, train_edge_attr = mask_edge(edge_index, edge_attr, both(train_mask), True)
    test_edge_index, test_edge_attr = mask_edge(edge_index, edge_attr, both(test_mask), True)
    test_input_edge_index, test_input_edge_attr = mask_edge(edge_index, edge_attr, both(test_input_mask), True)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                train_edge_index=train_edge_index, train_edge_attr=train_edge_attr,
                train_edge_mask=train_mask,
                train_labels=train_edge_attr[:int(train_edge_attr.shape[0] / 2), 0],
                test_edge_index=test_edge_index, test_edge_attr=test_edge_attr,
                test_edge_mask=test_mask,
                test_labels=test_edge_attr[:int(test_edge_attr.shape[0] / 2), 0],
                test_input_edge_index=test_input_edge_index, test_input_edge_attr=test_input_edge_attr,
                train_edge_omic=edge_omic[train_mask], test_edge_omic=edge_omic[test_mask],
                edge_attr_dim=train_edge_attr.shape[-1], n_patients=n_patients)

    print(f'graph: {what} + {x.shape[0] - n_patients} features, {n_edges} edges')
    print(f'training edges: {int(train_mask.sum())}; evaluation: input {int(test_input_mask.sum())}, '
          f'predicted (hidden) {int(test_mask.sum())} from '
          f'{len(torch.unique(edge_index[0, :n_edges][test_mask]))} patients')
    if eval_sets:
        print('evaluation sets (predicted edges): ' + ', '.join(f'{k} {int(v["mask"].sum())}' for k, v in eval_sets.items()))
    return data, eval_sets
# ===== END CHANGED =====


def main(argv=None):
    parser = argparse.ArgumentParser()
    # ---- GRAPE's arguments (train_mdi.py), same defaults
    parser.add_argument('--model_types', type=str, default='EGSAGE_EGSAGE_EGSAGE')
    parser.add_argument('--post_hiddens', type=str, default=None,) # default to be 1 hidden of node_dim
    parser.add_argument('--concat_states', action='store_true', default=False)
    parser.add_argument('--norm_embs', type=str, default=None,) # default to be all true
    parser.add_argument('--aggr', type=str, default='mean',)
    parser.add_argument('--node_dim', type=int, default=64)
    parser.add_argument('--edge_dim', type=int, default=64)
    parser.add_argument('--edge_mode', type=int, default=1)  # 0: use it as weight; 1: as input to mlp
    parser.add_argument('--gnn_activation', type=str, default='relu')
    parser.add_argument('--impute_hiddens', type=str, default='64')
    parser.add_argument('--impute_activation', type=str, default='relu')
    parser.add_argument('--epochs', type=int, default=20000)
    parser.add_argument('--opt', type=str, default='adam')
    parser.add_argument('--opt_scheduler', type=str, default='none')
    parser.add_argument('--opt_restart', type=int, default=0)
    parser.add_argument('--opt_decay_step', type=int, default=1000)
    parser.add_argument('--opt_decay_rate', type=float, default=0.9)
    parser.add_argument('--dropout', type=float, default=0.)
    parser.add_argument('--weight_decay', type=float, default=0.)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--known', type=float, default=0.7) # 1 - edge dropout rate (only --mask_mode random)
    parser.add_argument('--auto_known', action='store_true', default=False)
    # ===== CHANGED (microbiome-workshop): loss_mode default 2 (GRAPE: 0) =====
    # 2 = ours: MSE on the hidden edges, separately per omic, then the average (balanced);
    # 1 = loss only on the edges hidden by the mask of the epoch (the omic to predict);
    # 0 = GRAPE's default, loss on all train edges, including the ones the model sees.
    parser.add_argument('--loss_mode', type=int, default=2)
    # ===== END CHANGED =====
    parser.add_argument('--valid', type=float, default=0.) # valid-set ratio
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log_dir', type=str, default='0')
    parser.add_argument('--save_model', action='store_true', default=False)
    parser.add_argument('--save_prediction', action='store_true', default=False)
    parser.add_argument('--transfer_dir', type=str, default=None)
    parser.add_argument('--transfer_extra', type=str, default='')
    parser.add_argument('--mode', type=str, default='train') # debug
    # ===== CHANGED (microbiome-workshop): our arguments (instead of GRAPE's uci/mc subparsers) =====
    parser.add_argument('--graph', type=str, default=DEFAULT_GRAPH)   # graph_train_val.npz of step 4/08
    parser.add_argument('--mask_mode', type=str, default='omic', choices=['omic', 'random'])
    parser.add_argument('--hide_frac', type=float, default=0.3)   # mask of every epoch: share of train
                                                                  # patients with one omic hidden
    parser.add_argument('--test_frac', type=float, default=0.15)  # only with the train-only graph (4/07):
                                                                  # held-out share of patients / edges
    parser.add_argument('--print_every', type=int, default=100)
    parser.add_argument('--eval_every', type=int, default=1)      # evaluate every n epochs (GRAPE: every
                                                                  # epoch); the last epoch always
    parser.add_argument('--early_stop', type=int, default=0)      # patience, in evaluations, on the inner
                                                                  # set of a fold graph; 0 = off (GRAPE)
    parser.add_argument('--out_dir', type=str, default=None)      # results folder (default: GRAPE's
                                                                  # ./omics/test/train/<log_dir>/)
    # ===== END CHANGED =====
    args = parser.parse_args(argv)
    # ===== CHANGED (microbiome-workshop): names used by GRAPE for the results folder =====
    args.domain, args.data = 'omics', 'train'
    # ===== END CHANGED =====
    print(args)

    # select device
    if torch.cuda.is_available():
        cuda = auto_select_gpu()
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda)
        print('Using GPU {}'.format(os.environ['CUDA_VISIBLE_DEVICES']))
        device = torch.device('cuda:{}'.format(cuda))
    else:
        print('Using CPU')
        device = torch.device('cpu')

    seed = args.seed
    np.random.seed(seed)
    torch.manual_seed(seed)

    # ===== CHANGED (microbiome-workshop): eval_sets (fold graphs), --out_dir =====
    data, eval_sets = load_data(args)

    log_path = './{}/test/{}/{}/'.format(args.domain,args.data,args.log_dir)
    if args.out_dir:
        log_path = osp.join(args.out_dir, '')
    os.makedirs(log_path)
    # ===== END CHANGED =====

    cmd_input = 'python ' + ' '.join(sys.argv) + '\n'
    with open(osp.join(log_path, 'cmd_input.txt'), 'a') as f:
        f.write(cmd_input)

    # ===== CHANGED (microbiome-workshop): save which edges were held out, to match the
    # predictions in result.pkl (final_pred_test, label_test) to patients and features =====
    n_test = int(data.test_edge_index.shape[1] / 2)
    np.savez(osp.join(log_path, 'heldout_edges.npz'),
             edge_index=data.test_edge_index[:, :n_test].numpy(),   # [2 x n]: patient, feature node
             omic=data.test_edge_omic.numpy(), value=data.test_labels.numpy())
    # ===== END CHANGED =====

    train_gnn_mdi(data, args, log_path, device, eval_sets=eval_sets)
    return log_path


if __name__ == '__main__':
    main()
