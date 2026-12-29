"""Train GRAPE on our train graph (step 4/07), with the whole-omic mask.

This file replaces GRAPE's train_mdi.py: the arguments and the run are the same, but the data
comes from our graph_train.npz instead of a UCI table (GRAPE's uci/uci_data.py, get_data).
Everything that is ours, not GRAPE's, is marked with "CHANGED (microbiome-workshop)"
(here, in utils/utils.py, training/gnn_mdi.py, models/egsage.py and models/gnn_model.py).

In Colab (Runtime > Change runtime type > GPU):
    !git clone https://github.com/Ronboker/microbiome-workshop.git
    %cd microbiome-workshop/05_train_the_model
    !pip install torch_geometric
    !python train_omics.py --epochs 200 --log_dir test_run       # a quick check first
    !python train_omics.py --log_dir run1                         # the full run (20000 epochs)
If the import fails with "module 'torch.jit' has no attribute 'script'", the PyTorch in Colab
is newer than torch_geometric supports: install a matching pair, e.g.
    !pip install torch==2.8.0 torch_geometric        (tested: torch 2.8.0 + torch_geometric 2.8.1)
Results go to omics/test/train/<log_dir>/ (a new --log_dir for every run: GRAPE refuses to
overwrite an existing one): result.pkl (curves and predictions), curves.png, cmd_input.txt,
and our heldout_edges.npz.

Two masks, as in GRAPE (both whole-omic with --mask_mode omic, both random with
--mask_mode random, GRAPE's original):
1. Fixed held-out edges, made once here (GRAPE: train_edge_mask in get_data).
   --test_frac of the patients get one omic hidden for the whole run. The model never sees
   these edges; GRAPE reports its error on them every epoch as "test rmse" / "test l1".
   NOTE: this "test" is GRAPE's name. These are train patients, not our test split (step 5),
   and not our validation split either: it only shows whether the model learns to fill a
   missing omic.
2. The mask of every epoch (GRAPE: known_mask in training/gnn_mdi.py). Among the remaining
   edges, --hide_frac of the patients get one omic hidden, drawn again every epoch. With
   --loss_mode 1 (our default) the loss is only on these hidden edges.

Reading the printout: with --loss_mode 1 GRAPE sets the error of the visible edges to 0 but
still averages over ALL train edges, so "loss" is much smaller than "test rmse" squared and
jumps from epoch to epoch (a different set of patients is hidden every time). Follow
"test rmse" / "test l1" (the fixed held-out omics) to see whether the model improves.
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
DEFAULT_GRAPH = osp.join(HERE, '..', '04_data_processing_kegg', '07_grape_graph_train', 'output',
                         'graph_train.npz')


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

    # fixed held-out edges (GRAPE: train_edge_mask), with the seed fixed as in GRAPE
    torch.manual_seed(args.seed)
    if args.mask_mode == 'omic':
        train_edge_mask = get_omic_known_mask(edge_index[0, :n_edges], edge_omic, n_patients,
                                              args.test_frac)
    else:
        train_edge_mask = get_known_mask(1 - args.test_frac, n_edges)
    double_train_edge_mask = torch.cat((train_edge_mask, train_edge_mask), dim=0)

    train_edge_index, train_edge_attr = mask_edge(edge_index, edge_attr, double_train_edge_mask, True)
    test_edge_index, test_edge_attr = mask_edge(edge_index, edge_attr, ~double_train_edge_mask, True)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                train_edge_index=train_edge_index, train_edge_attr=train_edge_attr,
                train_edge_mask=train_edge_mask,
                train_labels=train_edge_attr[:int(train_edge_attr.shape[0] / 2), 0],
                test_edge_index=test_edge_index, test_edge_attr=test_edge_attr,
                test_edge_mask=~train_edge_mask,
                test_labels=test_edge_attr[:int(test_edge_attr.shape[0] / 2), 0],
                train_edge_omic=edge_omic[train_edge_mask], test_edge_omic=edge_omic[~train_edge_mask],
                edge_attr_dim=train_edge_attr.shape[-1], n_patients=n_patients)

    held_patients = torch.unique(edge_index[0, :n_edges][~train_edge_mask])
    print(f'graph: {n_patients} patients + {x.shape[0] - n_patients} features, {n_edges} edges')
    print(f'held-out ("test") edges: {int((~train_edge_mask).sum())} of {n_edges}, '
          f'from {len(held_patients)} patients')
    return data
# ===== END CHANGED =====


def main():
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
    # ===== CHANGED (microbiome-workshop): loss_mode default 1 (GRAPE: 0) =====
    # 1 = loss only on the edges hidden by the mask of the epoch (the omic to predict);
    # 0 = GRAPE's default, loss on all train edges, including the ones the model sees.
    parser.add_argument('--loss_mode', type=int, default=1)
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
    parser.add_argument('--graph', type=str, default=DEFAULT_GRAPH)   # graph_train.npz of step 4/07
    parser.add_argument('--mask_mode', type=str, default='omic', choices=['omic', 'random'])
    parser.add_argument('--hide_frac', type=float, default=0.4)   # mask of every epoch: share of patients
                                                                  # with one omic hidden (real data: ~40%)
    parser.add_argument('--test_frac', type=float, default=0.15)  # fixed held-out: share of patients
                                                                  # (omic) or of edges (random)
    parser.add_argument('--print_every', type=int, default=100)
    # ===== END CHANGED =====
    args = parser.parse_args()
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

    data = load_data(args)

    log_path = './{}/test/{}/{}/'.format(args.domain,args.data,args.log_dir)
    os.makedirs(log_path)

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

    train_gnn_mdi(data, args, log_path, device)


if __name__ == '__main__':
    main()
