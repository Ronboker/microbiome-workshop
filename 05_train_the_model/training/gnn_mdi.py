import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
import pickle

from models.gnn_model import get_gnn
from models.prediction_model import MLPNet
from utils.plot_utils import plot_curve, plot_sample
from utils.utils import build_optimizer, objectview, get_known_mask, mask_edge
# ===== CHANGED (microbiome-workshop): import our whole-omic mask (utils/utils.py) =====
from utils.utils import get_omic_known_mask
# ===== END CHANGED =====

# ===== CHANGED (microbiome-workshop): eval_sets (CV fold graphs, built in train_omics.py) =====
# eval_sets: {name: dict(input_edge_index, input_edge_attr, target_edge_index [2 x n, patient ->
# feature], target_labels, target_omic)}: sp_hidden / mtb_hidden / mixed on the fold's validation
# patients, inner_sp_hidden / inner_mtb_hidden on the inner (early-stopping) patients.
def train_gnn_mdi(data, args, log_path, device=torch.device('cpu'), eval_sets=None):
# ===== END CHANGED =====
    model = get_gnn(data, args).to(device)
    if args.impute_hiddens == '':
        impute_hiddens = []
    else:
        impute_hiddens = list(map(int,args.impute_hiddens.split('_')))
    if args.concat_states:
        input_dim = args.node_dim * len(model.convs) * 2
    else:
        input_dim = args.node_dim * 2
    if hasattr(args,'ce_loss') and args.ce_loss:
        output_dim = len(data.class_values)
    else:
        output_dim = 1
    impute_model = MLPNet(input_dim, output_dim,
                            hidden_layer_sizes=impute_hiddens,
                            hidden_activation=args.impute_activation,
                            dropout=args.dropout).to(device)
    if args.transfer_dir: # this ensures the valid mask is consistant
        load_path = './{}/test/{}/{}/'.format(args.domain,args.data,args.transfer_dir)
        print("loading fron {} with {}".format(load_path,args.transfer_extra))
        model = torch.load(load_path+'model'+args.transfer_extra+'.pt',map_location=device)
        impute_model = torch.load(load_path+'impute_model'+args.transfer_extra+'.pt',map_location=device)

    trainable_parameters = list(model.parameters()) \
                           + list(impute_model.parameters())
    print("total trainable_parameters: ",len(trainable_parameters))
    # build optimizer
    scheduler, opt = build_optimizer(args, trainable_parameters)

    # train
    Train_loss = []
    Test_rmse = []
    Test_l1 = []
    Lr = []

    x = data.x.clone().detach().to(device)
    if hasattr(args,'split_sample') and args.split_sample > 0.:
        if args.split_train:
            all_train_edge_index = data.lower_train_edge_index.clone().detach().to(device)
            all_train_edge_attr = data.lower_train_edge_attr.clone().detach().to(device)
            all_train_labels = data.lower_train_labels.clone().detach().to(device)
        else:
            all_train_edge_index = data.train_edge_index.clone().detach().to(device)
            all_train_edge_attr = data.train_edge_attr.clone().detach().to(device)
            all_train_labels = data.train_labels.clone().detach().to(device)
        if args.split_test:
            test_input_edge_index = data.higher_train_edge_index.clone().detach().to(device)
            test_input_edge_attr = data.higher_train_edge_attr.clone().detach().to(device)
        else:
            test_input_edge_index = data.train_edge_index.clone().detach().to(device)
            test_input_edge_attr = data.train_edge_attr.clone().detach().to(device)
        test_edge_index = data.higher_test_edge_index.clone().detach().to(device)
        test_edge_attr = data.higher_test_edge_attr.clone().detach().to(device)
        test_labels = data.higher_test_labels.clone().detach().to(device)
    else:
        all_train_edge_index = data.train_edge_index.clone().detach().to(device)
        all_train_edge_attr = data.train_edge_attr.clone().detach().to(device)
        all_train_labels = data.train_labels.clone().detach().to(device)
        test_input_edge_index = all_train_edge_index
        test_input_edge_attr = all_train_edge_attr
        # ===== CHANGED (microbiome-workshop): input for the evaluation =====
        # In GRAPE the rows to complete are already in the train graph. Our validation patients
        # are not (the model never sees them while it trains), so to evaluate we give the model
        # the train edges PLUS the visible omic of the validation patients
        # (data.test_input_edge_index, built in train_omics.py).
        if hasattr(data, 'test_input_edge_index'):
            test_input_edge_index = data.test_input_edge_index.clone().detach().to(device)
            test_input_edge_attr = data.test_input_edge_attr.clone().detach().to(device)
        # ===== END CHANGED =====
        test_edge_index = data.test_edge_index.clone().detach().to(device)
        test_edge_attr = data.test_edge_attr.clone().detach().to(device)
        test_labels = data.test_labels.clone().detach().to(device)
    # ===== CHANGED (microbiome-workshop): what the whole-omic mask needs =====
    # train_edge_omic[k] is the omic (0 species / 1 metabolite) of train edge k (first half of
    # train_edge_index). GRAPE's extra validation split (--valid) would cut the train edges
    # without cutting train_edge_omic, so it is not supported with the omic mask.
    # The balanced loss (--loss_mode 2) needs train_edge_omic too.
    if args.mask_mode == 'omic' or args.loss_mode == 2:
        assert args.valid == 0., '--valid is not supported with --mask_mode omic / --loss_mode 2'
        train_edge_omic = data.train_edge_omic.clone().detach().to(device)
        n_patients = data.n_patients
    test_edge_omic = data.test_edge_omic.clone().detach().to(device)    # for the per-omic printout
    # ===== END CHANGED =====
    if hasattr(data,'class_values'):
        class_values = data.class_values.clone().detach().to(device)
    if args.valid > 0.:
        valid_mask = get_known_mask(args.valid, int(all_train_edge_attr.shape[0] / 2)).to(device)
        print("valid mask sum: ",torch.sum(valid_mask))
        train_labels = all_train_labels[~valid_mask]
        valid_labels = all_train_labels[valid_mask]
        double_valid_mask = torch.cat((valid_mask, valid_mask), dim=0)
        valid_edge_index, valid_edge_attr = mask_edge(all_train_edge_index, all_train_edge_attr, double_valid_mask, True)
        train_edge_index, train_edge_attr = mask_edge(all_train_edge_index, all_train_edge_attr, ~double_valid_mask, True)
        print("train edge num is {}, valid edge num is {}, test edge num is input {} output {}"\
                .format(
                train_edge_attr.shape[0], valid_edge_attr.shape[0],
                test_input_edge_attr.shape[0], test_edge_attr.shape[0]))
        Valid_rmse = []
        Valid_l1 = []
        best_valid_rmse = np.inf
        best_valid_rmse_epoch = 0
        best_valid_l1 = np.inf
        best_valid_l1_epoch = 0
    else:
        train_edge_index, train_edge_attr, train_labels =\
             all_train_edge_index, all_train_edge_attr, all_train_labels
        print("train edge num is {}, test edge num is input {}, output {}"\
                .format(
                train_edge_attr.shape[0],
                test_input_edge_attr.shape[0], test_edge_attr.shape[0]))
    if args.auto_known:
        args.known = float(all_train_labels.shape[0])/float(all_train_labels.shape[0]+test_labels.shape[0])
        print("auto calculating known is {}/{} = {:.3g}".format(all_train_labels.shape[0],all_train_labels.shape[0]+test_labels.shape[0],args.known))
    obj = dict()
    obj['args'] = args
    obj['outputs'] = dict()
    # ===== CHANGED (microbiome-workshop): evaluation every --eval_every epochs, early stopping =====
    # Early stopping (--early_stop = patience, in evaluations): on the INNER patients of a fold
    # graph, never on the validation patients that are reported. Criterion: balanced MSE = the
    # mean of the MSE with species hidden and the MSE with metabolites hidden (as --loss_mode 2).
    # The weights of the best evaluation are kept and restored after the loop.
    eval_every = max(1, getattr(args, 'eval_every', 1))
    patience = getattr(args, 'early_stop', 0)
    if eval_sets:
        eval_sets = {k: {kk: vv.to(device) for kk, vv in v.items() if kk != 'mask'} for k, v in eval_sets.items()}
    use_early_stop = patience > 0 and bool(eval_sets) and 'inner_sp_hidden' in eval_sets
    if patience > 0 and not use_early_stop:
        print('--early_stop ignored: this graph has no inner set (only the CV fold graphs of step 4/09)')

    def predict(s):
        x_embd = model(x, s['input_edge_attr'], s['input_edge_index'])
        return impute_model([x_embd[s['target_edge_index'][0]], x_embd[s['target_edge_index'][1]]])[:, 0]

    def inner_balanced_mse():
        return float(np.mean([F.mse_loss(predict(eval_sets[k]), eval_sets[k]['target_labels']).item()
                              for k in ('inner_sp_hidden', 'inner_mtb_hidden')]))

    Eval_epochs, Inner_mse = [], []
    best_inner, best_epoch, best_state, bad_checks, stopped_early = np.inf, -1, None, 0, False
    t_start = time.time()
    # ===== END CHANGED =====
    for epoch in range(args.epochs):
        model.train()
        impute_model.train()
        # ===== CHANGED (microbiome-workshop): THE MASK OF EVERY EPOCH =====
        # GRAPE original (--mask_mode random): hide a random (1 - known) of the train edges.
        # Ours (--mask_mode omic, default): hide a whole omic for a random hide_frac of the
        # patients. Drawn again every epoch, so every epoch hides different patients/omics.
        if args.mask_mode == 'omic':
            n_train_edges = int(train_edge_attr.shape[0] / 2)
            known_mask = get_omic_known_mask(train_edge_index[0, :n_train_edges], train_edge_omic,
                                             n_patients, args.hide_frac).to(device)
        else:
            known_mask = get_known_mask(args.known, int(train_edge_attr.shape[0] / 2)).to(device)
        # ===== END CHANGED =====
        double_known_mask = torch.cat((known_mask, known_mask), dim=0)
        known_edge_index, known_edge_attr = mask_edge(train_edge_index, train_edge_attr, double_known_mask, True)

        opt.zero_grad()
        x_embd = model(x, known_edge_attr, known_edge_index)
        pred = impute_model([x_embd[train_edge_index[0]], x_embd[train_edge_index[1]]])
        if hasattr(args,'ce_loss') and args.ce_loss:
            pred_train = pred[:int(train_edge_attr.shape[0] / 2)]
        else:
            pred_train = pred[:int(train_edge_attr.shape[0] / 2),0]
        if args.loss_mode == 1:
            pred_train[known_mask] = train_labels[known_mask]
        label_train = train_labels

        if hasattr(args,'ce_loss') and args.ce_loss:
            loss = F.cross_entropy(pred_train,train_labels)
        # ===== CHANGED (microbiome-workshop): BALANCED LOSS, --loss_mode 2 (our default) =====
        # MSE only on the hidden edges, computed SEPARATELY for the species edges and for the
        # metabolite edges, then the average of the two. So each omic weighs the same in the
        # loss, even though there are more species edges than metabolite edges (otherwise the
        # omic with more values would dominate). Unlike loss_mode 1, this is a true mean over
        # the hidden edges, so its scale is that of an MSE in z units (~1 = predicting the mean).
        elif args.loss_mode == 2:
            hidden = ~known_mask
            per_omic = [F.mse_loss(pred_train[hidden & (train_edge_omic == o)],
                                   label_train[hidden & (train_edge_omic == o)])
                        for o in (0, 1) if (hidden & (train_edge_omic == o)).any()]
            loss = torch.stack(per_omic).mean()
        # ===== END CHANGED =====
        else:
            loss = F.mse_loss(pred_train, label_train)
        loss.backward()
        opt.step()
        train_loss = loss.item()
        if scheduler is not None:
            scheduler.step(epoch)
        for param_group in opt.param_groups:
            Lr.append(param_group['lr'])
        # ===== CHANGED (microbiome-workshop): train loss every epoch, evaluation every eval_every =====
        Train_loss.append(train_loss)
        if epoch % eval_every != 0 and epoch != args.epochs - 1:
            continue
        Eval_epochs.append(epoch)
        # ===== END CHANGED =====

        model.eval()
        impute_model.eval()
        with torch.no_grad():
            if args.valid > 0.:
                x_embd = model(x, train_edge_attr, train_edge_index)
                pred = impute_model([x_embd[valid_edge_index[0], :], x_embd[valid_edge_index[1], :]])
                if hasattr(args,'ce_loss') and args.ce_loss:
                    pred_valid = class_values[pred[:int(valid_edge_attr.shape[0] / 2)].max(1)[1]]
                    label_valid = class_values[valid_labels]
                elif hasattr(args,'norm_label') and args.norm_label:
                    pred_valid = pred[:int(valid_edge_attr.shape[0] / 2),0]
                    pred_valid = pred_valid * max(class_values)
                    label_valid = valid_labels
                    label_valid = label_valid * max(class_values)
                else:
                    pred_valid = pred[:int(valid_edge_attr.shape[0] / 2),0]
                    label_valid = valid_labels
                mse = F.mse_loss(pred_valid, label_valid)
                valid_rmse = np.sqrt(mse.item())
                l1 = F.l1_loss(pred_valid, label_valid)
                valid_l1 = l1.item()
                if valid_l1 < best_valid_l1:
                    best_valid_l1 = valid_l1
                    best_valid_l1_epoch = epoch
                    if args.save_model:
                        torch.save(model, log_path + 'model_best_valid_l1.pt')
                        torch.save(impute_model, log_path + 'impute_model_best_valid_l1.pt')
                if valid_rmse < best_valid_rmse:
                    best_valid_rmse = valid_rmse
                    best_valid_rmse_epoch = epoch
                    if args.save_model:
                        torch.save(model, log_path + 'model_best_valid_rmse.pt')
                        torch.save(impute_model, log_path + 'impute_model_best_valid_rmse.pt')
                Valid_rmse.append(valid_rmse)
                Valid_l1.append(valid_l1)

            x_embd = model(x, test_input_edge_attr, test_input_edge_index)
            pred = impute_model([x_embd[test_edge_index[0], :], x_embd[test_edge_index[1], :]])
            if hasattr(args,'ce_loss') and args.ce_loss:
                pred_test = class_values[pred[:int(test_edge_attr.shape[0] / 2)].max(1)[1]]
                label_test = class_values[test_labels]
            elif hasattr(args,'norm_label') and args.norm_label:
                pred_test = pred[:int(test_edge_attr.shape[0] / 2),0]
                pred_test = pred_test * max(class_values)
                label_test = test_labels
                label_test = label_test * max(class_values)
            else:
                pred_test = pred[:int(test_edge_attr.shape[0] / 2),0]
                label_test = test_labels
            mse = F.mse_loss(pred_test, label_test)
            test_rmse = np.sqrt(mse.item())
            l1 = F.l1_loss(pred_test, label_test)
            test_l1 = l1.item()
            if args.save_prediction:
                if epoch == best_valid_rmse_epoch:
                    obj['outputs']['best_valid_rmse_pred_test'] = pred_test.detach().cpu().numpy()
                if epoch == best_valid_l1_epoch:
                    obj['outputs']['best_valid_l1_pred_test'] = pred_test.detach().cpu().numpy()

            if args.mode == 'debug':
                torch.save(model, log_path + 'model_{}.pt'.format(epoch))
                torch.save(impute_model, log_path + 'impute_model_{}.pt'.format(epoch))
            Test_rmse.append(test_rmse)
            Test_l1.append(test_l1)
            # ===== CHANGED (microbiome-workshop): early stopping, balanced MSE on the inner set =====
            if use_early_stop:
                inner = inner_balanced_mse()
                Inner_mse.append(inner)
                if inner < best_inner:
                    best_inner, best_epoch, bad_checks = inner, epoch, 0
                    best_state = (copy.deepcopy(model.state_dict()), copy.deepcopy(impute_model.state_dict()))
                else:
                    bad_checks += 1
            # ===== END CHANGED =====
            # ===== CHANGED (microbiome-workshop): print every args.print_every epochs (the
            # original printed every epoch: 20000 x 4 lines is too much for Colab), and name the
            # errors RMSE and MAE (GRAPE printed "rmse" and "l1"; l1 = MAE) =====
            if epoch % args.print_every == 0 or epoch == args.epochs - 1:
                print('epoch: ', epoch)
                print('loss: ', train_loss)
                if args.valid > 0.:
                    print('valid RMSE: ', valid_rmse)
                    print('valid MAE: ', valid_l1)
                print('test RMSE: ', test_rmse)
                print('test MAE: ', test_l1)
                # also per omic: RMSE on the hidden species / hidden metabolites
                per = ['{} {:.4f}'.format(name, torch.sqrt(F.mse_loss(pred_test[test_edge_omic == o],
                                                                     label_test[test_edge_omic == o])).item())
                       for o, name in ((0, 'species'), (1, 'metabolites')) if (test_edge_omic == o).any()]
                print('test RMSE per omic: ', ', '.join(per))
                if use_early_stop:
                    print('inner MSE (early stopping): {:.4f}, best {:.4f} at epoch {}'.format(inner, best_inner, best_epoch))
            # ===== END CHANGED =====
            # ===== CHANGED (microbiome-workshop): stop when the inner set stopped improving =====
            if use_early_stop and bad_checks >= patience:
                stopped_early = True
                print('early stopping at epoch {}: no improvement on the inner set for {} evaluations '
                      '(best epoch {})'.format(epoch, patience, best_epoch))
                break
            # ===== END CHANGED =====

    # ===== CHANGED (microbiome-workshop): restore the best weights, final evaluation =====
    train_seconds = time.time() - t_start
    epochs_run = epoch + 1
    if best_state is not None:
        model.load_state_dict(best_state[0])
        impute_model.load_state_dict(best_state[1])
        print('restored the weights of epoch {} (best inner MSE {:.4f})'.format(best_epoch, best_inner))
    if eval_sets:
        model.eval()
        impute_model.eval()
        arrays, metrics = {}, {}
        with torch.no_grad():
            for name, s in eval_sets.items():
                pred, lab, om = predict(s), s['target_labels'], s['target_omic']
                arrays.update({name + '_patient': s['target_edge_index'][0], name + '_feature': s['target_edge_index'][1],
                               name + '_true': lab, name + '_pred': pred, name + '_omic': om})
                for o, oname in ((0, 'species'), (1, 'metabolites')):
                    m = om == o
                    if m.any():
                        metrics['{}_{}_mae'.format(name, oname)] = F.l1_loss(pred[m], lab[m]).item()
                        metrics['{}_{}_rmse'.format(name, oname)] = torch.sqrt(F.mse_loss(pred[m], lab[m])).item()
            if use_early_stop:          # with the restored weights: must equal best_inner
                metrics['inner_balanced_mse'] = inner_balanced_mse()
            pred_test = predict(eval_sets['mixed'])      # result.pkl: predictions of the restored model
        np.savez_compressed(log_path + 'predictions.npz', **{k: v.cpu().numpy() for k, v in arrays.items()})
        summary = dict(graph=getattr(args, 'graph', None), seed=args.seed, hide_frac=getattr(args, 'hide_frac', None),
                       epochs=args.epochs, epochs_run=epochs_run, eval_every=eval_every, early_stop=patience,
                       stopped_early=stopped_early, best_epoch=int(best_epoch) if use_early_stop else epochs_run - 1,
                       best_inner_mse=float(best_inner) if use_early_stop else None,
                       train_seconds=train_seconds, sec_per_epoch=train_seconds / epochs_run,
                       # per omic, then the mean of the two omics (species hidden / metabolites hidden)
                       balanced_mae=float(np.mean([metrics['sp_hidden_species_mae'], metrics['mtb_hidden_metabolites_mae']])),
                       balanced_rmse=float(np.mean([metrics['sp_hidden_species_rmse'], metrics['mtb_hidden_metabolites_rmse']])),
                       metrics=metrics)
        with open(log_path + 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        print('final (validation): balanced MAE {:.4f} (species hidden {:.4f}, metabolites hidden {:.4f}), '
              'balanced RMSE {:.4f}; {} epochs in {:.1f} min'.format(
                  summary['balanced_mae'], metrics['sp_hidden_species_mae'], metrics['mtb_hidden_metabolites_mae'],
                  summary['balanced_rmse'], epochs_run, train_seconds / 60))
    # ===== END CHANGED =====

    pred_train = pred_train.detach().cpu().numpy()
    label_train = label_train.detach().cpu().numpy()
    pred_test = pred_test.detach().cpu().numpy()
    label_test = label_test.detach().cpu().numpy()

    obj['curves'] = dict()
    obj['curves']['train_loss'] = Train_loss
    if args.valid > 0.:
        obj['curves']['valid_rmse'] = Valid_rmse
        obj['curves']['valid_l1'] = Valid_l1
    obj['curves']['test_rmse'] = Test_rmse
    obj['curves']['test_l1'] = Test_l1
    # ===== CHANGED (microbiome-workshop): the evaluated epochs, the inner (early-stopping) curve =====
    if Inner_mse:
        obj['curves']['inner_mse'] = Inner_mse
    obj['eval_epochs'] = Eval_epochs
    # ===== END CHANGED =====
    obj['lr'] = Lr

    obj['outputs']['final_pred_train'] = pred_train
    obj['outputs']['label_train'] = label_train
    obj['outputs']['final_pred_test'] = pred_test
    obj['outputs']['label_test'] = label_test
    pickle.dump(obj, open(log_path + 'result.pkl', "wb"))

    if args.save_model:
        torch.save(model, log_path + 'model.pt')
        torch.save(impute_model, log_path + 'impute_model.pt')

    # obj = objectview(obj)
    plot_curve(obj['curves'], log_path+'curves.png',keys=None, 
                clip=True, label_min=True, label_end=True)
    plot_curve(obj, log_path+'lr.png',keys=['lr'], 
                clip=False, label_min=False, label_end=False)
    plot_sample(obj['outputs'], log_path+'outputs.png', 
                groups=[['final_pred_train','label_train'],
                        ['final_pred_test','label_test']
                        ], 
                num_points=20)
    if args.save_prediction and args.valid > 0.:
        plot_sample(obj['outputs'], log_path+'outputs_best_valid.png', 
                    groups=[['best_valid_rmse_pred_test','label_test'],
                            ['best_valid_l1_pred_test','label_test']
                            ], 
                    num_points=20)
    if args.valid > 0.:
        print("best valid rmse is {:.3g} at epoch {}".format(best_valid_rmse,best_valid_rmse_epoch))
        print("best valid l1 is {:.3g} at epoch {}".format(best_valid_l1,best_valid_l1_epoch))
