# -*- coding: utf-8 -*-

from __future__ import absolute_import
from __future__ import unicode_literals
from __future__ import division
from __future__ import print_function

import os, itertools, random, argparse, time, datetime
import numpy as np
import random
from sklearn.metrics import mean_squared_error, mean_absolute_error,r2_score,explained_variance_score
from math import sqrt

import scipy.sparse as sp
from scipy.stats.stats import pearsonr
from models import *
from HeatGNN import *
from data import *
import sys
from data import *
import torch

import shutil
import logging
import glob
import time
import pandas as pd

import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

print(torch.cuda.is_available(),torch.cuda.device_count())

from tensorboardX import SummaryWriter # type: ignore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s') # include timestamp

# Training settings
ap = argparse.ArgumentParser()
ap.add_argument('--dataset', type=str, default='japan', help="Dataset string")
ap.add_argument('--sim_mat', type=str, default='japan-adj', help="adjacency matrix filename (*-adj.txt)")
ap.add_argument('--n_layer', type=int, default=1, help="number of layers (default 1)") 
ap.add_argument('--n_hidden', type=int, default=20, help="rnn hidden states (could be set as any value)") 
ap.add_argument('--seed', type=int, default=0, help='random seed')
ap.add_argument('--epochs', type=int, default=1500, help='number of epochs to train')
ap.add_argument('--lr', type=float, default=1e-3, help='initial learning rate')
ap.add_argument('--weight_decay', type=float, default=5e-4, help='weight decay (L2 loss on parameters).')
ap.add_argument('--dropout', type=float, default=0.2, help='dropout rate usually 0.2-0.5.')
ap.add_argument('--batch', type=int, default=32, help="batch size")
ap.add_argument('--check_point', type=int, default=1, help="check point")
ap.add_argument('--shuffle', action='store_true', default=True, help="used shuffle in training set, default true")
ap.add_argument('--train', type=float, default=.6, help="Training ratio (0, 1)")
ap.add_argument('--val', type=float, default=.2, help="Validation ratio (0, 1)")
ap.add_argument('--test', type=float, default=.2, help="Testing ratio (0, 1)")
ap.add_argument('--model', default='cola_gnn', choices=['HeatGNN','MGNN','ATMGNN','TMGNN','cola_gnn_epi','epi_gnn','cola_gnn','CNNRNN_Res','LSTM','GRU','RNN','AR','ARMA','VAR','GAR','SelfAttnRNN','lstnet','stgcn'], help='')
ap.add_argument('--rnn_model', default='RNN', choices=['LSTM','RNN','GRU'], help='')
ap.add_argument('--mylog', action='store_false', default=False,  help='save tensorboad log')
ap.add_argument('--cuda', action='store_true', default=True,  help='')
ap.add_argument('--window', type=int, default=20, help='')
ap.add_argument('--horizon', type=int, default=1, help='leadtime default 1')
ap.add_argument('--save_dir', type=str,  default='save',help='dir path to save the final model')
ap.add_argument('--gpu', type=int, default=0,  help='choose gpu 0-10')
ap.add_argument('--lamda', type=float, default=0.01,  help='regularize params similarities of states')
ap.add_argument('--bi', action='store_true', default=False,  help='bidirectional default false')
ap.add_argument('--patience', type=int, default=200, help='patience default 200')
ap.add_argument('--k', type=int, default=10,  help='kernels')
ap.add_argument('--hidsp', type=int, default=15,  help='spatial dim')
ap.add_argument('--epilambda', type=float, default=1, help='the weights of epidemiological loss')
ap.add_argument('--graph-window', type=int, default=1,
                        help='Size of window for graphs in MPNN Attention or LSTM.')
ap.add_argument('--epi_sm', default='cosine',choices=['dot_product','cosine','gaussian','ratio'], help='epi similarity')
ap.add_argument('--n_hidden_mlp', type=int, default=64, help='hidden states of Multi-MLP')
ap.add_argument('--n_layers_mlp', type=int, default=3, help='layers of Multi-MLP')
ap.add_argument('--version', type=int, default=0, help='version of model')
ap.add_argument('--record', type=str, default="test", help='name of record file')
ap.add_argument('--lr_gamma', type=float, default=1, help='lr decay gamma')
ap.add_argument('--n_hidden_a', type=int, default=64, help='hidden states of attention')
ap.add_argument('--cnn_k', type=int, default=8, help='the number of CNN filters ')
ap.add_argument('--pool_p', type=int, default=1, help='pooling size')
ap.add_argument('--gnn_layer', type=int, default=2, help='the number of GCN layers')
ap.add_argument('--spatial_channel', type=int, default=16, help='the number of spatial channels')
ap.add_argument('--threshold', type=float, default=0, help='threshold for sparsify matrix')

args = ap.parse_args() 
print('--------Parameters--------')
print(args)
print('--------------------------')

os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)

error=0

if(args.record == ""):
    csv_file_path = args.model+'_results.csv'
else:
    csv_file_path =  args.model+'_results_' + args.record +'.csv'
if os.path.exists(csv_file_path):
    df = pd.read_csv(csv_file_path)
    exist = df[(df['model']==args.model+'_'+str(args.version)) & (df['dataset']==args.dataset) & (df['window']==args.window) & (df['horizon']==args.horizon) & (df['seed']==args.seed)].shape[0] > 0
    print('Already exists')
    if exist:
        print('Experiment exists')
        sys.exit("Exiting {}, {}, {}, {}, {}, {}".format(args.model, args.version, args.dataset, args.window, args.horizon, args.seed))
else:
    print('No existing file')

torch.autograd.set_detect_anomaly(True)

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
     torch.cuda.manual_seed(seed)
     torch.backends.cudnn.benchmark = False
     os.environ["PYTHONHASHSEED"] = str(seed)

setup_seed(args.seed)

args.cuda = torch.cuda.is_available() 
logger.info('cuda %s', args.cuda)

time_token = str(time.time()).split('.')[0] # tensorboard model
log_token = '%s.%s.w-%s.h-%s.s-%s-%s' % (args.model, args.dataset, args.window, args.horizon, args.seed, args.version)

if args.mylog:
    tensorboard_log_dir = 'tensorboard/%s' % (log_token)
    if not os.path.exists(tensorboard_log_dir):
        os.makedirs(tensorboard_log_dir)
    writer = SummaryWriter(tensorboard_log_dir)
    shutil.rmtree(tensorboard_log_dir)
    logger.info('tensorboard logging to %s', tensorboard_log_dir)

data_loader = DataBasicLoader(args)


if args.model == 'CNNRNN_Res':
    model = CNNRNN_Res(args, data_loader)  
elif args.model == 'RNN':
    model = RNN(args, data_loader)
elif args.model == 'LSTM':
    model = LSTM(args, data_loader)
elif args.model == 'GRU':
    model = GRU(args, data_loader)
elif args.model == 'AR':
    model = AR(args, data_loader)
elif args.model == 'ARMA':
    model = ARMA(args, data_loader)
elif args.model == 'VAR':
    model = VAR(args, data_loader)
elif args.model == 'GAR':
    model = GAR(args, data_loader)
elif args.model == 'SelfAttnRNN':
    model = SelfAttnRNN(args, data_loader)
elif args.model == 'lstnet':
    model = LSTNet(args, data_loader)      
elif args.model == 'stgcn':
    model = STGCN(args, data_loader, data_loader.m, 1, args.window, 1)   
elif args.model == 'cola_gnn':
    model = cola_gnn(args, data_loader)     
elif args.model == 'epi_gnn':
    model = EpiGNN(args, data_loader) 
elif args.model == 'cola_gnn_epi':
    model = cola_gnn_epi(args, data_loader)
elif args.model == 'TMGNN':
    model = TMGNN(args, data_loader)
elif args.model == 'ATMGNN':
    model = ATMGNN(args, data_loader)
elif args.model == 'MGNN':
    model = MGNN(args, data_loader)
elif args.model == "HeatGNN":
    model = HeatGNN(args, data_loader)
else: 
    raise LookupError('can not find the model')

folder_path = '%s/%s/' % (args.save_dir, args.record)
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

logger.info('model %s', model)
if args.cuda:
    model.cuda(args.gpu)
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=args.lr_gamma)

def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

params_dict = {}
for name, module in model.named_children():
    params_dict[name] = count_parameters(module)
for name, params in params_dict.items():
    print(f"{name}: {params} parameters")
pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"total parameters: {pytorch_total_params} parameters")

def evaluate(data_loader, data, tag='val'):
    model.eval()
    total = 0.
    n_samples = 0.
    total_loss = 0.
    y_true, y_pred = [], []
    batch_size = args.batch
    y_pred_mx = []
    y_true_mx = []
    if args.model == 'TMGNN' or args.model == 'ATMGNN' or args.model == 'MGNN':
        for inputs in data_loader.get_batches_2(data, batch_size,graph_window=args.graph_window):
            adj, X, Y = inputs[0], inputs[1], inputs[2]
            output  = model(adj,X)
            loss_train = F.l1_loss(output, Y)
            total_loss += loss_train.item()
            n_samples += (output.size(0) * data_loader.m)

            y_true_mx.append(Y.data.cpu())
            y_pred_mx.append(output.data.cpu())
    else:
        for inputs in data_loader.get_batches(data, batch_size, False):
            X, Y = inputs[0], inputs[1]
            index = inputs[2]
            if args.model == 'epi_gnn':
                output,_  = model(X, index)
            elif args.model == "cola_gnn_epi":
                output, _, _, _, _  = model(X)
            elif args.model == "HeatGNN":
                output, output_mlp = model(X,index)
            else:
                output,_  = model(X)
            
            loss_train = F.l1_loss(output, Y)
            total_loss += loss_train.item()
            n_samples += (output.size(0) * data_loader.m)

            y_true_mx.append(Y.data.cpu())
            y_pred_mx.append(output.data.cpu())

    y_pred_mx = torch.cat(y_pred_mx).reshape(-1, data_loader.m) # [n_samples, 47]
    y_true_mx = torch.cat(y_true_mx).reshape(-1, data_loader.m) # [n_samples, 47] # [n_samples, 47] 
    y_true_states = y_true_mx.numpy() * (data_loader.max - data_loader.min) * 1.0 + data_loader.min  
    y_pred_states = y_pred_mx.numpy() * (data_loader.max - data_loader.min) * 1.0 + data_loader.min  #(#n_samples, 47)
    rmse_states = np.mean(np.sqrt(mean_squared_error(y_true_states, y_pred_states, multioutput='raw_values'))) # mean of 47
    raw_mae = mean_absolute_error(y_true_states, y_pred_states, multioutput='raw_values')
    std_mae = np.std(raw_mae) # Standard deviation of MAEs for all states/places 
    pcc_tmp = []
    for k in range(data_loader.m):
        pcc_tmp.append(pearsonr(y_true_states[:,k],y_pred_states[:,k])[0])
    pcc_states = np.mean(np.array(pcc_tmp)) 
    r2_states = np.mean(r2_score(y_true_states, y_pred_states, multioutput='raw_values'))
    var_states = np.mean(explained_variance_score(y_true_states, y_pred_states, multioutput='raw_values'))

    # convert y_true & y_pred to real data
    y_true = np.reshape(y_true_states,(-1))
    y_pred = np.reshape(y_pred_states,(-1))
    rmse = sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    pcc = pearsonr(y_true,y_pred)[0]
    r2 = r2_score(y_true, y_pred,multioutput='uniform_average') #variance_weighted 
    var = explained_variance_score(y_true, y_pred, multioutput='uniform_average')
    peak_mae = peak_error(y_true_states.copy(), y_pred_states.copy(), data_loader.peak_thold)
    global y_true_t
    global y_pred_t
    y_true_t = y_true_states
    y_pred_t = y_pred_states
    return float(total_loss / n_samples), mae,std_mae, rmse, rmse_states, pcc, pcc_states, r2, r2_states, var, var_states, peak_mae

def train(data_loader, data):
    model.train()
    total_loss = 0.
    phyical_loss = 0.
    n_samples = 0.
    batch_size = args.batch
    shuffle = args.shuffle

    if args.model == 'TMGNN' or args.model == 'ATMGNN' or args.model == 'MGNN':
        for inputs in data_loader.get_batches_2(data, batch_size,graph_window=args.graph_window):
            adj, X, Y = inputs[0], inputs[1], inputs[2]
            # print(X.shape,Y.shape)
            
            optimizer.zero_grad()
            output  = model(adj,X)
            if Y.size(0) == 1:
                Y = Y.view(-1)

            loss_train = F.l1_loss(output, Y) # mse_loss

            total_loss += loss_train.item()
            loss_train.backward()
            optimizer.step()
            n_samples += (output.size(0) * data_loader.m)
    else:
        for inputs in data_loader.get_batches(data, batch_size, shuffle):
            X, Y = inputs[0], inputs[1]
            # print(X.shape,Y.shape)
            
            index = inputs[2]
            optimizer.zero_grad()
            
            if args.model == 'epi_gnn':
                output,_  = model(X, index)
            elif args.model == "cola_gnn_epi":
                output, EpiOutPut, _, _, _ = model(X)
            elif args.model == "HeatGNN":
                output, output_mlp = model(X, index)
            else:
                output,_  = model(X)

            # if Y.size(0) == 1:
            #     Y = Y.view(-1)

            if args.model == "cola_gnn_epi":
                criterion = nn.MSELoss(reduction='sum')
                loss_train = F.l1_loss(output, Y) + args.epilambda*criterion(EpiOutPut,Y)
            elif args.model == "HeatGNN":
                loss_data = F.l1_loss(output, Y)
                loss_physical = args.epilambda*physical_module_loss(output_mlp, Y)
                loss_train = loss_data + loss_physical
                phyical_loss += loss_physical.item()
            else:
                loss_train = F.l1_loss(output, Y)

            total_loss += loss_train.item()
            loss_train.backward()

            # 检查梯度
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any():
                        print(f"NaN detected in gradients of {name}")

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            n_samples += (output.size(0) * data_loader.m)

    return float(total_loss / n_samples), float(phyical_loss / n_samples)
 
bad_counter = 0
best_epoch = 0
best_val = 1e+20

try:
    print('begin training')
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    
    for epoch in range(1, args.epochs+1):
        epoch_start_time = time.time()
        train_loss,train_physical_loss = train(data_loader, data_loader.train)
        scheduler.step()
        val_loss, mae,std_mae, rmse, rmse_states, pcc, pcc_states, r2, r2_states, var, var_states, peak_mae = evaluate(data_loader, data_loader.val)
        print('Epoch {:3d}|time:{:5.2f}s|train_loss {:5.8f}|val_loss {:5.8f}|fitting_loss {:5.8f}|phyical_loss {:5.8f}'.format(epoch, (time.time() - epoch_start_time), train_loss, val_loss, train_loss-train_physical_loss, train_physical_loss))

        if args.mylog:
            writer.add_scalars('data/loss', {'train': train_loss}, epoch )
            writer.add_scalars('data/loss', {'val': val_loss}, epoch)
            writer.add_scalars('data/loss', {'fitting': train_loss-train_physical_loss}, epoch)
            writer.add_scalars('data/loss', {'physical': train_physical_loss}, epoch)
            writer.add_scalars('data/mae', {'val': mae}, epoch)
            writer.add_scalars('data/rmse', {'val': rmse_states}, epoch)
            writer.add_scalars('data/rmse_states', {'val': rmse_states}, epoch)
            writer.add_scalars('data/pcc', {'val': pcc}, epoch)
            writer.add_scalars('data/pcc_states', {'val': pcc_states}, epoch)
            writer.add_scalars('data/R2', {'val': r2}, epoch)
            writer.add_scalars('data/R2_states', {'val': r2_states}, epoch)
            writer.add_scalars('data/var', {'val': var}, epoch)
            writer.add_scalars('data/var_states', {'val': var_states}, epoch)
            writer.add_scalars('data/peak_mae', {'val': peak_mae}, epoch)
            
        # Save the model if the validation loss is the best we've seen so far.
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            bad_counter = 0
            model_path = folder_path + '%s.pt' % (log_token)
            with open(model_path, 'wb') as f:
                torch.save(model.state_dict(), f)
            print('Best validation epoch:',epoch, time.ctime())
            test_loss, mae,std_mae, rmse, rmse_states, pcc, pcc_states, r2, r2_states, var, var_states, peak_mae = evaluate(data_loader, data_loader.test,tag='test')
            print('TEST MAE {:5.4f} std {:5.4f} RMSE {:5.4f} RMSEs {:5.4f} PCC {:5.4f} PCCs {:5.4f} R2 {:5.4f} R2s {:5.4f} Var {:5.4f} Vars {:5.4f} Peak {:5.4f}'.format( mae, std_mae, rmse, rmse_states, pcc, pcc_states,r2, r2_states, var, var_states, peak_mae))
        else:
            bad_counter += 1

        if bad_counter == args.patience:
            break
except KeyboardInterrupt:
    print('-' * 89)
    print('Exiting from training early, epoch',epoch)
except Exception as e:
    print('-' * 89)
    print('Exiting, Error:',e)
    print('',e)
    error = 1

torch.cuda.empty_cache()

print(torch.cuda.is_available(),torch.cuda.device_count())


# Load the best saved model.
model_path = folder_path + '%s.pt' % (log_token)
with open(model_path, 'rb') as f:
    model.load_state_dict(torch.load(f))
test_loss, mae,std_mae, rmse, rmse_states, pcc, pcc_states, r2, r2_states, var, var_states, peak_mae = evaluate(data_loader, data_loader.test,tag='test')
print('Final evaluation')
print('TEST MAE {:5.4f} std {:5.4f} RMSE {:5.4f} PCC {:5.4f} R2 {:5.4f} Var {:5.4f} Peak {:5.4f}'.format( mae, std_mae, rmse, pcc,r2, var, peak_mae))

import csv

# Write variables to CSV

file_exists = os.path.isfile(csv_file_path)
with open(csv_file_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    # Write header if file is empty or does not exist
    if not file_exists:
        writer.writerow(['model', 'dataset', 'window', 'horizon', 'seed', 'mae', 'std_mae', 'rmse', 'rmse_states', 'pcc', 'pcc_states', 'r2', 'r2_states', 'var', 'var_states', 'peak_mae','parameters','error'])
    writer.writerow([args.model+'_'+str(args.version), args.dataset, args.window, args.horizon, args.seed, mae, std_mae, rmse, rmse_states, pcc, pcc_states, r2, r2_states, var, var_states, peak_mae,str(args),error])
           
