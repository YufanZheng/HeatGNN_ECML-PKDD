import sys
import torch
import numpy as np
from torch.autograd import Variable
import pandas as pd
import os
import scipy.sparse as sp
from utils import *

class DataBasicLoader(object):
    def __init__(self, args):
        self.cuda = args.cuda
        self.P = args.window # 20
        self.h = args.horizon # 1
        self.gpu = args.gpu
        self.d = 0
        self.add_his_day = False
        self.label = ""
        self.extra = ""
        self.rawdat = np.loadtxt(open("../data/{}.txt".format(args.dataset)), delimiter=',')

        if args.sim_mat:
            self.load_sim_mat(args)

        if self.extra:
            self.load_external(args)
 
        if (len(self.rawdat.shape)==1):
            self.rawdat = self.rawdat.reshape((self.rawdat.shape[0], 1))

        self.dat = np.zeros(self.rawdat.shape)
        self.n, self.m = self.dat.shape # n_sample, n_group

        self.scale = np.ones(self.m)

        self._pre_train(int(args.train * self.n), int((args.train + args.val) * self.n), self.n)
        self._split(int(args.train * self.n), int((args.train + args.val) * self.n), self.n)

    def load_label_file(self, filename):
        labelfile = pd.read_csv("data/"+filename+".csv", header=None)
        labelLen = len(labelfile)
        label = dict()
        for i in range(labelLen):
            label[labelfile.iloc[i,0]]=labelfile.iloc[i,1]
        return label, labelLen

    def load_external(self):
        label, label_num = self.load_label_file(self.label)
        files = os.listdir("data/{}".format(self.extra))
        filesLen = len(files)
        extra_adj_list = []
        for i in range(filesLen):
            snapshot = pd.read_csv("data/"+self.extra+"/"+files[i], header=None)
            snapshot_len = len(snapshot)
            extra_adj = np.zeros((label_num,label_num))
            for j in range(snapshot_len):
                extra_adj[label[snapshot.iloc[j,0]],label[snapshot.iloc[j,1]]] = snapshot.iloc[j,2]
            extra_adj_list.append(extra_adj)
        extra_adj = torch.Tensor(np.array(extra_adj_list))
        self.external = Variable(extra_adj)
        if self.cuda:
            self.external = extra_adj.cuda(self.gpu)

    def load_sim_mat(self, args):
        self.adj = torch.Tensor(np.loadtxt(open("../data/{}.txt".format(args.sim_mat)), delimiter=','))
        self.orig_adj = self.adj
        rowsum = 1. / torch.sqrt(self.adj.sum(dim=0))
        self.adj = rowsum[:, np.newaxis] * self.adj * rowsum[np.newaxis, :]
        self.adj = Variable(self.adj)
        self.degree_adj = torch.sum(self.orig_adj, dim=-1)
        if self.cuda:
            self.adj = self.adj.cuda(self.gpu)
            self.orig_adj = self.orig_adj.cuda(self.gpu)
            self.degree_adj = self.degree_adj.cuda(self.gpu)

    def _pre_train(self, train, valid, test):
        self.train_set = train_set = range(self.P+self.h-1, train)
        self.valid_set = valid_set = range(train, valid)
        self.test_set = test_set = range(valid, self.n)
        self.tmp_train = self._batchify(train_set, self.h, useraw=True)
        train_mx = torch.cat((self.tmp_train[0][0], self.tmp_train[1]), 0).numpy() #199, 47
        self.max = np.max(train_mx, 0)
        self.min = np.min(train_mx, 0)
        self.peak_thold = np.mean(train_mx, 0)
        self.dat  = (self.rawdat  - self.min ) / (self.max  - self.min + 1e-12)
         
    def _split(self, train, valid, test):
        self.train = self._batchify(self.train_set, self.h) # torch.Size([179, 20, 47]) torch.Size([179, 47])
        self.val = self._batchify(self.valid_set, self.h)
        self.test = self._batchify(self.test_set, self.h)
        if (train == valid):
            self.val = self.test
 
    def _batchify(self, idx_set, horizon, useraw=False): ###tonights work

        n = len(idx_set)
        Y = torch.zeros((n, self.m))
        if self.add_his_day and not useraw:
            X = torch.zeros((n, self.P+1, self.m))
        else:
            X = torch.zeros((n, self.P, self.m))
        
        for i in range(n):
            end = idx_set[i] - self.h + 1
            start = end - self.P

            if useraw: # for narmalization
                X[i,:self.P,:] = torch.from_numpy(self.rawdat[start:end, :])
                Y[i,:] = torch.from_numpy(self.rawdat[idx_set[i], :])
            else:
                his_window = self.dat[start:end, :]
                if self.add_his_day:
                    if idx_set[i] > 51 : # at least 52
                        his_day = self.dat[idx_set[i]-52:idx_set[i]-51, :] #
                    else: # no history day data
                        his_day = np.zeros((1,self.m))

                    his_window = np.concatenate([his_day,his_window])
                    X[i,:self.P+1,:] = torch.from_numpy(his_window) # size (window+1, m)
                else:
                    X[i,:self.P,:] = torch.from_numpy(his_window) # size (window, m)
                Y[i,:] = torch.from_numpy(self.dat[idx_set[i], :])
        return [X, Y]

    # original
    def get_batches(self, data, batch_size, shuffle):
        inputs = data[0]
        targets = data[1]
        length = len(inputs)
        if shuffle:
            index = torch.randperm(length)
        else:
            index = torch.LongTensor(range(length))
        start_idx = 0
        while (start_idx < length):
            end_idx = min(length, start_idx + batch_size)
            excerpt = index[start_idx:end_idx]
            X = inputs[excerpt,:]
            Y = targets[excerpt,:]
            if (self.cuda):
                X = X.cuda(self.gpu)
                Y = Y.cuda(self.gpu)
            model_inputs = Variable(X)

            data = [model_inputs, Variable(Y), index]
            yield data
            start_idx += batch_size

    def get_batches_2(self, data, batch_size, graph_window=1, shift=1):
        x = data[0]
        y = data[1]
        adj = self.orig_adj

        n_nodes = adj.shape[0]
        n_features = x.shape[1]
        N = x.shape[0]  # Total time steps

        # Adjust the number of samples based on the graph_window
        valid_samples = N - graph_window + 1

        for i in range(0, valid_samples, batch_size):  # Use valid_samples instead of N
            actual_batch_size = min(i + batch_size, valid_samples) - i  # Adjust for the last batch size
            n_nodes_batch = actual_batch_size * graph_window * n_nodes
            step = n_nodes * graph_window

            adj_tmp = []
            features_tmp = np.zeros((n_nodes_batch, n_features))
            y_tmp = np.zeros((actual_batch_size * n_nodes))

            for e1, j in enumerate(range(i, min(i + batch_size, valid_samples))):
                for e2, k in enumerate(range(j, j + graph_window)):
                    k = max(0, k)  # Ensure we don't go out of bounds
                    adj_cpu = adj.T.cpu().numpy() if isinstance(adj, torch.Tensor) else adj.T
                    adj_tmp.append(adj_cpu)
                    features_tmp[(e1 * step + e2 * n_nodes):(e1 * step + (e2 + 1) * n_nodes), :] = x[k].T

                y_tmp[(n_nodes * e1):(n_nodes * (e1 + 1))] = y[j + shift] if (j + shift) < y.shape[0] else y[j]

            adj_tmp = sp.block_diag(adj_tmp)
            adj_torch = sparse_mx_to_torch_sparse_tensor(adj_tmp).cuda(self.gpu)
            features_torch = torch.FloatTensor(features_tmp).cuda(self.gpu)
            y_torch = torch.FloatTensor(y_tmp).cuda(self.gpu)

            yield adj_torch, features_torch, y_torch


    def get_batches_3(self, data, batch_size, graph_window=20, shift=1):
        x = data[0]  # x 的形状为 [total_time_steps, feature_size, node_size]
        y = data[1]  # y 的形状为 [total_time_steps, node_size]
        adj = self.orig_adj

        n_nodes = adj.shape[0]
        n_features = 1  # 实际的特征数是 1，因为每个特征是同一个变量在不同时间步的值
        N = x.shape[0]  # 总时间步数

        # 计算有效样本数量，考虑到 graph_window
        valid_samples = N - graph_window + 1

        for i in range(0, valid_samples, batch_size):
            actual_batch_size = min(i + batch_size, valid_samples) - i  # 处理最后一个批次可能小于 batch_size 的情况
            n_nodes_batch = actual_batch_size * graph_window * n_nodes
            step = n_nodes * graph_window

            adj_tmp = []
            features_tmp = np.zeros((n_nodes_batch, n_features))
            y_tmp = np.zeros((actual_batch_size * n_nodes))

            for e1, j in enumerate(range(i, i + actual_batch_size)):
                for e2 in range(graph_window):
                    k = j + e2  # 使用 k 确定时间步索引
                    k = max(0, k)  # 保证 k 不越界
                    
                    adj_cpu = adj.T.cpu().numpy() if isinstance(adj, torch.Tensor) else adj.T
                    adj_tmp.append(adj_cpu)

                    # 使用 k 从不同时间步提取特征
                    features_tmp[(e1 * step + e2 * n_nodes):(e1 * step + (e2 + 1) * n_nodes), :] = x[k, -1].T[:, np.newaxis]

                y_tmp[(n_nodes * e1):(n_nodes * (e1 + 1))] = y[j + shift] if (j + shift) < y.shape[0] else y[j]

            adj_tmp = sp.block_diag(adj_tmp)
            adj_torch = sparse_mx_to_torch_sparse_tensor(adj_tmp).cuda(self.gpu)
            features_torch = torch.FloatTensor(features_tmp).cuda(self.gpu)
            y_torch = torch.FloatTensor(y_tmp).cuda(self.gpu)

            yield adj_torch, features_torch, y_torch


   