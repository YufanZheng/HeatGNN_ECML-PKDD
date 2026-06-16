# -*- coding: utf-8 -*-
from __future__ import absolute_import
from __future__ import unicode_literals
from __future__ import division
from __future__ import print_function

import numpy as np
import torch
import torch.nn as nn
from torch.nn import Parameter
import torch.nn.functional as F
from layers import *
from utils import *
from torch.autograd import Variable
import sys
import networkx as nx
import scipy.sparse as sp
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler
from torch_geometric.nn import GCNConv
from models import *
import time

class STGL_module(nn.Module):
    def __init__(self, args, data):
        super(STGL_module,self).__init__()
        # arguments setting
        self.adj = data.adj
        self.m = data.m
        self.w = args.window
        self.droprate = args.dropout
        self.hidA = args.n_hidden_a #64
        self.hidP = args.pool_p #1
        self.k = args.cnn_k #8
        self.n = args.gnn_layer #2

        self.dropout = nn.Dropout(self.droprate)

        # Feature embedding
        self.hidR = self.k*4*self.hidP + self.k
        self.backbone = RegionAwareConv(P=self.w, m=self.m, k=self.k, hidP=self.hidP)

        # global
        self.WQ = nn.Linear(self.hidR, self.hidA)
        self.WK = nn.Linear(self.hidR, self.hidA)
        self.leakyrelu = nn.LeakyReLU(inplace=True)
        self.t_enc = nn.Linear(1, self.hidR)

        # local
        self.degree = data.degree_adj
        self.s_enc = nn.Linear(1, self.hidR)

        # external resources
        self.external_parameter = nn.Parameter(torch.FloatTensor(self.m, self.m), requires_grad=True)

        # Graph Generator and GCN
        self.d_gate = nn.Parameter(torch.FloatTensor(self.m, self.m), requires_grad=True)
        self.graphGen = GraphLearner(self.hidR)
        self.GNNBlocks = nn.ModuleList([GraphConvLayer2(in_features=self.hidR, out_features=self.hidR) for i in range(self.n)])

        self.output = nn.Linear(self.hidR*2, 1)
    
    def forward(self, x, index, isEval=False):
        #print(index.shape) batch_size
        batch_size = x.shape[0] # batchsize, w, m

        # step 1: Use multi-scale convolution to extract feature embedding (SEFNet => RAConv).
        temp_emb = self.backbone(x)

        # step 2: generate global transmission risk encoding.
        query = self.WQ(temp_emb) # batch, N, hidden
        query = self.dropout(query)
        key = self.WK(temp_emb)
        key = self.dropout(key)
        attn = torch.bmm(query, key.transpose(1, 2))
        #attn = self.leakyrelu(attn)
        attn = F.normalize(attn, dim=-1, p=2, eps=1e-12)
        attn = torch.sum(attn, dim=-1)
        attn = attn.unsqueeze(2)
        t_enc = self.t_enc(attn)
        t_enc = self.dropout(t_enc)

        # step 3: generate local transmission risk encoding.
        # print(self.degree.shape) [self.m]
        d = self.degree.unsqueeze(1)
        s_enc = self.s_enc(d)
        s_enc = self.dropout(s_enc)

        # Three embedding fusion.
        feat_emb = temp_emb + t_enc + s_enc

        # step 4: Region-Aware Graph Learner
        # apply Graph Learner to generate a graph
        d_mat = torch.mm(d, d.permute(1, 0))
        d_mat = torch.mul(self.d_gate, d_mat)
        d_mat = torch.sigmoid(d_mat)
        spatial_adj = torch.mul(d_mat, self.adj)
        adj = self.graphGen(temp_emb)
        
        adj = adj + spatial_adj

        # get laplace adjacent matrix
        laplace_adj = getLaplaceMat(batch_size, self.m, adj)
        
        # Graph Convolution Network
        node_state = feat_emb
        node_state_list = []
        for layer in self.GNNBlocks:
            node_state = layer(node_state, laplace_adj)
            node_state = self.dropout(node_state)
            node_state_list.append(node_state)

        # Final prediction
        node_state = torch.cat([node_state, feat_emb], dim=-1)

        return node_state
    
class FC_layer(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, n_layers=3):
        super(FC_layer, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(n_layers):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        
    def forward(self, x):
        for layer in self.layers:
            x = F.relu(layer(x))
        return x

class EIEL_module(nn.Module):
    def __init__(self, num_cities, input_dim, hidden_dim=64, n_layers=3):
        super(EIEL_module, self).__init__()
        self.num_cities = num_cities
        self.S_embedding = FC_layer(input_dim, hidden_dim, n_layers)
        self.I_embedding = FC_layer(input_dim, hidden_dim, n_layers)
        self.R_embedding = FC_layer(input_dim, hidden_dim, n_layers)
        self.beta_embedding = FC_layer(input_dim, hidden_dim, n_layers)
        self.gamma_embedding = FC_layer(input_dim, hidden_dim, n_layers)
        self.S_linear = nn.Linear(hidden_dim, 1)
        self.I_linear = nn.Linear(hidden_dim, 1)
        self.R_linear = nn.Linear(hidden_dim, 1)
        self.beta_linear = nn.Linear(hidden_dim, 1)
        self.gamma_linear = nn.Linear(hidden_dim, 1)
    
    def forward(self, X):
        batch_size, num_cities, input_dim = X.shape
        X = X.view(batch_size * num_cities, input_dim)
        
        S_embed = self.S_embedding(X)
        I_embed = self.I_embedding(X)
        R_embed = self.R_embedding(X)
        beta_embed = self.beta_embedding(X)
        gamma_embed = self.gamma_embedding(X)
        
        S = torch.relu(self.S_linear(S_embed))
        I = torch.relu(self.I_linear(I_embed))
        R = torch.relu(self.R_linear(R_embed))
        beta = torch.sigmoid(self.beta_linear(beta_embed))
        gamma = torch.sigmoid(self.gamma_linear(gamma_embed))

        embedding_outputs = torch.cat((S_embed, I_embed, R_embed, beta_embed, gamma_embed), dim=1)
        embedding_outputs = embedding_outputs.view(batch_size, num_cities, -1)
        outputs = torch.cat((S, I, R, beta, gamma), dim=1)
        outputs = outputs.view(batch_size, num_cities, -1)
        
        return outputs, embedding_outputs

def normalize_adjacency_matrix(adj):
    """Symmetrically normalize the adjacency matrix."""
    rowsum = adj.sum(dim=1)
    d_inv_sqrt = torch.pow(rowsum + 1e-8, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    return torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)

def sparsify_martix(tensor, threshold=0):
    tensor[torch.abs(tensor) < threshold] = 0
    return tensor

def MAG_graph(outputs, similarity_method='dot_product', feature_indices=None, sigma=1.0, normalize=True, threshold=0):
    batch_size, num_cities, num_features = outputs.shape
    
    if feature_indices is None:
        feature_indices = list(range(num_features))
    

    selected_features = outputs[:, :, feature_indices]  #  [batch_size, num_cities, len(feature_indices)]
    
    if similarity_method == 'dot_product':
        similarity_matrices = torch.matmul(selected_features, selected_features.transpose(2, 1))  #  [batch_size, num_cities, num_cities]
    
    elif similarity_method == 'cosine':
        norm = torch.norm(selected_features, dim=2, keepdim=True) + 1e-8
        normalized_features = selected_features / norm
        similarity_matrices = torch.matmul(normalized_features, normalized_features.transpose(2, 1))
    
    elif similarity_method == 'gaussian':
        diff = selected_features.unsqueeze(2) - selected_features.unsqueeze(1)
        dist_sq = torch.sum(diff ** 2, dim=-1)
        similarity_matrices = torch.exp(-dist_sq / (2 * sigma ** 2))
    
    elif similarity_method == 'ratio':
        similarity_matrices = torch.sum(selected_features.unsqueeze(2) / selected_features.unsqueeze(1), dim=-1)
    
    else:
        raise ValueError(f"Unsupported similarity method: {similarity_method}")

    
    similarity_matrices = sparsify_martix(similarity_matrices, threshold)

    if normalize:
        similarity_matrices = torch.stack([normalize_adjacency_matrix(similarity_matrix) for similarity_matrix in similarity_matrices])
    
    return similarity_matrices


class TimeBlock(nn.Module):
    """
    Neural network block that applies a temporal convolution to each node of
    a graph in isolation.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3):
        """
        :param in_channels: Number of input features at each node in each time
        step.
        :param out_channels: Desired number of output channels at each node in
        each time step.
        :param kernel_size: Size of the 1D temporal kernel.
        """
        super(TimeBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv2 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv3 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))

    def forward(self, X):
        """
        :param X: Input data of shape (batch_size, num_nodes, num_timesteps,
        num_features=in_channels)
        :return: Output data of shape (batch_size, num_nodes,
        num_timesteps_out, num_features_out=out_channels)
        """
        # Convert into NCHW format for pytorch to perform convolutions.
        X = X.permute(0, 3, 1, 2)
        temp = self.conv1(X) + torch.sigmoid(self.conv2(X))
        out = F.relu(temp + self.conv3(X))
        # Convert back from NCHW to NHWC
        out = out.permute(0, 2, 3, 1)
        return out


class STGCNBlock(nn.Module):
    """
    Neural network block that applies a temporal convolution on each node in
    isolation, followed by a graph convolution, followed by another temporal
    convolution on each node.
    """

    def __init__(self, in_channels, spatial_channels, out_channels,
                 num_nodes):
        """
        :param in_channels: Number of input features at each node in each time
        step.
        :param spatial_channels: Number of output channels of the graph
        convolutional, spatial sub-block.
        :param out_channels: Desired number of output features at each node in
        each time step.
        :param num_nodes: Number of nodes in the graph.
        """
        super(STGCNBlock, self).__init__()
        self.temporal1 = TimeBlock(in_channels=in_channels,
                                   out_channels=out_channels)
        self.Theta1 = nn.Parameter(torch.FloatTensor(out_channels,
                                                     spatial_channels))
        self.temporal2 = TimeBlock(in_channels=spatial_channels,
                                   out_channels=out_channels)
        self.batch_norm = nn.BatchNorm2d(num_nodes)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.Theta1.shape[1])
        self.Theta1.data.uniform_(-stdv, stdv)

    def forward(self, X, A_hat):
        """
        :param X: Input data of shape (batch_size, num_nodes, num_timesteps,
        num_features=in_channels).
        :param A_hat: Normalized adjacency matrix.
        :return: Output data of shape (batch_size, num_nodes,
        num_timesteps_out, num_features=out_channels).
        """
        t = self.temporal1(X)
        lfs = torch.einsum("ij,jklm->kilm", [A_hat, t.permute(1, 0, 2, 3)])
        # t2 = F.relu(torch.einsum("ijkl,lp->ijkp", [lfs, self.Theta1]))
        t2 = F.relu(torch.matmul(lfs, self.Theta1))
        t3 = self.temporal2(t2)
        return self.batch_norm(t3)
        # return t3


class HTGN(nn.Module):
    def __init__(self, args, data, num_nodes, num_features):
        super(HTGN, self).__init__()
        self.block1 = STGCNBlock(in_channels=num_features, out_channels=args.n_hidden,
                                 spatial_channels=args.spatial_channel, num_nodes=num_nodes)
        self.block2 = STGCNBlock(in_channels=args.n_hidden, out_channels=args.n_hidden,
                                 spatial_channels=args.spatial_channel, num_nodes=num_nodes)
        self.last_temporal = TimeBlock(in_channels=args.n_hidden, out_channels=args.n_hidden)
        self.cuda = args.cuda
        self.gpu = args.gpu
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, X, adj_list):
        # batch_size, num_nodes, num_input_time_steps, num_features
        X = X.permute(0, 2, 1).contiguous()
        X = X.unsqueeze(-1)

        processed_adj_list = adj_list

        out1_list = []
        for i in range(X.size(0)):
            adj = processed_adj_list[i]
            out1 = self.block1(X[i].unsqueeze(0), adj)
            out1_list.append(out1)

        out1 = torch.cat(out1_list, dim=0)

        out2_list = []
        for i in range(out1.size(0)):
            adj = processed_adj_list[i]
            out2 = self.block2(out1[i].unsqueeze(0), adj)
            out2_list.append(out2)

        out2 = torch.cat(out2_list, dim=0)

        out3 = self.last_temporal(out2)

        out3 = self.dropout(out3)

        return out3


class HeatGNN(nn.Module):
    def __init__(self, args, data_loader):
        super(HeatGNN, self).__init__()
        self.args = args
        self.data_loader = data_loader
        self.batch_size = args.batch
        self.num_cities = data_loader.m
        self.output_dim_MLP = 5
        self.hidden_dim_MLP = args.n_hidden_mlp
        self.n_layers_mlp = args.n_layers_mlp-1
        self.output_dim_epignn = 80
        self.EIEL_module = EIEL_module(self.num_cities, self.output_dim_epignn, self.hidden_dim_MLP,self.n_layers_mlp)
        self.HTGN = HTGN(args, data_loader, data_loader.m, 1)
        self.Epi_Decoder_module = nn.Linear((args.window - 2 * 5) * args.n_hidden + self.output_dim_epignn, 1)
        self.similarity_method = args.epi_sm
        self.STGL_module = STGL_module(args, data_loader)
        self.threshold = args.threshold
        self.MAG_graph = MAG_graph

        self.init_weights()
     
    def init_weights(self):
        for p in self.parameters():
            if p.data.ndimension() >= 2:
                nn.init.xavier_uniform_(p.data)
            else:
                stdv = 1. / math.sqrt(p.size(0))
                p.data.uniform_(-stdv, stdv)

    def forward(self, x, index):
        # batch, window, node
        b, w, m = x.size()

        #--------------------------------------------#
        # Spatio-temporal Graph Learning Module
        ST_embedding = self.STGL_module(x, index)
        #--------------------------------------------#

        #--------------------------------------------#
        # Epidemiology-informed Embedding Learning Module
        ST_embedding_2 = ST_embedding.view(b, m, -1)
        physical_output,physical_embed_output = self.EIEL_module(ST_embedding_2)
        #--------------------------------------------#

        #--------------------------------------------#
        # Transmission Graph Module

        # Mechanistic Affinity Graph
        dynamic_similarity_matrices = self.MAG_graph(physical_embed_output, similarity_method=self.similarity_method, threshold=self.threshold)
        # Heterogeneous Transmission Graph Network
        transmission_embedding = self.HTGN(x, dynamic_similarity_matrices)
        #--------------------------------------------#

        #--------------------------------------------#
        # Epidemic Forecasting Decoder Module
        output33 = transmission_embedding.view(b, m, -1)
        # Concatenate the outputs of EpiGNN and DSTGNN
        merged_output = torch.cat((ST_embedding_2, output33), dim=2)
        # Fully connected layer
        output = self.Epi_Decoder_module(merged_output)
        output = output.squeeze(-1)
        #--------------------------------------------#
        return output,physical_output

# physics-informed loss
def physical_module_loss(output_mlp, Y):
    output_mlp.requires_grad_(True)

    S = output_mlp[:, :, 0] 
    I = output_mlp[:, :, 1] 
    R = output_mlp[:, :, 2]  
    beta = output_mlp[:, :, 3] 
    gamma = output_mlp[:, :, 4] 

    dI_dt = torch.autograd.grad(
        I.sum(), 
        output_mlp,
        create_graph=True,
        retain_graph=True
    )[0][:, :, 1] 

    dI_dt_pred = beta * S * I - gamma * I

    physical_loss = F.l1_loss(dI_dt, dI_dt_pred)
    data_loss = F.l1_loss(I, Y)

    return physical_loss + data_loss