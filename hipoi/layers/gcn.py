import math

import torch
from torch import nn
from torch.nn import functional as F


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1 / math.sqrt(self.weight.size(1))
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features, adjacency):
        update = torch.spmm(adjacency, torch.mm(features, self.weight))
        return update if self.bias is None else update + self.bias


class GCN(nn.Module):
    def __init__(self, ninput, nhid, noutput, dropout):
        super().__init__()
        channels = [ninput, *nhid, noutput]
        self.gcn = nn.ModuleList(
            GraphConvolution(source, target) for source, target in zip(channels, channels[1:])
        )
        self.dropout = dropout
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, features, adjacency):
        for index in range(len(self.gcn) - 1):
            features = self.leaky_relu(self.gcn[index](features, adjacency))
        features = F.dropout(features, self.dropout, training=self.training)
        return self.gcn[-1](features, adjacency)
