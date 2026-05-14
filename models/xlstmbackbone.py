import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.layers import *
from models.layers import GroupClusterAssigner
from models.patch_layer import *

from einops import rearrange

from .xlstm.xlstm_block_stack import xLSTMBlockStack, xLSTMBlockStackConfig
from .xlstm.blocks.mlstm.block import mLSTMBlockConfig
from .xlstm.blocks.mlstm.layer import mLSTMLayerConfig
from .xlstm.blocks.slstm.block import sLSTMBlockConfig
from .xlstm.blocks.slstm.layer import sLSTMLayerConfig
from .xlstm.components.feedforward import FeedForwardConfig

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import math
from sklearn.manifold import TSNE

class XLSTM_backbone(nn.Module):

    def __init__(self, args):
        super(XLSTM_backbone, self).__init__()
        self.seq_len = args.in_len
        self.pred_len = args.out_len
        self.channel = args.data_dim
        self.embedding_dim = args.d_model
        self.num_heads = args.num_heads
        self.conv1d_kernel_size = args.conv1d_kernel_size
        self.num_blocks = args.num_blocks
        self.individual = args.individual

        # sLSTM configuration
        cfg = xLSTMBlockStackConfig(
            slstm_block=sLSTMBlockConfig(
                slstm=sLSTMLayerConfig(
                    backend="cuda",
                    num_heads=self.num_heads,
                    conv1d_kernel_size=self.conv1d_kernel_size,
                    bias_init="powerlaw_blockdependent"
                ),
                feedforward=FeedForwardConfig(
                    proj_factor=1.3,
                    act_fn="gelu"
                ),
            ),
            context_length=self.seq_len,
            num_blocks=self.num_blocks,
            embedding_dim=self.embedding_dim,
            slstm_at="all"
        )
        # self.embedding = nn.Linear(self.channel, self.embedding_dim)
        if self.individual == 'c':
            self.embeddings = nn.ModuleList()
            for i in range(args.n_cluster):
                self.embeddings.append(nn.Linear(self.channel, self.embedding_dim))
        else:
            self.embedding = nn.Linear(self.channel, self.embedding_dim)
        self.xlstm_stack = xLSTMBlockStack(cfg)
        self.projection = nn.Linear(self.embedding_dim, self.pred_len * self.channel)


    def forward(self, x, x_mark_enc, x_mark_dec, x_dec, emb_rec_vae, prob=None):
        # x: [Batch, Input length, Channel]
        B, L, C = x.shape
        # x = self.embedding(x)  # [Batch, Input length, Embedding_dim]
        if self.individual == 'c':
            embedding_list = []
            for layer in self.embeddings:
                embedding_list.append(layer(x))
            embedding_list = torch.stack(embedding_list, dim=-1).to(x.device)
            prob_expanded = prob.unsqueeze(2)
            # 广播乘法: [bs, in_dim, d_ff, n_cluster] * [bs, in_dim, 1, n_cluster]
            embedding_list = embedding_list * prob_expanded
            # 对 cluster 维度加权求和: [bs, in_dim, d_ff]
            x = embedding_list.sum(dim=-1)
        else:
            x = self.embedding(x)
        x_before = x.clone()        # 保存加入 VAE 前
        x = x + emb_rec_vae
        x_after = x.clone()  
        x = self.xlstm_stack(x)
        h = x  # [Batch, Input length, Embedding_dim]
        
        x = x[:, -1, :]  # [Batch, Embedding_dim]
        x = self.projection(x)  # [Batch, Pred_len * Channel]
        x = x.view(-1, self.pred_len, self.channel)  # [Batch, Pred_len, Channel]
        return x, h,x_before, x_after