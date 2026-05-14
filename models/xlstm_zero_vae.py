import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.layers import *
from models.layers import GroupClusterAssigner
from models.patch_layer import *
from models.kovae import KoVAE
from argparse import Namespace

from einops import rearrange

from .xlstm.xlstm_block_stack import xLSTMBlockStack, xLSTMBlockStackConfig
from .xlstm.blocks.mlstm.block import mLSTMBlockConfig
from .xlstm.blocks.mlstm.layer import mLSTMLayerConfig
from .xlstm.blocks.slstm.block import sLSTMBlockConfig
from .xlstm.blocks.slstm.layer import sLSTMLayerConfig
from .xlstm.components.feedforward import FeedForwardConfig

class XLSTM_backbone(nn.Module):

    def __init__(self, n_cluster, n_vars, in_dim, d_ff, out_dim):
        super(XLSTM_backbone, self).__init__()
        self.seq_len = in_dim
        self.pred_len = out_dim
        self.channel = n_vars
        self.embedding_dim = d_ff
        self.num_heads = 4
        self.conv1d_kernel_size = 4
        self.num_blocks = 2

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
        self.embedding = nn.Linear(self.channel, self.embedding_dim)
        self.xlstm_stack = xLSTMBlockStack(cfg)
        self.projection = nn.Linear(self.embedding_dim, self.pred_len * self.channel)

    def forward(self, x):
        # x: [Batch, Input length, Channel]
        B, L, C = x.shape
        x = self.embedding(x)  # [Batch, Input length, Embedding_dim]
        h = self.xlstm_stack(x)  # [Batch, Input length, Embedding_dim]
        x = h[:, -1, :]  # [Batch, Embedding_dim]
        x = self.projection(x)  # [Batch, Pred_len * Channel]
        x = x.view(-1, self.pred_len, self.channel)  # [Batch, Pred_len, Channel]
        return x
class XLSTMc_backbone(nn.Module):

    def __init__(self, n_cluster, n_vars, in_dim, d_ff, out_dim):
        super(XLSTMc_backbone, self).__init__()
        self.seq_len = in_dim
        self.pred_len = out_dim
        self.channel = n_vars
        self.embedding_dim = d_ff
        self.num_heads = 4
        self.conv1d_kernel_size = 4
        self.num_blocks = 2
        self.n_cluster = n_cluster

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
        self.embeddings = nn.ModuleList()
        for i in range(n_cluster):
            self.embeddings.append(nn.Linear(self.channel, self.embedding_dim))
        self.xlstm_stack = xLSTMBlockStack(cfg)
        self.projection = nn.Linear(self.embedding_dim, self.pred_len * self.channel)
        # self.projections = nn.ModuleList()
        # for i in range(self.n_cluster):
        #     self.projections.append(nn.Linear(self.embedding_dim, self.pred_len * self.channel))

    def forward(self, x, prob):
        # x: [Batch, Input length, Channel]
        B, L, C = x.shape
        # x = self.embedding(x)  # [Batch, Input length, Embedding_dim]
        embedding = []
        for layer in self.embeddings:
            embedding.append(layer(x))
        embedding = torch.stack(embedding, dim=-1).to(x.device)
        prob_expanded = prob.unsqueeze(2)
        # 广播乘法: [bs, in_dim, d_ff, n_cluster] * [bs, in_dim, 1, n_cluster]
        embedding = embedding * prob_expanded
        # 对 cluster 维度加权求和: [bs, in_dim, d_ff]
        x = embedding.sum(dim=-1)
        x = self.xlstm_stack(x)  # [Batch, Input length, Embedding_dim]
        x = x[:, -1, :]  # [Batch, Embedding_dim]
        x = self.projection(x)  # [Batch, Pred_len * Channel]
        x = x.view(-1, self.pred_len, self.channel)

        # preds = []
        # for projection in self.projections:
        #     preds.append(projection(x)) 
        # x = torch.stack(preds, dim=2)  
        # x = torch.sum(prob.unsqueeze(-1) * x, dim=2)
        # x = x[:, -1, :].view(-1, self.pred_len, self.channel)  # [Batch, Pred_len, Channel]
        return x

class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class xLSTMC_zero(nn.Module):
    """
    Decomposition-Linear
    """
    def __init__(self, args):
        super(xLSTMC_zero, self).__init__()
        self.seq_len = args.in_len
        self.pred_len = args.out_len
        self.n_cluster = args.n_cluster
        self.d_ff = args.d_ff
        self.latent_dim = args.latent_dim
        self.device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")

        # Decompsition Kernel Size
        kernel_size = 25
        self.decompsition = series_decomp(kernel_size)
        self.individual = args.individual
        self.channels = args.batch_size if args.data == "M4" else args.data_dim

        if self.individual == "i":
            self.Linear_Seasonal = nn.ModuleList()
            self.Linear_Trend = nn.ModuleList()
            
            for i in range(self.channels):
                self.Linear_Seasonal.append(nn.Linear(self.seq_len,self.pred_len))
                self.Linear_Trend.append(nn.Linear(self.seq_len,self.pred_len))
        elif self.individual == "c":
            self.Linear_Seasonal = XLSTMc_backbone(self.n_cluster, self.channels, self.seq_len, self.d_ff, self.pred_len)
            self.Linear_Trend = XLSTMc_backbone(self.n_cluster, self.channels,self.seq_len, self.d_ff, self.pred_len)
        else:
            self.Linear_Seasonal = XLSTM_backbone(self.n_cluster, self.channels, self.seq_len, self.d_ff, self.pred_len)
            self.Linear_Trend = XLSTM_backbone(self.n_cluster, self.channels,self.seq_len, self.d_ff, self.pred_len)
        if self.individual == "c":
            self.Cluster_assigner = GroupClusterAssigner(self.channels, self.n_cluster, self.seq_len, self.d_ff, device=self.device)
            self.cluster_emb = self.Cluster_assigner.cluster_emb
        vae_args = {'z_dim':self.latent_dim,'inp_dim':self.n_cluster,'hidden_dim':self.d_ff,'num_layers':5,'seq_len':self.seq_len,'pinv_solver':False,'batch_norm':True}
        self.vae_encoder = KoVAE(args = Namespace(**vae_args))

        # self.output_layer = nn.Linear(2,1)
        self.output_layer = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        # self.vae_encoder = TimeSeriesVAE(n_cluster=self.n_cluster, seq_len=self.seq_len, latent_dim=self.latent_dim, hidden_dim=self.d_ff)
            
    def forward(self, x, if_update=False):
        # x: [Batch, Input length, Channel]
        if self.individual == "c":
            self.cluster_prob, cluster_emb = self.Cluster_assigner(x, self.cluster_emb)
            # predict_prob, mu_z, logvar_z = self.vae_encoder(self.cluster_prob)
            
            #KOVAE
            predict_prob, Z_enc, Z_enc_prior = self.vae_encoder(self.cluster_prob)
            mu_z, logvar_z = Z_enc['mean'], Z_enc['logvar']

            kl_loss = -0.5 * torch.sum(1 + logvar_z - mu_z.pow(2) - logvar_z.exp())
            kl_loss = kl_loss / x.size(0)  # 按 batch 平均
            


            # 取最后一个变量
            x_last = x[..., -1]             # [B, T]
            # 扩展维度对齐
            x_last_exp = x_last.unsqueeze(-1)   # [B, T, 1]
            # 加权和
            weighted_sum = (x_last_exp * self.cluster_prob).sum(dim=1)   # [B, C]
            # 权重和
            weights = self.cluster_prob.sum(dim=1)                       # [B, C]
            # 每个 batch 内的簇均值
            cluster_mean_batch = weighted_sum / (weights + 1e-8)   # [B, C]
            cluster_mean_exp = cluster_mean_batch.unsqueeze(1)  # [B, 1, C]
            # 矩阵乘法 / 加权求和
            x_rec_vae = (predict_prob * cluster_mean_exp).sum(dim=-1)  # [B, T]
            # x_rec_vae = 
            # print('mu_y.shape',mu_y.shape)
            # print('cluster_emb.shape',cluster_emb.shape)
            # print('self.cluster_prob.shape',self.cluster_prob.shape)
        else:
            self.cluster_prob = None
            b,s,c = x.shape
            mu_y = torch.zeros(b * s, dtype=x.dtype, device=x.device)
        if if_update and self.individual == "c":
            self.cluster_emb = nn.Parameter(cluster_emb, requires_grad=True)
        seasonal_init, trend_init = self.decompsition(x)
        # seasonal_init, trend_init = seasonal_init.permute(0,2,1), trend_init.permute(0,2,1)
        if self.individual == "i":
            seasonal_output = torch.zeros([seasonal_init.size(0),seasonal_init.size(1),self.pred_len],dtype=seasonal_init.dtype).to(seasonal_init.device)
            trend_output = torch.zeros([trend_init.size(0),trend_init.size(1),self.pred_len],dtype=trend_init.dtype).to(trend_init.device)
            for i in range(self.channels):
                seasonal_output[:,i,:] = self.Linear_Seasonal[i](seasonal_init[:,i,:])
                trend_output[:,i,:] = self.Linear_Trend[i](trend_init[:,i,:])
        elif self.individual == "c":
            seasonal_output = self.Linear_Seasonal(seasonal_init, self.cluster_prob)
            trend_output = self.Linear_Trend(trend_init, self.cluster_prob)
        else:
            seasonal_output = self.Linear_Seasonal(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)
        x = seasonal_output + trend_output
        # print('x',x[:,-self.pred_len:,-1:].shape)
        # print('x_rec_vae',x_rec_vae.unsqueeze(-1).shape)
        x = self.output_layer(torch.cat((x[:,-self.pred_len:,-1:],x_rec_vae.unsqueeze(-1)[:,-self.pred_len:,-1:]),dim=-1))
        return x, kl_loss # to [Batch, Output length, Channel]