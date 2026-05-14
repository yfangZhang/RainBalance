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

from models.TimeKAN import TimeKAN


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

class TimeKANC_zero(nn.Module):
    """
    Decomposition-Linear
    """
    def __init__(self, args):
        super(TimeKANC_zero, self).__init__()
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
            TimeKAN_configs = {'seq_len':self.seq_len,'pred_len':self.pred_len,'down_sampling_window':2,'e_layers':3,'d_model':16,'embed':'timeF','freq':'h','dropout':0.1,'enc_in':self.channels,'use_norm':1,'down_sampling_layers':3,'begin_order':1,'c_out':self.channels}
            self.Linear_Seasonal = TimeKAN(configs=Namespace(**TimeKAN_configs))
            self.Linear_Trend = TimeKAN(configs=Namespace(**TimeKAN_configs))
        else:
            TimeKAN_configs = {'seq_len':self.seq_len,'pred_len':self.pred_len,'down_sampling_window':2,'e_layers':3,'d_model':16,'embed':'timeF','freq':'h','dropout':0.1,'enc_in':self.channels,'use_norm':1,'down_sampling_layers':3,'begin_order':1,'c_out':self.channels}
            self.Linear_Seasonal = TimeKAN(configs=Namespace(**TimeKAN_configs))
            self.Linear_Trend = TimeKAN(configs=Namespace(**TimeKAN_configs))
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
    def forward(self, x, if_update=False):
        # x: [Batch, Input length, Channel]
        if self.individual == "c":
            self.cluster_prob, cluster_emb = self.Cluster_assigner(x, self.cluster_emb)
            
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
        return x, x, kl_loss # to [Batch, Output length, Channel]