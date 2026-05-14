from regex import I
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
from models.xlstmbackbone import XLSTM_backbone
from models.TimeKAN import TimeKAN
from models.PPDformer import PPDformer
from models.Informer import Informer
from models.TimesNet import TimesNet
from models.TimesNet_two_stage import TimesNet_two_stage
from models.FilterTS import FilterTS
from models.TimeMixer import TimeMixer
from models.TimeMixerPP import TimeMixerPP
from models.MSGNet import MSGNet
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from matplotlib import rcParams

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

class Cluster_model(nn.Module):
    """
    Decomposition-Linear
    """
    def __init__(self, args):
        super(Cluster_model, self).__init__()
        self.args = args
        self.seq_len = args.in_len
        self.pred_len = args.out_len
        self.n_cluster = args.n_cluster
        self.d_ff = args.d_ff
        self.d_model = args.d_model
        self.latent_dim = args.latent_dim
        self.device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
        self.is_decomp = args.is_decomp

        # Decompsition Kernel Size
        kernel_size = 25
        self.decompsition = series_decomp(kernel_size)
        self.individual = args.individual
        self.channels = args.batch_size if args.data == "M4" else args.data_dim

        model_dict = {
            'xlstm': XLSTM_backbone,
            'TimeKAN': TimeKAN,
            'PPDformer': PPDformer,
            'Informer': Informer,
            'TimesNet': TimesNet,
            'FilterTS': FilterTS,
            'TimeMixer': TimeMixer,
            'TimeMixerPP': TimeMixerPP,
            'MSGNet': MSGNet,
            'TimesNet_two_stage':TimesNet_two_stage
        }
        model_cls = model_dict[args.model]

        # 避免 .float() 的重复开销
        self.Linear_Seasonal = model_cls(args)
        self.Linear_Trend = model_cls(args)
        if self.individual == "c":
            self.Cluster_assigner = GroupClusterAssigner(self.channels, self.n_cluster, self.seq_len, self.d_model, device=self.device)
            self.cluster_emb = self.Cluster_assigner.cluster_emb
        vae_args = {'z_dim':self.latent_dim,'inp_dim':self.n_cluster,'hidden_dim':self.d_ff,'num_layers':5,'seq_len':self.seq_len,'pinv_solver':False,'batch_norm':True}
        self.vae_encoder = KoVAE(args = Namespace(**vae_args))

        self.cluster_linear = nn.Linear(self.d_ff, self.channels)

        self.output_layer = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
            
    def forward(self, x, x_mark_enc, x_mark_dec, x_dec, if_update=False):
        # x: [Batch, Input length, Channel]
        b,s,c = x.shape

        if self.individual == "c":
            emb_rec_vae = torch.zeros((b, s, self.d_model)).to(self.device)
            cluster_prob = torch.full((b, s, self.n_cluster), 1.0 / self.n_cluster, dtype=torch.float32).to(self.device)
            _,self.h,x_before, x_after = self.Linear_Seasonal(x, x_mark_enc, x_mark_dec, x_dec, emb_rec_vae, cluster_prob) 
            self.cluster_prob, cluster_emb = self.Cluster_assigner(self.h, self.cluster_emb)
            # print('cluster_emb.shape',cluster_emb.shape)
            # predict_prob, mu_z, logvar_z = self.vae_encoder(self.cluster_prob)
            #KOVAE
            predict_prob, Z_enc, Z_enc_prior = self.vae_encoder(self.cluster_prob)
            cluster_label = torch.argmax(predict_prob, dim=-1)   # [B, T]
            # print('predict_prob',predict_prob.shape)
            emb_rec_vae = torch.einsum('btk,kd->btd', predict_prob, cluster_emb)
            mu_z, logvar_z = Z_enc['mean'], Z_enc['logvar']

            kl_loss = -0.5 * torch.sum(1 + logvar_z - mu_z.pow(2) - logvar_z.exp())
            kl_loss = kl_loss / x.size(0)  # 按 batch 平均
            
            ####0917####
            # cluster_mean = self.cluster_linear(self.cluster_emb)
            # x_rec_vae = torch.einsum('btk,kc->btc', predict_prob, cluster_mean)
            ####0917####

            # 取最后一个变量
            # x_last = x[..., -1]             # [B, T]
            # # 扩展维度对齐
            # x_last_exp = x_last.unsqueeze(-1)   # [B, T, 1]
            # # 加权和
            # weighted_sum = (x_last_exp * self.cluster_prob).sum(dim=1)   # [B, C]
            # # 权重和
            # weights = self.cluster_prob.sum(dim=1)                       # [B, C]
            # # 每个 batch 内的簇均值
            # cluster_mean_batch = weighted_sum / (weights + 1e-8)   # [B, C]
            # cluster_mean_exp = cluster_mean_batch.unsqueeze(1)  # [B, 1, C]
            # # 矩阵乘法 / 加权求和
            # x_rec_vae = (predict_prob * cluster_mean_exp).sum(dim=-1).unsqueeze(-1)  # [B, T]
        else:
            self.cluster_prob = None
            cluster_label = None
            emb_rec_vae = torch.zeros((b, s, self.d_model)).to(self.device)
            kl_loss = torch.tensor(0).to(self.device)
        if if_update and self.individual == "c":
            self.cluster_emb = nn.Parameter(cluster_emb, requires_grad=True)
        if self.is_decomp == 1:
            seasonal_init, trend_init = self.decompsition(x)
            # print('seasonal_init',seasonal_init.shape)
            seasonal_output,_,x_before, x_after = self.Linear_Seasonal(seasonal_init, x_mark_enc, x_mark_dec, x_dec, emb_rec_vae, self.cluster_prob)
            trend_output,_,x_before, x_after = self.Linear_Trend(trend_init, x_mark_enc, x_mark_dec, x_dec, emb_rec_vae, self.cluster_prob)
            x = seasonal_output + trend_output
        else:
            x,_,x_before, x_after = self.Linear_Seasonal(x, x_mark_enc, x_mark_dec, x_dec, emb_rec_vae, self.cluster_prob) 
        # if self.individual == "c":
        #     x = self.output_layer(torch.cat((x[:,-self.pred_len:,-1:],x_rec_vae[:,-self.pred_len:,-1:]),dim=-1))
        return x, kl_loss,x_before, x_after,cluster_label # to [Batch, Output length, Channel]
    


