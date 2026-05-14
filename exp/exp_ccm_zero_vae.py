from data.data_loader import Dataset_MTS, Dataset_Custom
from exp.exp_basic import Exp_Basic
from models.patchtst import PatchTSTC
from models.tsmixer import TSMixerC
from models.Dlinear import DLinearC
from models.timesnet import TimesNetC
from models.DlinearC_zero import DLinearC_zero
from models.xlstm_zero_vae import xLSTMC_zero
from models.xlstm_kovae import xLSTMC_VAE
from models.TimeKAN_vae import TimeKANC_zero
from models.Mymodel import Cluster_model
import torch.nn.functional as F
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric, MSE_dim

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.nn import DataParallel
import wandb
import os
import time
import json
import pickle
import math
from torchinfo import summary
class KLAnnealer:
    def __init__(self, total_epochs, start=0.0, end=1.0, warmup_ratio=0.3):
        """
        total_epochs : 总训练 epoch 数
        start        : KL 系数起始值（通常 0）
        end          : KL 系数最终值（通常 1 或 <1）
        warmup_ratio : KL warm-up 持续的训练比例（例如 0.3 表示前30% epoch）
        """
        self.total_epochs = total_epochs
        self.start = start
        self.end = end
        self.warmup_epochs = int(total_epochs * warmup_ratio)

    def get_beta(self, epoch):
        if epoch >= self.warmup_epochs:
            return self.end
        # 线性上升
        progress = epoch / max(1, self.warmup_epochs)
        return self.start + (self.end - self.start) * progress



class Exp_CCM(Exp_Basic):
    def __init__(self, args):
        super(Exp_CCM, self).__init__(args)
    
    def _build_model(self):
        model_dict = {
            'PatchTST': PatchTSTC,
            'TSMixer': TSMixerC,
            'DLinear': DLinearC,
            'TimesNet': TimesNetC,
            'DLinearC_zero': DLinearC_zero,
            'xLSTMC_zero': xLSTMC_zero,
            'xLSTMC_VAE':xLSTMC_VAE,
            'TimeKANC_zero':TimeKANC_zero
        }
        model = model_dict[self.args.model](self.args).float()
        summary(model)
        return model

    def _get_data(self, flag):
        args = self.args

        if flag == 'test':
            shuffle_flag = False; drop_last = False; batch_size = args.batch_size
            # data_set = Dataset_MTS(
            #     root_path=args.root_path,
            #     data_path=args.test_data_path,
            #     flag=flag,
            #     features=args.features, 
            #     target=args.target,
            #     size=[args.in_len, args.out_len],  
            #     data_split = args.test_data_split,
            # )
            data_set = Dataset_Custom(
            args = args,
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.in_len, args.label_len, args.out_len],
            features=args.features,
            target=args.target
            )

            print(flag, len(data_set))
        else:
            shuffle_flag = False; drop_last = False; batch_size = args.batch_size
            # data_set = Dataset_MTS(
            #     root_path=args.root_path,
            #     data_path=args.data_path,
            #     flag=flag,
            #     features=args.features, 
            #     target=args.target,
            #     size=[args.in_len, args.out_len],  
            #     data_split = args.data_split,
            # )
            data_set = Dataset_Custom(
            args = args,
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.in_len, args.label_len, args.out_len],
            features=args.features,
            target=args.target
            )

        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)

        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim


    def vali(self, vali_data, vali_loader):
        self.model.eval()
        total_loss = []
        loss_f_list = []
        loss_s_list = []
            
        preds = []
        trues = []
        metrics_all = []
        instance_num = 0
        
        with torch.no_grad():
            for i, (batch_x,batch_y) in enumerate(vali_loader):
                pred, mu_y, true, kl_loss = self._process_one_batch(
                    vali_data, batch_x, batch_y, inverse = self.args.inverse, if_update=False)
                # print(true[:,:,-1:].shape)
                # print(pred[:,-self.args.out_len:,-1:].shape)
                loss_f = nn.MSELoss()(pred[:,-self.args.out_len:,-1:].detach().cpu(), true[:,-self.args.out_len:,-1:].detach().cpu())
                # loss_mu = nn.MSELoss()(mu_y[:,-self.args.out_len:,-1:].detach().cpu(), true[:,-self.args.out_len:,-1:].detach().cpu())
                
                if self.args.individual == "c":
                    simMatrix = self.get_window_similarity(vali_data, batch_x)
                    loss_s = self.similarity_loss_batch(self.model.cluster_prob, simMatrix)
                else: 
                    loss_s = torch.tensor(0).to(self.device)
                loss = loss_f + self.args.beta * loss_s + self.args.beta * kl_loss
                # loss = loss_f + self.args.beta * loss_s
                total_loss.append(loss.detach().item())
                loss_f_list.append(loss_f.detach().item())
                loss_s_list.append(loss_s.detach().item())
                
                batch_size = pred.shape[0]
                instance_num += batch_size
                batch_metric = np.array(metric(pred[:,-self.args.out_len:,-1:].detach().cpu().numpy(), true[:,-self.args.out_len:,-1:].detach().cpu().numpy())) * batch_size
                metrics_all.append(batch_metric)
        total_loss = np.average(total_loss)
        loss_f = np.average(loss_f_list)
        loss_s = np.average(loss_s_list)
        metrics_all = np.stack(metrics_all, axis = 0)
        metrics_mean = metrics_all.sum(axis = 0) / instance_num
        mae, mse, rmse, mape, mspe = metrics_mean
        self.model.train()
        return mse, total_loss, loss_f, loss_s, mae
    
    def set_gamma(self, bin_size=0.1, data=None):
        min_val = min(data)
        max_val = max(data)
        bins_num = int((max_val - min_val) / bin_size) + 1
        
        counts, bins_edges = np.histogram(data, bins=bins_num)
        bin_ratios = counts / counts.sum()
        gamma = None
        for i in range(1, bins_num):
            if bin_ratios[i] < 1/bins_num and bin_ratios[i - 1] >= 1/bins_num and bin_ratios[i+1] < 1/bins_num:
                gamma = bins_edges[i]
                break
        gamma = round(gamma, 1)
        return gamma
    def hloss(self, n_out,c):
        loss = 0.0
        if c >=0:
            loss = math.e**(c/(n_out+1))-1
        
        else:
            loss = math.e**(-c)-1
        return loss

    def my_loss(self, y_true, y_pred, gamma):
        # shape: (B, out_len, 1)
        c = y_pred - y_true  # shape: (B, out_len, 1)
        b = y_true            # shape: (B, out_len, 1)
        
        mask_small = b < gamma
        mask_large = b >= gamma
        
        loss_small = (c[mask_small] ** 2).sum()
        if mask_large.any():
            loss_large = self.hloss(c[mask_large])  # hloss 支持向量输入
        else:
            loss_large = 0.0
        
        loss = loss_small + loss_large
        return loss


    def train(self, setting):
        train_data, train_loader = self._get_data(flag = 'train')
        vali_data, vali_loader = self._get_data(flag = 'val')
        test_data, test_loader = self._get_data(flag = 'test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
        with open(os.path.join(path, "args.json"), 'w') as f:
            json.dump(vars(self.args), f, indent=True)
        # scale_statistic = {'mean': train_data.scaler.mean, 'std': train_data.scaler.std}
        # sigma=train_data.scaler.std
        # with open(os.path.join(path, "scale_statistic.pkl"), 'wb') as f:
        #     pickle.dump(scale_statistic, f)
        # s_type = "DTW" if self.args.data in ["ILI", "ETTm2", "ETTm1", "EXR", "ETTh2"] else "EUC"
        # similarity_matrix = self._get_similarity_matrix(s_type=s_type)
        # self.simMatrix = torch.from_numpy(similarity_matrix).to(self.device).float()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        
        model_optim = self._select_optimizer()
        criterion_ts =  nn.MSELoss()
        gamma = self.set_gamma(train_data.data_x[:, :, -1])
        annealer = KLAnnealer(total_epochs=self.args.train_epochs, start=0.0, end=self.args.beta, warmup_ratio=0.3)
        for epoch in range(self.args.train_epochs):
            # beta = annealer.get_beta(epoch)
            beta = self.args.beta
            time_now = time.time()
            iter_count = 0
            train_loss = []
            tl_f = []
            tl_s = []
            
            self.model.train()
            epoch_time = time.time()
            for i, (batch_x,batch_y) in enumerate(train_loader):
                iter_count += 1
                
                model_optim.zero_grad()
                pred, mu_y, true, kl_loss = self._process_one_batch(
                    train_data, batch_x, batch_y, inverse = self.args.inverse, if_update=True)
                pred_slice = pred[:, -self.args.out_len:, -1:]
                true_slice = true[:, -self.args.out_len:, -1:]
                # print('pred_slice',pred_slice)
                # print('true_slice',true_slice)
                loss_f = self.my_loss(true_slice, pred_slice, gamma)
                # loss_f = criterion_ts(pred_slice, true_slice)

                if torch.isnan(loss_f):
                    print("pred stats -> min: {:.4f}, max: {:.4f}, mean: {:.4f}".format(
                    pred_slice.min().item(), pred_slice.max().item(), pred_slice.mean().item()))
                    print("true stats -> min: {:.4f}, max: {:.4f}, mean: {:.4f}".format(
                    true_slice.min().item(), true_slice.max().item(), true_slice.mean().item()))
                    print("❌ NaN detected in loss_f")
                    print("loss inputs:", pred_slice.detach().cpu().numpy()[:5], true_slice.detach().cpu().numpy()[:5])


                # loss_mu = criterion_ts(mu_y[:,-self.args.out_len:,-1:], true[:,-self.args.out_len:,-1:])
                if self.args.individual == "c":
                    simMatrix = self.get_window_similarity(train_data, batch_x)
                    # print('simMatrix',simMatrix)
                    # print('self.model.cluster_prob',self.model.cluster_prob.dtype)
                    # self.check_batch_inputs(self.model.cluster_prob,simMatrix,i)
                    self.check_batch_inputs_verbose(batch_x, self.model.cluster_prob, simMatrix, i)
                    loss_s = self.similarity_loss_batch(self.model.cluster_prob, simMatrix)
                else: 
                    loss_s = torch.tensor(0).to(self.device)
                # print('loss_f',loss_f)
                # print('loss_s',loss_s)
                # print('loss_mu',loss_mu)
                loss = loss_f + beta * loss_s + beta * kl_loss
                # loss = loss_f + self.args.beta * loss_s
                train_loss.append(loss.item())
                tl_f.append(loss_f.item())
                
                tl_s.append(loss_s.item())
                if (i+1) % 100==0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time()-time_now)/iter_count
                    left_time = speed*((self.args.train_epochs - epoch)*train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                
                loss.backward()
                model_optim.step()
                
                # if epoch % 10 == 0:
            # self.vis_linear_weight(epoch)
            
            train_loss = np.average(train_loss)
            train_loss_f = np.average(tl_f)
            train_loss_s = np.average(tl_s)
            vali_mse, vali_loss, vali_loss_f, vali_loss_s, vali_mae = self.vali(vali_data, vali_loader)
            test_mse, test_loss, test_loss_f, test_loss_s, test_mae = self.vali(test_data, test_loader)
            # print("prob", self.model.cluster_prob)

            print("Epoch: {0}, Steps: {1}, Cost time: {2:.3f} | Train Loss: {3:.7f} Vali Loss: {4:.7f} Test Loss: {5:.7f} Test MSE: {6:.3f} Test MAE: {7:.3f}".format(
                epoch + 1, train_steps, time.time()-epoch_time, train_loss, vali_loss, test_loss, test_mse, test_mae))
            
            """
            wandb.log({"Train_loss":train_loss, "Train_forecast_loss":train_loss_f ,"Train_similarity_loss": train_loss_s,
                "Vali_loss": vali_loss, "Vali_forecast_loss":vali_loss_f , "Vali_similarity_loss": vali_loss_s, "Vali_mse": vali_mse,
                    "Test_loss": test_loss ,"Test_forecast_loss": test_loss_f,"Test_similarity_loss":test_loss_s, "Test_mse": test_mse,
                    "Test_mae": test_mae, "Vali_mae": vali_mae,})
            # wandb.log({"Cluster_prob": wandb.Histogram(self.model.cluster_prob.detach().cpu().numpy())})
            """
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch+1, self.args)
            
        best_model_path = path+'/'+'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        state_dict = self.model.module.state_dict() if isinstance(self.model, DataParallel) else self.model.state_dict()
        torch.save(state_dict, path+'/'+'checkpoint.pth')
        
        return self.model

    def test(self, setting, save_pred = True, inverse = False):
        test_data, test_loader = self._get_data(flag='test')
        
        self.model.eval()
        
        preds = []
        trues = []
        metrics_all = []
        instance_num = 0
        
        with torch.no_grad():
            for i, (batch_x,batch_y) in enumerate(test_loader):
                pred, mu_y, true, kl_loss = self._process_one_batch(
                    test_data, batch_x, batch_y, inverse = self.args.inverse, if_update=False)
                batch_size = pred.shape[0]
                instance_num += batch_size
                batch_metric = np.array(metric(pred[:,-self.args.out_len:,-1:].detach().cpu().numpy(), true[:,-self.args.out_len:,-1:].detach().cpu().numpy())) * batch_size
                metrics_all.append(batch_metric)
                if (save_pred):
                    preds.append(pred.detach().cpu().numpy())
                    trues.append(true.detach().cpu().numpy())

        metrics_all = np.stack(metrics_all, axis = 0)
        metrics_mean = metrics_all.sum(axis = 0) / instance_num

        # result save
        folder_path = './results/' + setting +'/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe = metrics_mean
        print('mse:{}, mae:{}'.format(mse, mae))
        f = open("result0905.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{},rmse:{}, mape:{}, mspe:{}'.format(mse, mae, rmse, mape, mspe))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path+'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        if (save_pred):
            preds = np.concatenate(preds, axis = 0)
            trues = np.concatenate(trues, axis = 0)
            np.save(folder_path+'pred.npy', preds)
            np.save(folder_path+'true.npy', trues)
        return

    def _process_one_batch(self, dataset_object, batch_x, batch_y, inverse = False, if_update=False):
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        #x: [Batch, Input length, Channel]
        
        batch_size, input_length, channel = batch_x.shape

        outputs, mu_y, kl_loss = self.model(batch_x, if_update=if_update)
        # print('batch_y',batch_y)
        # print('outputs.shape',outputs.shape)
        # print('mu_y.shape',mu_y.shape)
        if inverse:
            outputs = dataset_object.inverse_transform(outputs)
            mu_y = dataset_object.inverse_transform(mu_y)
            batch_y = dataset_object.inverse_transform(batch_y)
        return outputs, mu_y, batch_y, kl_loss
    
    def _similarity_loss_batch(self, prob, batch_x):
        membership = self.concrete_bern(prob)  #[n_vars, n_clusters]
        # membership = prob
        temp_1 = torch.mm(membership.t(), self.simMatrix) 
        SAS = torch.mm(temp_1, membership)
        _SS = 1 - torch.mm(membership, membership.t())
        loss = -torch.trace(SAS) + torch.trace(torch.mm(_SS, self.simMatrix)) + membership.shape[0]
        ent_loss = (-prob * torch.log(prob + 1e-15)).sum(dim=-1).mean()
        return loss + ent_loss
    
    
    def _get_similarity_matrix(self, s_type):
        SimMatrixDict = np.load(f"temp_store/SimilarityMatrix_{self.args.data}.npy", allow_pickle=True).item()
        SimMatrix = SimMatrixDict[s_type]
        return SimMatrix
        
    
    def get_similarity_matrix(self, batch_x):
        sample = batch_x.squeeze(-1)  #[bsz, in_len]
        diff = sample.unsqueeze(1) - sample.unsqueeze(0)
        # Compute the Euclidean distance (squared)
        dist_squared = torch.sum(diff ** 2, dim=-1)  #[bsz, bsz]
        param = torch.max(dist_squared)
        euc_similarity = torch.exp(-5 * dist_squared /param )
        return euc_similarity.to(self.device) 

 
    def get_similarity_matrix_update(self,batch_data, sigma=5.0):
        """
        Compute the similarity matrix between different channels of a time series in a batch.
        The similarity is computed using the exponential function on the squared Euclidean distance
        between mean temporal differences of channels.
        
        Parameters:
            batch_data (torch.Tensor): Input data of shape (batch_len, seq_len, channel).
            sigma (float): Parameter controlling the spread of the Gaussian similarity function.
            
        Returns:
            torch.Tensor: Similarity matrix of shape (channel, channel).
        """
        batch_len, seq_len, num_channels = batch_data.shape
        similarity_matrix = torch.zeros((num_channels, num_channels), device=batch_data.device)

        # Compute point-by-point differences along the sequence length
        time_diffs = batch_data[:, 1:, :] - batch_data[:, :-1, :]  # Shape: (batch_len, seq_len-1, channel)
        
        # Compute mean of these differences over batch and sequence length
        channel_representations = time_diffs.mean(dim=(0, 1))  # Shape: (channel,)
        
        # Compute pairwise similarity
        for i in range(num_channels):
            for j in range(num_channels):
                diff = torch.norm(channel_representations[i] - channel_representations[j]) ** 2
                similarity_matrix[i, j] = torch.exp(-diff / (2 * sigma ** 2))

        return similarity_matrix.to(self.device)

    def get_window_similarity(self, dataset_object, batch_data, sigma=5.0):
        """
        自适应sigma版本的相似度计算 (基于中心点).
        Input: batch_data [B, seq_len, n_vars]
        Output: sim [B, seq_len, seq_len]
        """
        batch_data = dataset_object.inverse_transform(batch_data)
        # print('batch_data',batch_data)
        batch_size, seq_len, num_channels = batch_data.shape
        
        # (batch_size, seq_len, 1, channel) - (batch_size, 1, seq_len, channel)
        # 得到 (batch_size, seq_len, seq_len, channel)，表示两两时间步差值
        diffs = batch_data[:, :, None, :] - batch_data[:, None, :, :]
        
        # 计算平方欧氏距离 (batch_size, seq_len, seq_len)
        dist_sq = (diffs ** 2).sum(dim=-1)
        
        # 高斯相似度
        similarity_matrix = torch.exp(-dist_sq / (2 * sigma ** 2))
        
        return similarity_matrix.to(self.device, dtype=torch.float32)
    

    def similarity_loss_batch(self,
                          prob,
                          simMatrix,
                          use_hard=False,      # 是否使用 Gumbel/Concrete 采样作为 membership
                          temp=0.07,
                          beta_ent=0.1,        # 熵正则权重
                          eps=1e-8):
        """
        Robust similarity-based clustering loss (normalized).

        Inputs:
            prob: [B, N, K]  (soft assignments from your sinkhorn / linear logits)
            simMatrix: [B, N, N] (pairwise similarity between time steps; arbitrary scale)
        Returns:
            scalar loss_s (torch scalar), averaged over batch
        """
        device = self.device if hasattr(self, "device") else prob.device
        prob = prob.to(device)

        # ---- safe prob ----
        prob = torch.clamp(prob, min=1e-6, max=1.0 - 1e-6)
        # self.check_batch_inputs(prob,simMatrix)

        B, N, K = prob.shape

        # ---- membership ----
        if use_hard:
            # Gumbel-sigmoid sampling
            u = torch.empty_like(prob).uniform_(1e-6, 1.0 - 1e-6).to(device)
            gumbel = torch.log(u) - torch.log(1.0 - u)
            logits = torch.log(prob) - torch.log(1.0 - prob)
            membership = ((logits + gumbel) / temp).sigmoid()
            membership = torch.clamp(membership, min=1e-6, max=1.0 - 1e-6)
        else:
            membership = prob  # 推荐 soft

        membership_t = membership.transpose(1, 2)  # [B, K, N]

        # ---- normalize simMatrix safely ----
        sim = simMatrix.to(device)
        sim = torch.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)

        flat = sim.view(B, -1)
        min_b = flat.min(dim=1, keepdim=True).values.view(B, 1, 1)
        max_b = flat.max(dim=1, keepdim=True).values.view(B, 1, 1)
        denom = (max_b - min_b)

        # 避免分母过小：如果 denom < 1e-6，则退化成全零矩阵
        safe_denom = denom.clone()
        safe_denom[safe_denom < 1e-6] = 1.0
        sim_norm = (sim - min_b) / (safe_denom + eps)
        sim_norm = torch.clamp(sim_norm, 0.0, 1.0)

        # ---- compute core terms ----
        temp_1 = torch.bmm(membership_t, sim_norm)        # [B, K, N]
        SAS = torch.bmm(temp_1, membership)              # [B, K, K]

        SS = torch.bmm(membership, membership.transpose(1, 2))  # [B, N, N]
        SS = torch.clamp(SS, min=0.0, max=1.0)
        SS_comp = torch.clamp(1.0 - SS, min=0.0, max=1.0)

        trace_SAS = torch.diagonal(SAS, dim1=-2, dim2=-1).sum(-1)  # [B]
        trace_SS_sim = torch.diagonal(torch.bmm(SS_comp, sim_norm), dim1=-2, dim2=-1).sum(-1)  # [B]

        normalizer = float(N * N) + eps
        base_per_batch = (-trace_SAS + trace_SS_sim) / normalizer   # [B]

        # ---- entropy regularizer ----
        # 重新归一化 prob，保证是分布
        prob_safe = prob / (prob.sum(dim=-1, keepdim=True) + eps)
        ent = - (prob_safe * torch.log(prob_safe + eps)).sum(dim=-1)  # [B, N]
        ent_loss = ent.mean()                                        # scalar

        # ---- combine ----
        loss_per_batch = base_per_batch + beta_ent * ent_loss
        loss = loss_per_batch.mean()

        # ---- final check ----
        if torch.isnan(loss) or torch.isinf(loss):
            print("❌ NaN detected in similarity_loss_batch")
            print("trace_SAS:", trace_SAS)
            print("trace_SS_sim:", trace_SS_sim)
            print("ent_loss:", ent_loss)
            print("sim min/max:", min_b, max_b)
            raise ValueError("NaN/Inf in similarity_loss_batch")

        return loss

    def check_batch_inputs_verbose(self, batch_x, prob, simMatrix, batch_idx=None, eps=1e-8):
        """
        检查 batch 内的 prob 和 simMatrix 是否存在数值问题。
        如果发现异常，会打印出 batch_x, prob 和 simMatrix 数据。

        Args:
            batch_x: [B, ...] 原始输入数据
            prob: [B, N, K] soft assignments
            simMatrix: [B, N, N] similarity matrix
            batch_idx: 当前 batch 编号（可选）
        """
        B, N, K = prob.shape
        device = prob.device

        # ---- 检查 prob ----
        prob_nan = torch.isnan(prob).any(dim=(1,2))      # 哪些样本有 NaN
        prob_inf = torch.isinf(prob).any(dim=(1,2))      # 哪些样本有 Inf
        prob_sum = prob.sum(dim=-1)                      # [B, N]
        prob_bad_sum = ((prob_sum < eps) | torch.isnan(prob_sum) | torch.isinf(prob_sum)).any(dim=1)

        # ---- 检查 simMatrix ----
        sim_nan = torch.isnan(simMatrix).any(dim=(1,2))
        sim_inf = torch.isinf(simMatrix).any(dim=(1,2))
        sim_const = (simMatrix.max(dim=-1).values == simMatrix.min(dim=-1).values).all(dim=-1)  # 常数矩阵

        # ---- 汇总异常样本 ----
        bad_idx = []
        for i in range(B):
            issues = []
            if prob_nan[i]: issues.append("prob NaN")
            if prob_inf[i]: issues.append("prob Inf")
            if prob_bad_sum[i]: issues.append("prob sum≈0 or invalid")
            if sim_nan[i]: issues.append("sim NaN")
            if sim_inf[i]: issues.append("sim Inf")
            if sim_const[i]: issues.append("sim const")
            if issues:
                bad_idx.append((i, issues))

        # ---- 输出异常 ----
        if bad_idx:
            print(f"⚠️ Batch {batch_idx if batch_idx is not None else ''} 检测到异常样本:")
            for i, issues in bad_idx:
                print(f"  - 样本 {i}: {issues}")
                print(f"    batch_x[{i}]:\n{batch_x[i]}")
                print(f"    prob[{i}]:\n{prob[i]}")
                print(f"    simMatrix[{i}]:\n{simMatrix[i]}")
        # else:
        #     print(f"✅ Batch {batch_idx if batch_idx is not None else ''} 输入正常.")


        
    def concrete_bern(self, prob, temp = 0.07):
        random_noise = torch.empty_like(prob).uniform_(1e-10, 1 - 1e-10).to(self.device)
        random_noise = torch.log(random_noise) - torch.log(1.0 - random_noise)
        prob = torch.log(prob + 1e-10) - torch.log(1.0 - prob + 1e-10)
        prob_bern = ((prob + random_noise) / temp).sigmoid()
        return prob_bern
    
    
    def eval(self, setting, save_pred = True, inverse = False):
        # evaluate a saved model
        args = self.args
        data_set = Dataset_MTS(
            root_path=args.root_path,
            data_path=args.data_path,
            flag='test',
            size=[args.in_len, args.out_len],  
            data_split = args.data_split,
            scale = True,
            scale_statistic = args.scale_statistic,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False)
        
        self.model.eval()
        
        preds = []
        trues = []
        metrics_all = []
        instance_num = 0
        
        with torch.no_grad():
            for i, (batch_x,batch_y) in enumerate(data_loader):
                pred, mu_y, true, kl_loss = self._process_one_batch(
                    data_set, batch_x, batch_y, inverse, inverse = self.args.inverse, if_update=False)
                batch_size = pred.shape[0]
                instance_num += batch_size
                batch_metric = np.array(metric(pred[:,-self.args.out_len:,-1:].detach().cpu().numpy(), true[:,-self.args.out_len:,-1:].detach().cpu().numpy())) * batch_size
                metrics_all.append(batch_metric)
                if (save_pred):
                    preds.append(pred.detach().cpu().numpy())
                    trues.append(true.detach().cpu().numpy())

        metrics_all = np.stack(metrics_all, axis = 0)
        metrics_mean = metrics_all.sum(axis = 0) / instance_num

        # result save
        folder_path = './results/' + setting +'/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe = metrics_mean
        print('mse:{}, mae:{}'.format(mse, mae))

        np.save(folder_path+'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        if (save_pred):
            preds = np.concatenate(preds, axis = 0)
            trues = np.concatenate(trues, axis = 0)
            np.save(folder_path+'pred.npy', preds)
            np.save(folder_path+'true.npy', trues)
        return mae, mse, rmse, mape, mspe
