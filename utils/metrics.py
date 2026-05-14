import numpy as np

import torch
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

def RSE(pred, true):
    return np.sqrt(np.sum((true-pred)**2)) / np.sqrt(np.sum((true-true.mean())**2))

def CORR(pred, true):
    u = ((true-true.mean(0))*(pred-pred.mean(0))).sum(0) 
    d = np.sqrt(((true-true.mean(0))**2*(pred-pred.mean(0))**2).sum(0))
    return (u/d).mean(-1)

def MAE(pred, true):
    return np.mean(np.abs(pred-true))

def MSE(pred, true):
    return np.mean((pred-true)**2)

def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))

def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))

def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    
    return mae,mse,rmse,mape,mspe


def MSE_dim(pred, true):
    return np.mean((pred-true)**2, axis=(0,1))

def rainfall_phase_integrity(y_true, y_pred, threshold=0.1, alpha=0.4, beta=0.3, gamma=0.3, tau=10.0):
    """
    Compute Rainfall Phase Integrity (RPI) metric using DTW for alignment.

    Args:
        y_true (torch.Tensor): [T] true rainfall sequence
        y_pred (torch.Tensor): [T] predicted rainfall sequence
        threshold (float): rainfall threshold to define rainy duration
        alpha, beta, gamma (float): weights for align, intensity, duration
        tau (float): scaling factor for DTW-based alignment score

    Returns:
        RPI score (float), range [0,1], higher is better
    """

    # 保证输入为1D向量 + 转换为 numpy
    y_true = y_true.view(-1).cpu().numpy()
    y_pred = y_pred.view(-1).cpu().numpy()

    # ---------- 1. 相位对齐分数 (A_align) ----------
    # 使用 DTW 计算时间序列的相似度，允许时间错位匹配
    # DTW 距离越小，说明预测与真实的降雨过程在时间上越接近
    distance, _ = fastdtw(y_true, y_pred, dist=euclidean)
    # 转换为分数，范围 [0,1]，距离越小分数越接近 1
    A_align = torch.exp(torch.tensor(-distance / tau)).item()  

    # ---------- 2. 强度匹配分数 (A_intensity) ----------
    # 衡量预测的最大降雨量是否与真实接近
    # 公式: 1 - |Pmax - Phat_max| / Pmax
    P_max = max(y_true.max(), 1e-6)  # 避免除零
    P_hat_max = y_pred.max()
    A_intensity = 1 - abs(P_max - P_hat_max) / P_max
    A_intensity = max(0.0, A_intensity)  # 保证分数不为负

    # ---------- 3. 持续性匹配分数 (A_duration) ----------
    # 衡量预测的降雨持续时间是否与真实一致
    # 定义：雨量 > threshold 的时刻数为持续时间
    D = (y_true > threshold).sum()
    D_hat = (y_pred > threshold).sum()
    if D > 0:
        A_duration = 1 - abs(D - D_hat) / D
        A_duration = max(0.0, A_duration)  # 保证分数不为负
    else:
        # 如果真实无雨，预测也无雨则给满分，否则为0
        A_duration = 1.0 if D_hat == 0 else 0.0

    # ---------- 4. 综合指标 RPI ----------
    # RPI = α*A_align + β*A_intensity + γ*A_duration
    RPI = alpha * A_align + beta * A_intensity + gamma * A_duration
    return RPI