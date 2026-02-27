"""
Evaluation metrics for medical image translation
"""
import torch
import torch.nn.functional as F
from typing import Tuple
import numpy as np


def calculate_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio
    
    Args:
        pred: Predicted image tensor
        target: Target image tensor
        max_val: Maximum pixel value
    
    Returns:
        PSNR value in dB
    """
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return float('inf')
    psnr = 20 * np.log10(max_val) - 10 * torch.log10(mse)
    return psnr.item()


def calculate_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    """
    Calculate Structural Similarity Index
    
    Args:
        pred: Predicted image tensor
        target: Target image tensor
        window_size: Size of Gaussian window
    
    Returns:
        SSIM value
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    mu1 = F.avg_pool3d(pred, window_size, stride=1, padding=window_size // 2)
    mu2 = F.avg_pool3d(target, window_size, stride=1, padding=window_size // 2)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool3d(pred ** 2, window_size, stride=1, padding=window_size // 2) - mu1_sq
    sigma2_sq = F.avg_pool3d(target ** 2, window_size, stride=1, padding=window_size // 2) - mu2_sq
    sigma12 = F.avg_pool3d(pred * target, window_size, stride=1, padding=window_size // 2) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def calculate_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Calculate Mean Absolute Error"""
    return F.l1_loss(pred, target).item()


def calculate_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Calculate Mean Squared Error"""
    return F.mse_loss(pred, target).item()


def calculate_ncc(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Calculate Normalized Cross-Correlation
    
    Args:
        pred: Predicted image tensor
        target: Target image tensor
    
    Returns:
        NCC value
    """
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    
    pred_mean = pred_flat.mean(dim=1, keepdim=True)
    target_mean = target_flat.mean(dim=1, keepdim=True)
    
    pred_centered = pred_flat - pred_mean
    target_centered = target_flat - target_mean
    
    numerator = (pred_centered * target_centered).sum(dim=1)
    denominator = torch.sqrt(
        (pred_centered ** 2).sum(dim=1) * (target_centered ** 2).sum(dim=1)
    )
    
    ncc = numerator / (denominator + 1e-8)
    return ncc.mean().item()


def evaluate_metrics(
    pred: torch.Tensor,
    target: torch.Tensor
) -> dict:
    """
    Calculate all evaluation metrics
    
    Args:
        pred: Predicted image tensor (B, C, D, H, W)
        target: Target image tensor (B, C, D, H, W)
    
    Returns:
        Dictionary of metric names and values
    """
    return {
        'psnr': calculate_psnr(pred, target),
        'ssim': calculate_ssim(pred, target),
        'mae': calculate_mae(pred, target),
        'mse': calculate_mse(pred, target),
        'ncc': calculate_ncc(pred, target)
    }
