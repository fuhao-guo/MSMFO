"""Learn2Breath (Learn2Reg 2026) registration from Hu-Lab.
One moving/fixed CT pair per run. Given the inspiration (fixed) and expiration (moving) CT
of one subject, it generates ONE displacement field

Output: ``(3, X, Y, Z)`` float32 displacement field at the original input resolution
(the fixed/INSP grid), in voxel units.
Direction: values map the MOVING (EXP) image onto the FIXED (INSP) image, i.e. warping
``moving`` by the field aligns it to ``fixed``.

The container makes NO assumption about dataset layout, filenames, or naming conventions:
the caller passes three paths - fixed (INSP) CT, moving (EXP) CT, output - as the Docker
ENTRYPOINT arguments::

    <image>  /app/input/FIXED_INSP.nii.gz  /app/input/MOVING_EXP.nii.gz \
             /app/output/DISP.nii.gz
"""



import argparse
import os
import time
import warnings
from typing import Optional, Union
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, json
from scipy.ndimage import distance_transform_edt as edt
from pathlib import Path
from skimage import measure, morphology

warnings.filterwarnings("ignore")






def get_body_mask(fixed, cut=-300, ratio=0.8):
    mask = (fixed > cut)
    H, W, D = mask.shape
    mid_H = H // 2
    M_H = np.cumsum(mask, axis=0)
    M_H_rev = np.cumsum(mask[::-1, ...], axis=0)[::-1, ...]
    M_mix = np.empty_like(M_H)
    M_mix[:mid_H, ...] = M_H[:mid_H, ...]
    M_mix[mid_H:, ...] = M_H_rev[mid_H:, ...]
    masked_H = (M_mix <= 0.1)

    mid_H = W // 2
    M_H = np.cumsum(mask, axis=1)
    M_H_rev = np.cumsum(mask[:, ::-1, :], axis=1)[:,::-1, :]
    M_mix = np.empty_like(M_H)
    M_mix[:, :mid_H, :] = M_H[:, :mid_H, :]
    M_mix[:, mid_H:, :] = M_H_rev[:, mid_H:, :]
    masked_W = (M_mix <= 0.1)

    mid_H = D // 2
    M_H = np.cumsum(mask, axis=2)
    M_H_rev = np.cumsum(mask[:, :, ::-1], axis=2)[:, :, ::-1]
    M_mix = np.empty_like(M_H)
    M_mix[:, :, :mid_H] = M_H[:, :, :mid_H]
    M_mix[:, :, mid_H:] = M_H_rev[:, :, mid_H:]
    masked_D = (M_mix <= 0.1)

    masked_HWD_smooth = 1 - np.any([masked_H , masked_W , masked_D], axis=0).astype(np.float32)

    # selem = morphology.ball(radius=3)
    # masked_HWD_smooth = morphology.binary_opening(
    #     masked_HWD, selem
    # )
    labeled = measure.label(masked_HWD_smooth, connectivity=1)
    props = measure.regionprops(labeled)

    total_voxels = masked_HWD_smooth.sum()
    props_sorted = sorted(props, key=lambda p: p.area, reverse=True)
    body_mask = np.zeros_like(labeled, dtype=bool)
    cum_voxels = 0
    threshold = total_voxels * ratio
    for prop in props_sorted:
        body_mask[labeled == prop.label] = True
        cum_voxels += prop.area
        #print(cum_voxels, total_voxels)
        # 一旦覆盖 85% 就停止
        if cum_voxels >= threshold:
            break
    return body_mask.astype(np.float32)

def get_bone_mask(fixed, bodymask, cut=90):
    mask = (fixed > cut)
    bone_mask = np.all([bodymask, mask], axis=0).astype(np.float32)
    return bone_mask.astype(np.float32)


def get_lung_mask(fixed, bodymask, cut=-300, ratio=0.8):
    mask = (fixed > cut).astype(np.float32)
    lung_smooth = np.all([1-mask , bodymask], axis=0)  
    # 3D 结构元素（球形，半径 1~2）
    # selem = morphology.ball(radius=3)
    # lung_smooth = morphology.binary_opening(
    #     masked_lung, selem
    # )
    labeled = measure.label(lung_smooth, connectivity=1)
    props = measure.regionprops(labeled)
    total_lung_voxels = lung_smooth.sum()
    # 按面积从大到小排序
    props_sorted = sorted(props, key=lambda p: p.area, reverse=True)
    lung_mask = np.zeros_like(labeled, dtype=bool)
    cum_voxels = 0
    threshold = total_lung_voxels * ratio
    for prop in props_sorted:
        lung_mask[labeled == prop.label] = True
        cum_voxels += prop.area
        # 一旦覆盖 85% 就停止
        #print(cum_voxels, total_lung_voxels)
        if cum_voxels >= threshold:
            break
    #lung_mask = lung_mask.astype(np.float32)
    return lung_mask.astype(np.float32)


def get_lung_norm(fixed, bodymask, HU_MIN=-1000, HU_MAX=-300, NORM_MIN=0, NORM_MAX=1):
    data = np.clip(fixed, HU_MIN, HU_MAX)
    data = (data - HU_MIN) / (HU_MAX - HU_MIN)
    data = data * (NORM_MAX - NORM_MIN) + NORM_MIN
    return data.astype(np.float32) * bodymask

def get_full_norm(fixed, bodymask, HU_MIN=-1000, HU_MAX=300, NORM_MIN=0, NORM_MAX=1):
    data = np.clip(fixed, HU_MIN, HU_MAX)
    data = (data - HU_MIN) / (HU_MAX - HU_MIN)
    data = data * (NORM_MAX - NORM_MIN) + NORM_MIN
    return data.astype(np.float32) * bodymask

def get_DVF(disp_hr):
    """
    disp_hr: torch.Tensor (1,3,224,192,224) channel‑first GPU tensor
    return: numpy array (3,224,192,224), float32 【符合Learn2Reg输出规范】
    """
    # disp_hr: (B=1, C=3, X, Y, Z)
    dvf_np = disp_hr[0,...].detach().cpu().numpy()  # (3,224,192,224)
    dvf_np = dvf_np.astype(np.float32)
    return dvf_np

def validate_image(img: Union[torch.Tensor, np.ndarray], dtype=float) -> torch.Tensor:
    """Validate image input"""
    if isinstance(img, np.ndarray):
        img = torch.from_numpy(img.astype(dtype)).float()
    return img



def get_norm_mask(fixed):
    bodymask = get_body_mask(fixed, cut=-300, ratio=0.9)
    lungmask = get_lung_mask(fixed, bodymask, cut=-300, ratio=0.9)
    musclemask = np.all([1-lungmask, bodymask], axis=0)  
    mask = torch.cat([
        validate_image(lungmask).unsqueeze(0).unsqueeze(0),
        validate_image(bodymask).unsqueeze(0).unsqueeze(0),
        validate_image(musclemask).unsqueeze(0).unsqueeze(0)
        ], dim=0)
    
    lungnorm = get_lung_norm(fixed, bodymask)
    fullnorm = get_full_norm(fixed, bodymask)
    norm = torch.cat([
            validate_image(lungnorm).unsqueeze(0).unsqueeze(0),
            validate_image(fullnorm).unsqueeze(0).unsqueeze(0),
            ], dim=0)
    return norm, mask



def MINDSSC(img, radius=2, dilation=2, DEVICE='cpu'):
    # see http://mpheinrich.de/pub/miccai2013_943_mheinrich.pdf for details on the MIND-SSC descriptor
    # kernel size
    kernel_size = radius * 2 + 1
    # define start and end locations for self-similarity pattern
    six_neighbourhood = torch.Tensor([[0, 1, 1],
                                      [1, 1, 0],
                                      [1, 0, 1],
                                      [1, 1, 2],
                                      [2, 1, 1],
                                      [1, 2, 1]]).long()
    # squared distances
    dist = pdist_squared(six_neighbourhood.t().unsqueeze(0)).squeeze(0)
    # define comparison mask
    x, y = torch.meshgrid(torch.arange(6), torch.arange(6))
    mask = ((x > y).view(-1) & (dist == 2).view(-1))
    # build kernel
    idx_shift1 = six_neighbourhood.unsqueeze(1).repeat(1, 6, 1).view(-1, 3)[mask, :]
    idx_shift2 = six_neighbourhood.unsqueeze(0).repeat(6, 1, 1).view(-1, 3)[mask, :]
    mshift1 = torch.zeros(12, 1, 3, 3, 3).to(DEVICE)
    mshift1.view(-1)[torch.arange(12) * 27 + idx_shift1[:, 0] * 9 + idx_shift1[:, 1] * 3 + idx_shift1[:, 2]] = 1
    mshift2 = torch.zeros(12, 1, 3, 3, 3).to(DEVICE)
    mshift2.view(-1)[torch.arange(12) * 27 + idx_shift2[:, 0] * 9 + idx_shift2[:, 1] * 3 + idx_shift2[:, 2]] = 1
    rpad1 = nn.ReplicationPad3d(dilation)
    rpad2 = nn.ReplicationPad3d(radius)
    # compute patch-ssd
    ssd = F.avg_pool3d(rpad2(
        (F.conv3d(rpad1(img), mshift1, dilation=dilation) - F.conv3d(rpad1(img), mshift2, dilation=dilation)) ** 2),
                       kernel_size, stride=1)
    # MIND equation
    mind = ssd - torch.min(ssd, 1, keepdim=True)[0]
    mind_var = torch.mean(mind, 1, keepdim=True)
    mind_var = torch.clamp(mind_var, mind_var.mean().item() * 0.001, mind_var.mean().item() * 1000)
    mind /= mind_var
    mind = torch.exp(-mind)
    # permute to have same ordering as C++ code
    mind = mind[:, torch.Tensor([6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3]).long(), :, :, :]
    return mind

def pdist_squared(x):
    xx = (x**2).sum(dim=1).unsqueeze(2)
    yy = xx.permute(0, 2, 1)
    dist = xx + yy - 2.0 * torch.bmm(x.permute(0, 2, 1), x)
    dist[dist != dist] = 0
    dist = torch.clamp(dist, 0.0, torch.inf)
    return dist


def extract_features(
    img_fixed,
    img_moving,
    mind_r,
    mind_d,
    use_mask,
    mask_fixed,
    mask_moving,
    DEVICE,
    ):
    """Extract MIND and/or semantic nnUNet features"""
    # MIND features
    if use_mask:
        H,W,D = img_fixed.shape[-3:]
        #replicate masking
        avg3 = nn.Sequential(nn.ReplicationPad3d(1),nn.AvgPool3d(3,stride=1))
        avg3.to(DEVICE)
        mask = (avg3(mask_fixed.view(1,1,H,W,D).to(DEVICE))>0.9).float()
        _,idx = edt((mask[0,0,::2,::2,::2]==0).squeeze().cpu().numpy(),return_indices=True)
        fixed_r = F.interpolate((img_fixed[::2,::2,::2].to(DEVICE).reshape(-1)[idx[0]*D//2*W//2+idx[1]*D//2+idx[2]]).unsqueeze(0).unsqueeze(0),scale_factor=2,mode='trilinear')
        fixed_r.view(-1)[mask.view(-1)!=0] = img_fixed.to(DEVICE).reshape(-1)[mask.view(-1)!=0]
        mask = (avg3(mask_moving.view(1,1,H,W,D).to(DEVICE))>0.9).float()
        _,idx = edt((mask[0,0,::2,::2,::2]==0).squeeze().cpu().numpy(),return_indices=True)
        moving_r = F.interpolate((img_moving[::2,::2,::2].to(DEVICE).reshape(-1)[idx[0]*D//2*W//2+idx[1]*D//2+idx[2]]).unsqueeze(0).unsqueeze(0),scale_factor=2,mode='trilinear')
        moving_r.view(-1)[mask.view(-1)!=0] = img_moving.to(DEVICE).reshape(-1)[mask.view(-1)!=0]
        features_fix = MINDSSC(fixed_r.to(DEVICE),mind_r,mind_d,DEVICE).half()
        features_mov = MINDSSC(moving_r.to(DEVICE),mind_r,mind_d,DEVICE).half()
    else:
        img_fixed = img_fixed.unsqueeze(0).unsqueeze(0)
        img_moving = img_moving.unsqueeze(0).unsqueeze(0)
        features_fix = MINDSSC(img_fixed.to(DEVICE),mind_r,mind_d,DEVICE).half()
        features_mov = MINDSSC(img_moving.to(DEVICE),mind_r,mind_d,DEVICE).half()
    return features_fix, features_mov



def Smooth_loss(disp_sample, disp_lr_w=None):
    """
    平滑项：DVF梯度的L2范数
    (B,H,W,D,C)
    """
    dy = (disp_sample[:, 1:, :, :] - disp_sample[:, :-1, :, :])**2
    dx = (disp_sample[:, :, 1:, :] - disp_sample[:, :, :-1, :])**2
    dz = (disp_sample[:, :, :, 1:] - disp_sample[:, :, :, :-1])**2
    if disp_lr_w is not None:
        dy_w = torch.maximum(disp_lr_w[:, 1:, :, :], disp_lr_w[:, :-1, :, :])
        dx_w = torch.maximum(disp_lr_w[:, :, 1:, :], disp_lr_w[:, :, :-1, :])
        dz_w = torch.maximum(disp_lr_w[:, :, :, 1:], disp_lr_w[:, :, :, :-1])
        reg_loss = (dy*dy_w).mean() + (dx*dx_w).mean() + (dz*dz_w).mean()
    else:
        reg_loss = (dy).mean() + (dx).mean() + (dz).mean()
    return reg_loss



def DiceLoss(pred, target, epsilon=1e-8):
    """
    3D Dice Loss，适用于二值或多类掩码。
    输入:
        pred:   (B, C, D, H, W) 或 (B, D, H, W)，warp 后的 moving 标签（已 one-hot）
        target: (B, C, D, H, W) 或 (B, D, H, W)，fixed 标签（已 one-hot）
    """
    # 空间维度索引
    spatial_dims = (-3, -2, -1)
    # 计算交集和并集
    intersection = (pred * target).sum(dim=spatial_dims)
    union = pred.sum(dim=spatial_dims) + target.sum(dim=spatial_dims)
    # 逐类 Dice
    dice = (2.0 * intersection + epsilon) / (union + epsilon)
    # 平均 Dice，返回 Loss = 1 - Dice
    mean_dice = dice.mean()
    return 1.0 - mean_dice

def Lncc_loss(I, J, window=5, mask=None, epsilon=1e-8):
    """
    Mask-aware LNCC using conv3d.
    输入:
        I, J: (B, C, D, H, W)
        mask: (B, 1, D, H, W) 或 None
    """
    pad = window // 2
    B, C, D, H, W = I.shape
    n = window ** 3
    
    # 创建与通道数匹配的卷积核
    kernel = torch.ones(C, 1, window, window, window, device=I.device)
    conv = lambda x: F.conv3d(x, kernel, padding=pad, groups=C)
    if mask is not None:
        mask = mask.to(I.device).float()
        if mask.shape[1] != C:
            mask = mask.expand_as(I)  # 广播到 C 通道
        
        valid_count = conv(mask).clamp(min=epsilon)  # 每个窗口的有效像素数
        
        # ---- 关键：只统计 mask 内的像素 ----
        mu_I = conv(I * mask) / valid_count
        mu_J = conv(J * mask) / valid_count
        mu_I2 = conv(I * I * mask) / valid_count
        mu_J2 = conv(J * J * mask) / valid_count
        mu_IJ = conv(I * J * mask) / valid_count
    else:
        # 无 mask 时退化为标准 LNCC
        mu_I = conv(I) / n
        mu_J = conv(J) / n
        mu_I2 = conv(I * I) / n
        mu_J2 = conv(J * J) / n
        mu_IJ = conv(I * J) / n
    # 方差（clamp 防负数）
    var_I = torch.clamp(mu_I2 - mu_I ** 2, min=epsilon)
    var_J = torch.clamp(mu_J2 - mu_J ** 2, min=epsilon)
    cov_IJ = mu_IJ - mu_I * mu_J
    # NCC 限制在 [-1, 1]
    ncc = torch.clamp(cov_IJ / torch.sqrt(var_I * var_J), -1.0, 1.0)
    # ---- Loss 计算 ----
    if mask is not None:
        # 软加权：按窗口内 mask 覆盖率加权
        valid_ratio = valid_count / n  # 每个窗口的 mask 比例 ∈ [0, 1]
        weighted_ncc = (ncc * valid_ratio).sum() / (valid_ratio.sum() + epsilon)
        loss = 1.0 - weighted_ncc
    else:
        loss = 1.0 - ncc.mean()
    return loss


def Mse_loss(x, y, mask=None):
    # 计算每个体素的MSE
    sampled_cost = (x - y) ** 2  # 形状同x: [1, 12, 224, 192, 224]
    if mask is not None:
        mask = mask.to(x.device)
        # 利用广播机制，mask会自动扩展到12个通道
        sampled_cost = sampled_cost * mask
        # 只在mask非零区域求平均（更准确反映肺部重建/预测误差）
        mask_sum = mask.sum()
        if mask_sum > 0:
            loss_val = sampled_cost.sum() / (mask_sum + 1e-8)
        else:
            loss_val = torch.tensor(0.0, device=x.device, requires_grad=True)
    else:
        loss_val = sampled_cost.mean() 
    return loss_val



def coarse_alignment(
    img_fixed,
    img_moving,
    img_fixed_norm,
    img_moving_norm,
    img_fixed_mask,
    img_moving_mask,
    img_fixed_mask_lung,
    img_moving_mask_lung,
    g_displacements,
    kernel_size,
    alpha_weight,
    beta_weight,
    lambda_weight,
    window,
    DEVICE,
    lr,
    EPOCHS,
    grid_sp_adam,
    ):
    _, _, H, W, D = img_fixed.shape
    features_fix_smooth1 = F.avg_pool3d(img_fixed.to(DEVICE), kernel_size, stride=kernel_size) # 窗口， 步长
    features_mov_smooth1 = F.avg_pool3d(img_moving.to(DEVICE), kernel_size, stride=kernel_size)
    features_fix_smooth1_norm = F.avg_pool3d(img_fixed_norm.to(DEVICE), kernel_size, stride=kernel_size) # 窗口， 步长
    features_mov_smooth1_norm = F.avg_pool3d(img_moving_norm.to(DEVICE), kernel_size, stride=kernel_size)
    down_g_displacements = F.avg_pool3d(g_displacements.to(DEVICE), kernel_size, stride=kernel_size)
    _, _, SH, SW, SD = features_fix_smooth1.shape
    scale_all = torch.tensor ([H/SH, W/SW, D/SD]).view(1,3,1,1,1).to(DEVICE)
    down_g_displacements = down_g_displacements / scale_all
    patch_features_fix = F.avg_pool3d(features_fix_smooth1,grid_sp_adam,stride=grid_sp_adam)
    patch_features_mov = F.avg_pool3d(features_mov_smooth1,grid_sp_adam,stride=grid_sp_adam)
    patch_features_fix_norm = F.avg_pool3d(features_fix_smooth1_norm,grid_sp_adam,stride=grid_sp_adam)
    patch_features_mov_norm = F.avg_pool3d(features_mov_smooth1_norm,grid_sp_adam,stride=grid_sp_adam)
    disp_lr = F.interpolate(down_g_displacements, size=(SH // grid_sp_adam, SW // grid_sp_adam, SD // grid_sp_adam),
                            mode='trilinear', align_corners=False)
    patch_img_fixed_mask = F.interpolate(img_fixed_mask.to(DEVICE), size=(SH // grid_sp_adam, SW // grid_sp_adam, SD // grid_sp_adam), mode='nearest')
    patch_img_moving_mask = F.interpolate(img_moving_mask.to(DEVICE), size=(SH // grid_sp_adam, SW // grid_sp_adam, SD // grid_sp_adam), mode='nearest')
    patch_img_fixed_mask_lung = F.interpolate(img_fixed_mask_lung.to(DEVICE), size=(SH // grid_sp_adam, SW // grid_sp_adam, SD // grid_sp_adam), mode='nearest')
    patch_img_moving_mask_lung = F.interpolate(img_moving_mask_lung.to(DEVICE), size=(SH // grid_sp_adam, SW // grid_sp_adam, SD // grid_sp_adam), mode='nearest')
    net = nn.Sequential(
                        nn.Conv3d(3, 1, (SH // grid_sp_adam, SW // grid_sp_adam, SD // grid_sp_adam), bias=False)
                        )
    net[0].weight.data[:] = disp_lr.float().data / grid_sp_adam
    net.to(DEVICE)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    grid0 = F.affine_grid(torch.eye(3, 4).unsqueeze(0).to(DEVICE) ,
                        (1, 1, SH // grid_sp_adam, SW // grid_sp_adam, SD // grid_sp_adam),
                        align_corners=False)

    for iter in range(EPOCHS):
        optimizer.zero_grad()
        opt_vec = net[0].weight
        for _ in range(kernel_size//2):
            opt_vec = F.avg_pool3d(opt_vec, 3, stride=1, padding=1)
        disp_sample = opt_vec.permute(0, 2, 3, 4, 1)
        scale = torch.tensor([(SH // grid_sp_adam - 1) / 2, (SW // grid_sp_adam - 1) / 2,
                            (SD // grid_sp_adam - 1) / 2]).unsqueeze(0).to(DEVICE) 
        grid_disp = grid0.view(-1, 3).float() + ((disp_sample.view(-1, 3)) / scale).flip(1).float()
        patch_mov_sampled = F.grid_sample(patch_features_mov.float(),
                            grid_disp.view(1, SH // grid_sp_adam, SW // grid_sp_adam,
                                            SD // grid_sp_adam, 3), align_corners=False,
                            mode='bilinear')
        patch_mov_sampled_norm = F.grid_sample(patch_features_mov_norm.float(),
                                    grid_disp.view(1, SH // grid_sp_adam, SW // grid_sp_adam,
                                                    SD // grid_sp_adam, 3), align_corners=False,
                                    mode='bilinear')
        patch_mov_sampled_mask_lung = F.grid_sample(patch_img_moving_mask_lung.float(),
                                    grid_disp.view(1, SH // grid_sp_adam, SW // grid_sp_adam,
                                                    SD // grid_sp_adam, 3), align_corners=False,
                                    mode='nearest')
        
        reg_loss = Smooth_loss(disp_sample)
        mse_loss = Mse_loss(patch_mov_sampled, patch_features_fix, mask=patch_img_fixed_mask+patch_img_fixed_mask_lung)
        dice_Loss = DiceLoss(patch_img_fixed_mask_lung, patch_mov_sampled_mask_lung)
        lncc_loss = Lncc_loss(patch_features_fix_norm, patch_mov_sampled_norm, window, mask=patch_img_fixed_mask)
        loss = mse_loss +  alpha_weight * dice_Loss + beta_weight * lncc_loss + lambda_weight * reg_loss
        loss.backward()    
        optimizer.step()
        print("iter %d, loss: %.4f, mse_loss: %.4f, dice_Loss: %.4f, lncc_loss: %.4f, reg_loss: %.4f" % (
            iter, loss.item(), mse_loss.item(), dice_Loss.item(), lncc_loss.item(), reg_loss.item()), end='\r')
    fitted_grid = disp_sample.detach().permute(0, 4, 1, 2, 3)
    disp_hr = F.interpolate(fitted_grid * grid_sp_adam, size=(SH, SW, SD), mode='trilinear',
                                            align_corners=False)
    disp_hr = F.interpolate(disp_hr * scale_all, size=(H, W, D), mode='trilinear',
                                                align_corners=False)
    for _ in range(kernel_size//2):
        disp_hr = F.avg_pool3d(disp_hr, 3, stride=1, padding=1)
    torch.cuda.empty_cache()
    return disp_hr









# --------------------------------------------------------------------------- #
# Single-pair registration
# --------------------------------------------------------------------------- #
def register(fixed_insp, 
             moving_exp, 
             output):
    """Register moving (EXP) -> fixed (INSP) .
    Args:
        fixed_insp: path to the fixed inspiration CT NIfTI file.
        moving_exp: path to the moving expiration CT NIfTI file.
        output: path for the composed, original-resolution displacement field.
        
    Returns:
        dict with basic diagnostics about the produced field.
    """
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: {}".format(DEVICE), flush=True)

    # param
    mind_r=2
    mind_d=2
    use_mask=True 
    coarse_kernel_size_list = [4, 2, 1]
    alpha_weight=1.0
    beta_weight=1.0
    lambda_weight=1.25
    window=5
    lr = 0.1
    EPOCHS = 300
    grid_sp_adam=2

    fixed_nii = nib.load(str(fixed_insp))
    moving_nii = nib.load(str(moving_exp))
    fixed = fixed_nii.get_fdata(dtype=np.float32)
    moving = moving_nii.get_fdata(dtype=np.float32)
    fullres_spacing = tuple(float(s) for s in fixed_nii.header.get_zooms()[:3])
    affine = fixed_nii.affine
    H, W, D = fixed.shape
    fixed_norm, fixed_mask = get_norm_mask(fixed)
    moving_norm, moving_mask = get_norm_mask(moving)

    torch.cuda.synchronize()
    
    features_fix2, features_mov2 = extract_features(fixed_norm[[0],...].squeeze(0).squeeze(0),
                                                    moving_norm[[0],...].squeeze(0).squeeze(0),
                                                    mind_r,
                                                    mind_d,
                                                    use_mask,
                                                    fixed_mask[[1],...].squeeze(0).squeeze(0),
                                                    moving_mask[[1],...].squeeze(0).squeeze(0),
                                                    DEVICE) # torch.Size([1, 12, 224, 192, 224])
    features_fix_lung = features_fix2 * fixed_mask[[1],...].squeeze(0).squeeze(0).to(DEVICE)
    features_mov_lung = features_mov2 * moving_mask[[1],...].squeeze(0).squeeze(0).to(DEVICE)
    lung_displacements = torch.zeros((1, 3, H, W, D), dtype=torch.float32).to(DEVICE)

    for kernel_size in coarse_kernel_size_list:
        lung_displacements = coarse_alignment(
            features_fix_lung,
            features_mov_lung,
            fixed_norm[[0],...],
            moving_norm[[0],...],
            fixed_mask[[1],...],
            moving_mask[[1],...],
            fixed_mask[[0],...],
            moving_mask[[0],...],
            lung_displacements,
            kernel_size,
            alpha_weight,
            beta_weight,
            lambda_weight,
            window,
            DEVICE,
            lr,
            EPOCHS,
            grid_sp_adam)
    #
    lung_displacements = coarse_alignment(
            features_fix_lung,
            features_mov_lung,
            fixed_norm[[0],...],
            moving_norm[[0],...],
            fixed_mask[[1],...],
            moving_mask[[1],...],
            fixed_mask[[0],...],
            moving_mask[[0],...],
            lung_displacements,
            1,
            alpha_weight,
            beta_weight,
            lambda_weight,
            window,
            DEVICE,
            lr,
            60,
            1)

    torch.cuda.empty_cache()
    disp_out = get_DVF(lung_displacements)
    save_disp(output, disp_out, affine=affine, spacing=fullres_spacing)




def save_disp(path, field_ch_first, affine, spacing):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(field_ch_first.astype(np.float32), affine)
    image.header["pixdim"][1:4] = [float(s) for s in spacing]
    nib.save(image, str(path))





def parse_args():
    parser = argparse.ArgumentParser(
        description="registration of one moving(EXP)/fixed(INSP) CT pair.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="example:\n  infer_convexadam.py fixed_insp.nii.gz moving_exp.nii.gz disp.nii.gz",
    )
    parser.add_argument("fixed_insp", help="Fixed inspiration CT NIfTI (path). Drives the registration.")
    parser.add_argument("moving_exp", help="Moving expiration CT NIfTI (path). Drives the registration.")
    parser.add_argument("output", help="Output displacement field (.nii.gz), original resolution.")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    for label, path in (("fixed_insp", args.fixed_insp), ("moving_exp", args.moving_exp)):
        if not os.path.exists(path):
            raise FileNotFoundError("{} not found: {}".format(label, path))

    register(
        fixed_insp=args.fixed_insp,
        moving_exp=args.moving_exp,
        output=args.output
    )
    t1 = time.time()
    case_time = t1 - t0
    print('case time: ', case_time)

if __name__ == "__main__":
    main()
