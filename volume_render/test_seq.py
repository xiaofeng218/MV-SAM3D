import os
import sys
import time
import json
import glob
import torch
from torch import nn
import torch.nn.functional as F
import math
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from IPython import display

# Data structures and functions for rendering
from pytorch3d.structures import Volumes
from pytorch3d.renderer import (
    FoVPerspectiveCameras, 
    VolumeRenderer,
    NDCMultinomialRaysampler,
    EmissionAbsorptionRaymarcher,
    VolumeSampler,
    look_at_rotation,
    ray_bundle_to_ray_points
)
from pytorch3d.transforms import so3_exp_map, rotation_6d_to_matrix, quaternion_to_matrix, matrix_to_rotation_6d

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.structures import Volumes
from pytorch3d.renderer import FoVPerspectiveCameras
from pytorch3d.transforms import (
    quaternion_to_matrix, 
    matrix_to_rotation_6d, 
    rotation_6d_to_matrix,
    matrix_to_quaternion
)

# obtain the utilized device
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
else:
    device = torch.device("cpu")

render_size = 128
data = torch.load("volume_render/voxel_attn_data.pt", map_location=device)
coords = data['coords']    # (N, 3)
fov = data['fov'] # 需要进行图片裁剪后获得的fov角
#all_view_poses = data['all_view_poses'][:max_view_num]
max_view_num = len(data['volume_regist_dicts']) 
volume_regist_dicts = data['volume_regist_dicts'][:max_view_num]
all_view_poses = [data['first_view_pose'].copy() for _ in range(max_view_num)]

weights = torch.stack([regist_dict["weight"] for regist_dict in volume_regist_dicts])
masks = torch.stack([regist_dict["mask"] for regist_dict in volume_regist_dicts])
pts = torch.stack([regist_dict["pts"] for regist_dict in volume_regist_dicts])
uv = torch.stack([regist_dict["pos"] for regist_dict in volume_regist_dicts])
pts = F.interpolate(
            pts, 
            size=(render_size, render_size), 
            mode='bilinear', 
            align_corners=True
        ) # (B, 3, H, W)
depths = pts[:, 2,...].to(device)
masks = F.interpolate(
    masks.unsqueeze(1).float(), # 必须先转为 float
    size=(render_size, render_size), 
    mode='nearest' # 使用 nearest 可以保持掩码的二值性（0 或 1），不会产生中间模糊值
).squeeze(1) # (B, H, W)
masks = (masks > 0.1).to(device)

class VolumeModel(nn.Module):
    def __init__(self, raymarcher, raysampler, coords, 
                 weights, # [num_view, N]
                 num_view,
                 init_poses=None, # [num_view], dict
                 extent=1.0, grid_size=64, fov=60, render_size=128):
        super().__init__()
        self.device = coords.device
        self.grid_size = grid_size
        self.base_extent = extent
        self.fov = fov
        self._raymarcher = raymarcher
        self._raysampler = raysampler
        self.num_view = num_view
        self.render_size = render_size


        init_quats = torch.cat([pose['rotation'] for pose in init_poses], dim=0).to(self.device) if init_poses is not None else None
        init_Ts = torch.cat([pose['translation'] for pose in init_poses], dim=0).to(self.device) if init_poses is not None else None
        init_s = init_poses[0]['scale'].squeeze(0).to(self.device) if init_poses is not None else None

        self.init_poses = init_poses

        # 1. 静态数据存储 (Buffer)
        self.register_buffer("raw_coords", (((coords + 0.5) / grid_size) - 0.5) * extent)
        self.coords = None
        densities = torch.ones(weights.shape[-1], device=self.device) * 0.5
        density_grid, feature_grid = self._init_static_grids(coords, densities, weights)
        self.register_buffer("density_grid", density_grid)
        self.register_buffer("feature_grid", feature_grid)

        # 2. 优化参数：旋转 (R) - 6D 表示
        # 这决定了相机从哪个角度看物体
        if init_quats is not None:
            init_quats = torch.as_tensor(init_quats, dtype=torch.float32, device=self.device)
            rot_mat = quaternion_to_matrix(init_quats)
            rot_6d_init = matrix_to_rotation_6d(rot_mat)
        else:
            rot_6d_init = torch.tensor([[1, 0, 0, 0, 1, 0]], dtype=torch.float32).repeat(num_view, 1)
        self.rot_6d = nn.Parameter(rot_6d_init.to(self.device)) # [N, 6]

        # 3. 核心修改点：优化距离 (dist) 而非位移向量 (T)
        # 使用 log 空间进行优化，确保距离始终为正
        # if init_dists is None:
        #     init_dists = torch.tensor([2.0]*num_view).unsqueeze(-1)
        # self.log_dist = nn.Parameter(torch.log(init_dists, device=self.device)) # [N]

        if init_Ts is None:
            init_Ts = torch.tensor([[0, 0, 2.0]], device=self.device).repeat(num_view, 1)
        self.T = nn.Parameter(init_Ts.clone()) # [N, 3]

        # 4. 优化参数：三维缩放 (Scale)
        if init_s is not None:
            self.s_base = torch.as_tensor(init_s, dtype=torch.float32)
            if self.s_base.ndim == 0: 
                self.s_base = self.s_base.repeat(3).to(self.device)
        else: 
            self.s_base = torch.ones(3, dtype=torch.float32).to(self.device)
        self.log_scale = nn.Parameter(torch.zeros(1)) # [1]

    def _init_static_grids(self, coords, densities, weights):
        density_grid = torch.zeros((self.num_view, 1, self.grid_size, self.grid_size, self.grid_size), device=self.device)
        feature_grid = torch.zeros((self.num_view, 1, self.grid_size, self.grid_size, self.grid_size), device=self.device)
        ix, iy, iz = coords[:, 0].long(), coords[:, 1].long(), coords[:, 2].long()
        density_grid[:, 0, iz, iy, ix] = densities.to(self.device).expand(self.num_view, -1)

        feature_grid[:, 0, iz, iy, ix] = weights.to(self.device) # (N, 1, x, y ,z)
        return density_grid, feature_grid

    def get_current_volumes(self):
        scale = torch.exp(self.log_scale) * self.s_base
        current_extent = self.base_extent * scale
        current_voxel_size = current_extent / self.grid_size
        self.coords = self.raw_coords * scale
        return Volumes(
            densities=self.density_grid,
            features=self.feature_grid,
            voxel_size=current_voxel_size.unsqueeze(0).expand(self.num_view, -1) 
        )

    def get_camera(self):
        # 1. 获取当前优化的旋转
        R = rotation_6d_to_matrix(self.rot_6d)
        
        # 2. 获取当前优化的距离，并构造 T
        # 核心逻辑：T = [0, 0, dist] 保证相机中心始终对准世界坐标原点（物体中心）
        # dist = torch.exp(self.log_dist)
        # T = torch.zeros((self.num_view, 3), device=self.device)
        # T[:, 2] = dist

        T = self.T
        dist = torch.norm(T, dim=-1) # TODO：注意：计算dist的部分以及计算znear、zfar的部分要重新考虑

        # 3. 动态计算 znear/zfar
        scale_val = (torch.exp(self.log_scale) * self.s_base).max().item()
        current_half_max_extent = (self.base_extent * scale_val) / 2.0
        
        # 边界保护
        znear = max(0.1, torch.min(dist).item() - current_half_max_extent - 0.5)
        zfar = torch.max(dist).item() + current_half_max_extent + 0.5

        cameras = FoVPerspectiveCameras(
            device=self.device, R=R, T=T, fov=self.fov * 180 / torch.pi, znear=znear, zfar=zfar, 
        )

        return cameras

    def forward(self):
        cameras = self.get_camera()
        volume = self.get_current_volumes()

        # 1. 实例化采样器
        volumetric_function = VolumeSampler(volume)

        # 2. 生成射线束 (包含 origins, directions, lengths) TODO
        ray_bundle = self._raysampler(cameras=cameras, volumetric_function=volumetric_function, min_depth=cameras.znear[0], max_depth=cameras.zfar[0]) 

        # 3. 采样得到每条射线上采样点的密度和特征
        rays_densities, rays_features = volumetric_function(
            ray_bundle=ray_bundle, cameras=cameras,
        ) # rays_features: (num_view, H, W, P, num_view)

        # --- 修改部分：渲染期望深度 (Expected Depth) ---
        lengths = ray_bundle.lengths.unsqueeze(-1) # [B, H, W, n_pts, 1]
        
        directions = ray_bundle.directions # # [B, H, W, 3]
        B, H, W, _ = directions.shape
        directions = torch.matmul(directions.view(B, -1, 3), cameras.R).view(B, H, W, 3)
        dir_norm = torch.norm(directions, dim=-1, keepdim=True)
        cos_theta = (directions[..., 2:3] / (dir_norm + 1e-8)).unsqueeze(-1).detach() # [B, H, W, 1, 1]
        depth = lengths * cos_theta # [B, H, W, n_pts, 1]

        view_dependent_features = torch.cat([rays_features, depth], dim=-1) # [B, H, W, n_pts, 2]
    
        # 直接复用 raymarcher 的 forward 逻辑
        # 得到的 depth_render 的前 1 个通道就是期望深度
        images = self._raymarcher(
            rays_densities=rays_densities,
            rays_features=view_dependent_features
        )
        features = images[..., 0] # [N, H, W]
        depth_map = images[..., 1] # [N, H, W]
        alpha = images[..., 2] # [N, H, W]

        render_cam = cameras.transform_points_screen(self.coords, image_size=(self.render_size, self.render_size))
        render_uv = torch.stack([render_cam[..., 1], render_cam[..., 0]], dim=-1) / self.render_size

        return features, alpha, depth_map, render_uv
    
    def get_object_pose(self):
        """
        object_center: crop 后的物体中心在原图片中的位置（相对中心的位置，并除以原图片大小）
        返回当前物体相对于相机的位姿 (R, T, S)
        R: 四元数 (Quaternion) [w, x, y, z]
        T: 位移向量 (Translation) [x, y, z]
        S: 缩放向量 (Scale) [sx, sy, sz]
        """
        with torch.no_grad():
            # 1. 旋转 (Rotation): 6D -> Matrix -> Quaternion
            # self.rot_6d 形状为 [6] -> 增加 batch 维 -> 转换 -> 变回矩阵
            R_mat = rotation_6d_to_matrix(self.rot_6d) # [N, 3, 3]

            # PyTorch3D 的 matrix_to_quaternion 返回 [w, x, y, z] 格式
            quat = matrix_to_quaternion(R_mat) # [N, 4]

            # 2. 位移 (Translation): [0, 0, dist]
            # 根据 get_camera 逻辑，相机看向原点，距离为 dist
            # 在 PyTorch3D 相机坐标系中，这对应于物体在相机前方 dist 距离处
            # dist = torch.exp(self.log_dist) # [N]

            T = self.T
        
            # 3. 缩放 (Scale): exp(log_scale)
            S = torch.exp(self.log_scale) * self.s_base # [3]
        
        for view_index in range(len(self.init_poses)):
            self.init_poses[view_index]['rotation'] = quat[view_index].detach().cpu().numpy()
            self.init_poses[view_index]['translation'] = T[view_index].detach().cpu().numpy()
            self.init_poses[view_index]['scale'] = S.detach().cpu().numpy()

        return self.init_poses
    
class VolumeOptimizer:
    def __init__(
        self,
        coords,
        weights,
        init_poses,
        init_fov,
        grid_size = 64,
        extent = 1.0,  # 物体在世界坐标系中的总边长
        render_size = 128, # 渲染图像的分辨率
    ):        
        self.device = coords.device

        num_view = len(init_poses)

        # --- 实例化 Raysampler ---
        # 建议的设置方式
        raysampler = NDCMultinomialRaysampler(
            image_width=render_size,
            image_height=render_size,
            n_pts_per_ray=512,  # 归一化场景下 128 点已经非常精细了
            min_depth=0.1,     # 设为一个很小的正数，防止除零
            max_depth=3.0,      # 既然深度不超 1 太多，设为 1.5 足够覆盖整个归一化空间
        ).to(self.device)

        # 2) Instantiate the raymarcher.
        # Here, we use the standard EmissionAbsorptionRaymarcher 
        # which marches along each ray in order to render
        # each ray into a single 3D color vector 
        # and an opacity scalar.
        raymarcher = EmissionAbsorptionRaymarcher().to(self.device)

        self.weights = weights.unsqueeze(-1)
        
        self.model = VolumeModel(raymarcher, raysampler, coords, weights, num_view=num_view, init_poses=init_poses, extent=extent, grid_size=grid_size, fov=init_fov, render_size=render_size).to(self.device)

        # Create an optimizer. Here we are using Adam and we pass in the parameters of the model
        self.optimizer = torch.optim.Adam([
            {'params': [self.model.rot_6d], 'lr': 0.01},
            #{'params': [self.model.log_dist], 'lr': 0.05},
            {'params': [self.model.T], 'lr': 0.01},
            {'params': [self.model.log_scale], 'lr': 0.01},
        ])
        self.model.train()

        self.w_mask = 0.0    # 监督形状
        self.w_depth = 0.0  # 监督空间位置（通常重要性最高）
        self.w_score = 0.0   # 最大化特征分数的权重
        self.w_uv = 20.0 # 位置损失
        self.w_reg_mag = 0.0    # 尺度大小权重（防止无限放大/缩小）
        self.w_smooth_1st = 0.0  # 相邻帧运动不要太剧烈
        self.w_smooth_2nd = 0.0  # 速度不要变化太大
    
    def dice_loss(self, pred, target, smooth=1e-6):
        """
        支持 Batch 运算的 Dice Loss
        Args:
            pred: (B, ...) 预测值
            target: (B, ...) 标签值
        """
        # 1. 获取 Batch Size
        batch_size = pred.shape[0]

        # 2. 将每个样本的空间维度展平 (B, -1)
        # 这样无论输入是 (B, H, W) 还是 (B, C, D, H, W) 都能通用
        p = pred.view(batch_size, -1)
        t = target.view(batch_size, -1)

        # 3. 在维度 1 (空间维度) 上求和，保留维度 0 (Batch 维度)
        intersection = (p * t).sum(dim=1)
        union = p.sum(dim=1) + t.sum(dim=1)

        # 4. 计算每个样本的 Dice 系数
        # dice 形状为 (B,)
        dice = (2. * intersection + smooth) / (union + smooth)

        # 5. 返回整个 Batch 的平均 Loss
        return (1 - dice).mean()

    def smoothness_loss(self, params):
        """
        计算参数在维度 0 上的平滑损失
        params: [N, D]
        """
        if params.shape[0] < 2:
            return torch.tensor(0.0).to(params.device)

        # --- 一阶平滑 (Velocity) ---
        # 计算相邻两帧的差值: [N-1, D]
        diff_1st = params[1:] - params[:-1]
        loss_1st = torch.mean(torch.abs(diff_1st))

        # --- 二阶平滑 (Acceleration) ---
        if params.shape[0] > 2:
            # 计算二阶差分 (Laplacian): [N-2, D]
            diff_2nd = params[2:] - 2 * params[1:-1] + params[:-2]
            loss_2nd = torch.mean(torch.abs(diff_2nd))
        else:
            loss_2nd = 0.0

        return loss_1st, loss_2nd

    def get_pose(self, mask, depth, uv, freeze_scale=False):
        if freeze_scale:
            self.model.log_scale.requires_grad = False
        else:
            self.model.log_scale.requires_grad = True
    
        for i in range(301):
            self.optimizer.zero_grad()

            render_feature, render_mask, render_depth, render_uv = self.model()

            # --- 1. Mask 监督 (BCE 或 MSE) ---
            # 确保 gt_mask 形状与 pred_mask 一致
            loss_mask = self.dice_loss(render_mask, mask.float())

            # --- 2. Depth 监督 (关键：仅在 gt_mask 区域计算) ---
            # 这样可以防止背景的 0 深度产生巨大的错误梯度
            soft_overlap = render_mask * mask.float() 
            weight_sum = soft_overlap.sum()
            if weight_sum > 1e-4:
                # 3. 计算加权 L1 Loss
                loss_depth = (F.l1_loss(render_depth, depth, reduction='none') * soft_overlap).sum() / weight_sum
            else:
                loss_depth = torch.tensor(0.0).to(self.device)

            # --- 3. Feature/Score 最大化 ---
            # 我们希望在 gt_mask 区域内的 Score 尽可能高
            # 取负号是因为优化器是在减小 Loss
            loss_score = - (render_feature * render_mask).sum() / (render_mask.sum() + 1e-6)

            weight_mask = self.weights.squeeze(-1) > 0.95

            loss_uv = (self.weights * F.l1_loss(render_uv, uv, reduction='none'))[weight_mask].sum() / (self.weights[weight_mask].sum() + 1e-6)

            # --- 4. Scale 正则化项 ---
            current_log_scale = self.model.log_scale # 形状 [3]

            # (b) 尺度量级正则：惩罚 log_scale 偏离 0（即 scale 偏离 1.0）。
            # 防止物体为了对齐 Mask 而无限制地膨胀。
            loss_reg_scale_mag = torch.norm(current_log_scale)

            # --- 5. Smooth loss --- 
            # 防止优化过程中出现明显的抖动现象
            pose_params = torch.cat([self.model.T, self.model.rot_6d], dim=-1)
            loss_smooth_1st, loss_smooth_2nd = self.smoothness_loss(pose_params)

            #loss_reg_scale_var = torch.var(current_log_scale)

            # --- 总 Loss 合成 ---
            # 公式：L = w1*L_mask + w2*L_depth + w3*L_score
            total_loss = self.w_mask * loss_mask \
                    + self.w_depth * loss_depth \
                    + self.w_score * loss_score \
                    + self.w_uv * loss_uv \
                    + self.w_reg_mag * loss_reg_scale_mag \
                    + self.w_smooth_1st * loss_smooth_1st \
                    + self.w_smooth_2nd * loss_smooth_2nd

            # --- 反向传播 ---
            total_loss.backward()
            self.optimizer.step()

            if i % 100 == 0:
                visualize_result(render_feature, render_mask, render_depth, mask, depth, save_dir=f"render_result_{i}") # TODO: change this visualize function
        
        return self.model.get_object_pose()

import matplotlib.pyplot as plt
import numpy as np
import torch

def visualize_result(render_feature, render_mask, render_depth, mask, depth, save_dir, uv=None, weight=None):
    """
    可视化渲染结果并保存，支持显示高置信度的 UV 点。

    Args:
        render_feature: (N, C, H, W) 或 (N, H, W)
        render_mask: (N, H, W)
        render_depth: (N, H, W)
        mask: (N, H, W) GT Mask
        depth: (N, H, W) GT Depth
        save_dir: 保存路径
        uv: (N, P, 2) 可选。归一化坐标 [0, 1]，格式 (u, v)。
        weight: (N, P) 可选。每个 UV 点的置信度。
    """
    os.makedirs(save_dir, exist_ok=True)

    # 1. 统一转换为 Numpy
    to_numpy = lambda x: x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    
    rf = to_numpy(render_feature)
    rm = to_numpy(render_mask)
    rd = to_numpy(render_depth)
    m = to_numpy(mask)
    d = to_numpy(depth)
    
    # UV 和 Weight 处理
    uv_np = to_numpy(uv) if uv is not None else None
    w_np = to_numpy(weight) if weight is not None else None

    # 获取 Batch Size
    N = rf.shape[0] if rf.ndim == 4 else rf.shape[0]

    for i in range(N):
        # 获取当前图像的尺寸 (H, W)，用于归一化坐标转像素坐标
        # 假设 rm 是 (N, H, W)
        curr_H, curr_W = rm.shape[1], rm.shape[2]

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # --- 1. Render Feature ---
        feat_data = rf[i]
        if feat_data.ndim == 3: # (C, H, W) -> (H, W)
            feat_data = np.mean(feat_data, axis=0)
        
        feat_masked = feat_data * rm[i]
        axes[0].imshow(feat_masked, cmap='viridis')
        axes[0].set_title(f"Render Feature (Masked)")
        axes[0].axis('off')

        # --- 2. Render Depth ---
        depth_rendered = rd[i] * rm[i]
        im_depth = axes[1].imshow(depth_rendered, cmap='magma', vmin=0.5, vmax=1.5)
        plt.colorbar(im_depth, ax=axes[1], label='Depth Range', fraction=0.046, pad=0.04)
        axes[1].set_title("Render Depth (Masked)")
        axes[1].axis('off')

        # --- 3. Mask Comparison + High Confidence UVs ---
        mask_diff = np.stack([rm[i], m[i], np.zeros_like(m[i])], axis=-1)
        axes[2].imshow(mask_diff)
        axes[2].set_title("Mask & Valid Points (>0.95)")
        axes[2].axis('off')

        # === 核心修改逻辑 ===
        if uv_np is not None:
            # 1. 获取当前样本的所有点 (P, 2)
            pts_norm = uv_np[i] 
            
            # 2. 归一化坐标 (0-1) -> 像素坐标
            # u (x轴) * W, v (y轴) * H
            pts_pixel = pts_norm * np.array([curr_H, curr_W])
            
            # 3. 根据 weight 进行过滤
            if w_np is not None:
                current_weights = w_np[i] # (P,)
                # 创建掩码：只保留置信度 > 0.95 的点
                valid_mask = current_weights > 0.95
                # 应用掩码
                valid_pts = pts_pixel[valid_mask]
            else:
                # 如果没有提供 weight，显示所有点
                valid_pts = pts_pixel

            # 4. 绘制过滤后的点
            if len(valid_pts) > 0:
                axes[2].scatter(
                    valid_pts[:, 1],  # x坐标 (u)
                    valid_pts[:, 0],  # y坐标 (v)
                    c='cyan',         # 青色高亮
                    s=20,             # 点的大小
                    marker='x',       # 标记形状
                    linewidths=1.0, 
                    label='Valid UV'
                )
            
            # 限制显示范围，防止点飞出图像
            axes[2].set_xlim(0, curr_W)
            axes[2].set_ylim(curr_H, 0) # 图像坐标系 Y 轴向下

        # --- 4. GT Depth ---
        depth_gt = d[i] * m[i]
        im_depth = axes[3].imshow(depth_gt, cmap='magma', vmin=0.5, vmax=1.5)
        plt.colorbar(im_depth, ax=axes[3], label='Depth Range', fraction=0.046, pad=0.04)
        axes[3].set_title("GT Depth (Masked)")
        axes[3].axis('off')

        plt.tight_layout()
        save_path = os.path.join(save_dir, f"result_batch_{i:04d}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)

    print(f"可视化完成，共保存 {N} 张组合图至: {save_dir}")


visible_volume_getter = VolumeOptimizer(coords[...,1:], weights, init_poses=all_view_poses, init_fov=fov, render_size=render_size)

with torch.no_grad():
    # rendered_images 形状为 (1, H, W, 4)
    features, alpha, depth_map, uv = visible_volume_getter.model()
    visualize_result(features, alpha, depth_map, masks, depths, save_dir=f"render_result", uv=uv)

poses = visible_volume_getter.get_pose(masks, depths, uv)