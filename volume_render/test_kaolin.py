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

# obtain the utilized device
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
else:
    device = torch.device("cpu")

max_index = 1
data = torch.load("volume_render/voxel_attn_data_teapot_entropy.pt", map_location=device)
coords = data['coords']    # (N, 3)
fov = data['fov'] # 需要进行图片裁剪后获得的fov角
all_view_poses = data['all_view_poses'][:max_index]
volume_regist_dicts = data['volume_regist_dicts'][:max_index]

coords = coords

pose_keys = ['translation', 'rotation']
poses = {k:torch.stack([torch.from_numpy(pose[k]) for pose in all_view_poses], dim=0).to(device) for k in pose_keys}
poses['scale'] = torch.from_numpy(all_view_poses[0]['scale']).squeeze(0).to(device)
weights = torch.stack([regist_dict["weight"] for regist_dict in volume_regist_dicts])
masks = torch.stack([regist_dict["mask"] for regist_dict in volume_regist_dicts])
pts = torch.stack([regist_dict["pts"] for regist_dict in volume_regist_dicts])
pts = F.interpolate(
            pts, 
            size=(256, 256), 
            mode='bilinear', 
            align_corners=True
        ) # (B, 3, H, W)
depths = pts[:, 2,...].to(device)
masks = F.interpolate(
    masks.unsqueeze(1).float(), # 必须先转为 float
    size=(256, 256), 
    mode='nearest' # 使用 nearest 可以保持掩码的二值性（0 或 1），不会产生中间模糊值
).squeeze(1) # (B, H, W)
masks = (masks > 0.1).to(device)

import torch
import torch.nn as nn
import torch.nn.functional as F
import kaolin as kal
import kaolin.render.spc as spc_render
import kaolin.ops.spc as spc_ops

from typing import Optional
from kaolin.render.camera import Camera, CameraExtrinsics, PinholeIntrinsics, CameraFOV
from kaolin.render.camera.raygen import generate_centered_pixel_coords, _to_ndc_coords

# copy from kaolin.render.camera.raygen
# 由于存在inplace operation，因此要修改这个函数
def generate_pinhole_rays(camera: Camera, coords_grid: Optional[torch.Tensor] = None):
    r"""Default ray generation function for pinhole cameras.

    This function assumes that the principal point (the pinhole location) is specified by a 
    displacement (camera.x0, camera.y0) in pixel coordinates from the center of the image. 

    The Kaolin camera class does not enforce a coordinate space for how the principal point is specified,
    so users will need to make sure that the correct principal point conventions are followed for 
    the cameras passed into this function.

    Args:
        camera (kaolin.render.camera.Camera): A single camera object (batch size 1).
        coords_grid (torch.FloatTensor, optional):
            Pixel grid of ray-intersecting coordinates of shape :math:`(\text{H, W, 2})`.
            Coordinates integer parts represent the pixel :math:`(\text{i, j})` coords, and the fraction part of
            :math:`[\text{0,1}]` represents the location within the pixel itself.
            For example, a coordinate of :math:`(\text{0.5, 0.5})` represents the center of the top-left pixel.

    Returns:
        (torch.FloatTensor, torch.FloatTensor):
            The generated pinhole rays for the camera, as ray origins and ray direction tensors of
            :math:`(\text{HxW, 3})`.
    """
    assert len(camera) == 1, "generate_pinhole_rays() supports only camera input of batch size 1"
    if coords_grid is None:
        coords_grid = generate_centered_pixel_coords(camera.width, camera.height, device=camera.device)
    else:
        assert camera.device == coords_grid[0].device, \
            f"Expected camera and coords_grid[0] to be on the same device, " \
            f"but found {camera.device} and {coords_grid[0].device}."

        assert camera.device == coords_grid[1].device, \
            f"Expected camera and coords_grid[1] to be on the same device, " \
            f"but found {camera.device} and {coords_grid[1].device}."

    # coords_grid should remain immutable (a new tensor is implicitly created here)
    pixel_y, pixel_x = coords_grid
    pixel_x = pixel_x.to(camera.device, camera.dtype)
    pixel_y = pixel_y.to(camera.device, camera.dtype)

    # Account for principal point (offsets from the center)
    pixel_x = pixel_x - camera.x0
    pixel_y = pixel_y + camera.y0

    # pixel values are now in range [-1, 1], both tensors are of shape res_y x res_x
    pixel_x, pixel_y = _to_ndc_coords(pixel_x, pixel_y, camera)

    ray_dir = torch.stack((pixel_x * camera.tan_half_fov(CameraFOV.HORIZONTAL),
                           -pixel_y * camera.tan_half_fov(CameraFOV.VERTICAL),
                           -torch.ones_like(pixel_x)), dim=-1)

    ray_dir = ray_dir.reshape(-1, 3)    # Flatten grid rays to 1D array
    ray_orig = torch.zeros_like(ray_dir)

    # Transform from camera to world coordinates
    ray_orig, ray_dir = camera.extrinsics.inv_transform_rays(ray_orig, ray_dir)
    ray_dir = ray_dir / torch.linalg.norm(ray_dir, dim=-1, keepdim=True)
    ray_orig, ray_dir = ray_orig[0], ray_dir[0]  # Assume a single camera

    return ray_orig, ray_dir

# 参考：https://github.com/NVIDIAGameWorks/kaolin/blob/master/examples/recipes/spc/spc_trilinear_interp.py
class OctreeRenderer(nn.Module):
    def __init__(self, pts, features, max_level=6):
        """
        初始化 SPC 几何结构。
        Args:
            pts: (N, 3) 归一化的点云 [-1, 1]，用于构建八叉树。
            features: (V, N, 2) 每个点对应的特征，每个视角对应一个特征。
            max_level: 八叉树深度，决定分辨率。
            octree: 如果已有构建好的 octree bytes，可直接传入。
        """
        super().__init__()
        self.max_level = max_level
        self.spc = kal.ops.conversions.pointcloud.unbatched_pointcloud_to_spc(pts, max_level, )

        point_hierarchy, pyramid, prefix = self.spc.point_hierarchies, self.spc.pyramids[0], self.spc.exsum
        point_hierarchy_dual, pyramid_dual = spc_ops.unbatched_make_dual(point_hierarchy, pyramid)
        trinkets, _ = spc_ops.unbatched_make_trinkets(point_hierarchy, pyramid, point_hierarchy_dual, pyramid_dual)
        self.trinkets = trinkets
        self.pyramid_dual = pyramid_dual

        final_level_trinkets = self.trinkets[pyramid[1, self.max_level]:].reshape(-1).long()
        feats_dual_div = torch.zeros(self.pyramid_dual[0, self.max_level], device=device, dtype=features.dtype) # 用于记录每个顶点一共对应了多少体素
        feats_dual_div = feats_dual_div.scatter_add_(0, final_level_trinkets, torch.ones_like(final_level_trinkets, dtype=features.dtype)) # [N_dual]
        num_view, num_channel = features.shape[0], features.shape[2]
        # 将体素的每一个顶点都看作一个新的体素，获得的树成为dual
        feats_dual = torch.zeros(num_view, self.pyramid_dual[0, self.max_level], num_channel, device=device, dtype=features.dtype) # [n_view, N_dual]
        index = final_level_trinkets.unsqueeze(0).unsqueeze(-1).expand(num_view, -1, num_channel)
        feats = features.repeat(1, 8, 1)
        feats_dual = feats_dual.scatter_add_(1, index, feats) # [n_view, N_dual]

        self.feats_dual = feats_dual / (feats_dual_div.unsqueeze(0).unsqueeze(-1) + 1e-5)

    def generate_rays_with_scale(self, camera, scale_3d):
        """
        直接使用 Camera 对象和 Scale 生成归一化 Octree 坐标系的射线。
        支持在优化循环中直接调用，梯度会回传给 Camera。

        Args:
            camera: Kaolin Camera 对象 (已启用梯度)
            scale_3d: (N, 3) 或 (3,) 非均匀缩放因子

        Returns:
            rays_o_norm: (N, B, 3)
            rays_d_norm: (N, B, 3)
        """
        # 0. 处理 Scale 的广播形状 -> (N, 1, 1, 3)
        if isinstance(scale_3d, (list, tuple)):
            scale_3d = torch.tensor(scale_3d, device=camera.device)

        assert scale_3d.numel() == 3
        # 假设 camera 是 batched，scale 也需要广播到 batch
        scale_broadcast = scale_3d.view(1, 1, 3)

        # 1. 生成真实世界射线 (World Space Rays)
        # 这一步会用到 camera 内部的参数，因此建立了计算图
        rays_o_real, rays_d_real = [], []
        for view_idx in range(len(camera)):
            rays_o, rays_d = generate_pinhole_rays(camera[view_idx]) # 不支持批量操作，必须对每个相机分别操作
            rays_o_real.append(rays_o)
            rays_d_real.append(rays_d)
        rays_o_real = torch.stack(rays_o_real, dim=0)
        rays_d_real = torch.stack(rays_d_real, dim=0)

        # 2. 非均匀缩放变换 (Non-uniform Scaling Transform)
        # 将射线从 Real World 映射到 Normalized Octree Space [-1, 1]
        # A. 原点变换: 坐标直接除以 scale
        rays_o = rays_o_real / scale_broadcast
        # B. 方向变换: 
        # 1. 方向向量被拉伸/压缩，拉伸后不用进行归一化
        rays_d = rays_d_real / scale_broadcast

        return rays_o, rays_d

    def forward(self, camera, scale_3d):
        """
        Args:
            camera: Kaolin Camera 对象 (已启用梯度)
            scale_3d: (N, 3) 或 (3,) 非均匀缩放因子
            features: (B, Num_Voxels, C+1) 必须包含 Batch 维度
                      最后一维: RGB/Feature + Density
        """
        device = camera.device
        num_view = len(camera)

        rays_o, rays_d = self.generate_rays_with_scale(camera, scale_3d) # (B, ..., 3)
        
        # input_shape: (B, H, W) 或 (B, N)
        input_shape = rays_o.shape[:-1] 
        
        # 计算每个 Batch 有多少条光线 (例如 H*W)
        # 这一步很关键，用于后面反推 Batch ID
        num_rays_per_batch = rays_o.numel() // rays_o.shape[-1] // num_view
        
        # 压扁成一维光线流: (Total_Rays, 3)
        rays_o_flat = rays_o.reshape(-1, 3)
        rays_d_flat = rays_d.reshape(-1, 3)
        total_rays = rays_o_flat.shape[0]

        # ==========================================================
        # 2. 几何求交 (Ray Tracing)
        # ==========================================================
        # 所有的光线 (来自不同 Batch) 都在同一个共享的八叉树上跑
        octree = self.spc.octrees # octree 应该对应的是非叶子结点个数，所以比输入点的个数要小一些
        point_hierarchy, pyramid, prefix = self.spc.point_hierarchies, self.spc.pyramids[0], self.spc.exsum
        ridx, pidx, depth_in = spc_render.unbatched_raytrace(
            octree, point_hierarchy, pyramid, prefix,
            rays_o_flat, rays_d_flat, level=self.max_level,
            return_depth=True
        )

        if ridx.shape[0] == 0:
            return (torch.zeros(*input_shape, self.feats_dual.shape[-1]-1, device=device),
                    torch.zeros(*input_shape, 1, device=device),
                    torch.zeros(*input_shape, 1, device=device))

        # ==========================================================
        # 3. 批量特征查表 (Batched Feature Lookup)
        # ==========================================================
        # ridx 范围是 [0, B * N_per_batch - 1], 形状为 [Total_Hits]
        # pidx 范围是 [0, Num_Voxels - 1], 形状为 [Total_Hits]
        hit_pts = (rays_o_flat[ridx] + depth_in * rays_d_flat[ridx]).unsqueeze(1) # (Total_Hits, 1, 3)
        hit_batch_ids = torch.div(ridx, num_rays_per_batch, rounding_mode='floor')
        # 初始化存储所有击中点特征的容器
        hit_feats = torch.zeros(ridx.shape[0], self.feats_dual.shape[-1], device=device)

        for b in range(num_view):
            # 找到属于当前 batch 的 hit 索引
            batch_mask = (hit_batch_ids == b)
            if not batch_mask.any():
                continue

            # 提取当前 batch 的数据
            curr_coords = hit_pts[batch_mask]  # (N_hits_b, 1, 3)
            curr_pidx = pidx[batch_mask].int()    # (N_hits_b)
            curr_feats = self.feats_dual[b]              # (V, C+1)

            # 执行单批次可微分插值
            # 注意：point_hierarchy 和 trinkets 是共享的，因为所有 batch 共享同一个 SPC 拓扑
            batch_sampled_feats = kal.ops.spc.unbatched_interpolate_trilinear(
                curr_coords,
                curr_pidx,
                point_hierarchy,
                self.trinkets,
                curr_feats,
                self.max_level
            )

            # 存入结果容器 (remove the 'num_samples' dimension)
            hit_feats[batch_mask] = batch_sampled_feats.squeeze(1)    
        
        # 计算 tau (某个体素的不透明度)
        tau = hit_feats[:, -1:]

        # 构造全 1 通道用来计算 Alpha
        combined_feats = torch.cat([
            hit_feats, 
            depth_in, 
        ], dim=-1)
        
        # TODO: 设置第一个碰到的点的像素就行
        boundaries = spc_render.mark_pack_boundaries(ridx)
        
        integrated_results, _ = spc_render.exponential_integration(
            combined_feats, tau, boundaries, exclusive=True
        )
        
        # 拆分结果
        accumulated_rgb   = integrated_results[:, :-2]      # 所有的 RGB 特征
        accumulated_alpha = integrated_results[:, -2]      # Alpha 通道
        accumulated_depth = integrated_results[:, -1]    # 深度通道

        # ==========================================================
        # 7. 填充与恢复形状 (Scatter & Reshape)
        # ==========================================================
        unique_ray_ids = ridx[boundaries]
        
        # 准备画布 (Total_Rays, C)
        final_rgb_flat = torch.zeros(total_rays, hit_feats.shape[-1]-1, device=device)
        final_alpha_flat = torch.zeros(total_rays, device=device)
        final_depth_flat = torch.zeros(total_rays, device=device)
        
        # 填充计算结果
        final_rgb_flat[unique_ray_ids] = accumulated_rgb
        final_alpha_flat[unique_ray_ids] = accumulated_alpha
        final_depth_flat[unique_ray_ids] = accumulated_depth
        
        # 变回输入形状 (B, H, W, C)
        final_rgb = final_rgb_flat.view(*input_shape, -1)
        final_alpha = final_alpha_flat.view(*input_shape, -1)
        final_depth = final_depth_flat.view(*input_shape, -1)
        
        return final_rgb, final_alpha, final_depth
    
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

def visualize_result(render_feature, render_mask, render_depth, mask, depth, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    to_numpy = lambda x: x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    
    rf, rm, rd = to_numpy(render_feature), to_numpy(render_mask), to_numpy(render_depth)
    m, d = to_numpy(mask), to_numpy(depth)

    N = rf.shape[0]

    for i in range(N):
        # --- 自动计算深度范围 ---
        # 提取当前样本中渲染和 GT 的所有有效深度值
        valid_render = rd[i][rm[i] > 0.5]
        valid_gt = d[i][m[i] > 0.5]
        
        # 合并有效值以统一对比尺度
        all_valid = np.concatenate([valid_render, valid_gt]) if (valid_render.size > 0 and valid_gt.size > 0) else np.array([0, 1])
        
        if all_valid.size > 0:
            # 使用 2% 和 98% 分位数，排除掉尖锐边缘带来的极值噪声
            vmin = np.percentile(all_valid, 2)
            vmax = np.percentile(all_valid, 98)
            # 防止范围过窄导致显示错误
            if vmin == vmax:
                vmin, vmax = vmin - 0.1, vmax + 0.1
        else:
            vmin, vmax = 0, 1

        # --- 开始绘图 ---
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # 1. Feature
        axes[0].imshow(rf[i] * rm[i], cmap='viridis')
        axes[0].set_title("Render Feature")
        axes[0].axis('off')

        # 2. Render Depth (使用动态 vmin/vmax)
        im1 = axes[1].imshow(rd[i], cmap='magma', vmin=vmin, vmax=vmax)
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        axes[1].set_title(f"Render Depth\n[{vmin:.2f}, {vmax:.2f}]")
        axes[1].axis('off')

        # 3. Mask Comparison
        mask_diff = np.zeros((*m[i].shape, 3))
        mask_diff[..., 0] = rm[i] # Red: Render
        mask_diff[..., 1] = m[i]  # Green: GT
        axes[2].imshow(mask_diff)
        axes[2].set_title("Mask: R(Render) G(GT)")
        axes[2].axis('off')

        # 4. GT Depth (使用相同的动态 vmin/vmax 以便对比)
        im2 = axes[3].imshow(d[i] * m[i], cmap='magma', vmin=vmin, vmax=vmax)
        plt.colorbar(im2, ax=axes[3], fraction=0.046, pad=0.04)
        axes[3].set_title(f"GT Depth\n[{vmin:.2f}, {vmax:.2f}]")
        axes[3].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"result_batch_{i:04d}.png"), bbox_inches='tight')
        plt.close(fig)

from pytorch3d.transforms import (
    quaternion_to_matrix, 
    matrix_to_rotation_6d, 
    rotation_6d_to_matrix,
    matrix_to_quaternion
)

class VolumeOptimizer:
    def __init__(
        self,
        coords,
        weights,
        init_R,
        init_S,
        init_T,
        init_fov,
        grid_size = 64,
        render_size = 256, # 渲染图像的分辨率
        range_scale = 2.0, # init_T和init_R定义在[-0.5,0.5]的体素上，因此将其归一化到[-1,1]，需要额外乘以一个数
    ):        
        self.device = coords.device

        self.range_scale = range_scale
        pts = (coords / grid_size) * 2 - 1.0
        init_S = init_S / range_scale

        self.render_size = render_size
        
        densities = torch.ones_like(weights) * 0.8
        features = torch.stack([weights, densities], dim=-1)
        
        self.render = OctreeRenderer(pts, features, max_level=int(math.log2(grid_size))).to(self.device) 
        self.cameras = self.create_differentiable_camera(init_R, init_T, render_size, init_fov, self.device)

        self.cameras.requires_grad_(True)
        ext_mask, _ = self.cameras.gradient_mask('t', 'R')
        ext_params, _ = self.cameras.parameters()
        ext_params.register_hook(lambda grad: grad * ext_mask.float())

        # 4. 优化参数：三维缩放 (Scale)
        self.s_base = torch.as_tensor(init_S, dtype=torch.float32)
        self.log_scale = nn.Parameter(torch.zeros(1, device=self.device), requires_grad=True) # [1]

        # Create an optimizer. Here we are using Adam and we pass in the parameters of the model
        self.optimizer = torch.optim.Adam([
            {'params': [ext_params], 'lr': 0.01},
            {'params': [self.log_scale], 'lr': 0.01},
        ])

        self.w_mask = 0.0    # 监督形状
        self.w_depth = 0.0  # 监督空间位置（通常重要性最高）
        self.w_score = 1.0   # 最大化特征分数的权重
        self.w_reg_mag = 0.0   # 尺度大小权重（防止无限放大/缩小）
        self.w_smooth_1st = 0.0  # 相邻帧运动不要太剧烈
        self.w_smooth_2nd = 0.0  # 速度不要变化太大
    
    def create_differentiable_camera(self, rotation_6d, T, resolution=256, fov=math.pi / 3, device='cuda'):
        """
        使用输入的 Pose 初始化一个可优化的 Kaolin Camera。
        Args:
            rotation_6d: (N, 6) Camera-to-World 旋转
            T: (N, 3) Camera-to-World 平移
            resolution: 图像分辨率
            fov: 视场角 (度)
        Returns:
            cam: 一个已经开启 requires_grad 的 Kaolin Camera 对象
        """
        N = rotation_6d.shape[0]

        # 1. 构建 Camera-to-World (Pose) 矩阵
        # 注意：输入通常是 Pose (相机在哪里)，但 Camera 需要 Extrinsics (世界到相机)
        R = rotation_6d_to_matrix(rotation_6d)

        R_inv = R.transpose(-1,-2)
        T_inv = - R_inv @ T.unsqueeze(-1)
        py2gl = torch.diag(torch.tensor([-1.0, 1.0, -1.0], device=device)).unsqueeze(0)
        F = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=device)).unsqueeze(0)
        R_gl = F @ R_inv @ py2gl
        T_gl = F @ T_inv
        T_gl = T_gl.squeeze(-1)
        extrinsics = CameraExtrinsics.from_camera_pose(cam_pos=T_gl, cam_dir=R_gl, device=device)

        # Use pinhole camera intrinsics, construct using field-of-view (other useful args: camera_fov_direction, x0, y0)
        intrinsics = PinholeIntrinsics.from_fov(width=resolution, height=resolution, fov=fov, num_cameras=N, device=device)
        cam = Camera(extrinsics=extrinsics, intrinsics=intrinsics)

        return cam
    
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
            return torch.tensor(0.0).to(params.device), torch.tensor(0.0).to(params.device)

        # --- 一阶平滑 (Velocity) ---
        # 计算相邻两帧的差值: [N-1, D]
        diff_1st = params[1:] - params[:-1]
        loss_1st = torch.mean(torch.abs(diff_1st))

        # --- 二阶平滑 (Acceleration) ---
        if params.shape[0] > 2:
            # 计算二阶差分 (Laplacian): [N-2, D]
            diff_2nd = params[2:] - 2 * params[1:-1] + params[:-2]
            loss_2nd = torch.mean(torch.abs(diff_2nd**2))
        else:
            loss_2nd = 0.0

        return loss_1st, loss_2nd

    def get_object_pose(self):
        """
        R: 四元数 (Quaternion) [w, x, y, z]
        T: 位移向量 (Translation) [x, y, z]
        S: 缩放向量 (Scale) [sx, sy, sz]
        """
        with torch.no_grad():
            py2gl = torch.diag(torch.tensor([-1.0, 1.0, -1.0], device=device)).unsqueeze(0)
            F = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=device)).unsqueeze(0)

            extrinsics = self.cameras.extrinsics
            R_gl = extrinsics.R # (B, 3, 3)
            T_gl = extrinsics.t # (B, 3)

            R_inv = F @ R_gl @ py2gl
            T_inv = F @ T_gl
            R = R_inv.transpose(-1, -2)
            T = - R @ T_inv
            T = T.squeeze(-1)

            quat = matrix_to_quaternion(R)              # [N, 4]

            S = torch.exp(self.log_scale) * self.s_base     # [3]
            S = S * self.range_scale

        return {
            "quaternion": quat.detach().clone(),    # torch.Tensor [N, 4]
            "translation": T.detach().clone(),      # [N, 3]
            "scale": S.detach().clone(),            # torch.Tensor [3]
        }

    def forward(self):
        scale = torch.exp(self.log_scale) * self.s_base
        render_feature, render_mask, render_depth = self.render(self.cameras, scale)
        num_view = render_feature.shape[0]
        render_feature = render_feature.reshape(num_view, self.render_size, self.render_size)
        render_mask = render_mask.reshape(num_view, self.render_size, self.render_size)
        render_depth = render_depth.reshape(num_view, self.render_size, self.render_size)
        return render_feature, render_mask, render_depth
    
    def optimize(self, mask, depth):
        loop = tqdm(range(201))
        for i in loop:
            self.optimizer.zero_grad()

            render_feature, render_mask, render_depth = self.forward()

            # --- 1. Mask 监督 (BCE 或 MSE) ---
            # 确保 gt_mask 形状与 pred_mask 一致
            loss_mask = self.dice_loss(render_mask, mask.float())

            # --- 2. Depth 监督 (关键：仅在 gt_mask 区域计算) ---
            # 这样可以防止背景的 0 深度产生巨大的错误梯度
            soft_overlap = render_mask * mask.float() 
            weight_sum = soft_overlap.sum()
            if weight_sum > 1e-4:
                # 3. 计算加权 L1 Loss
                diff = torch.abs(render_depth - depth)
                loss_depth = (diff * soft_overlap).sum() / weight_sum
            else:
                loss_depth = torch.tensor(0.0).to(self.device)

            # --- 3. Feature/Score 最大化 ---
            # 我们希望在 gt_mask 区域内的 Score 尽可能高
            # 取负号是因为优化器是在减小 Loss
            loss_score = - (render_feature * render_mask).sum() / (render_mask.sum() + 1e-6)

            # --- 4. Scale 正则化项 ---
            current_log_scale = self.log_scale # 形状 [3]

            # (b) 尺度量级正则：惩罚 log_scale 偏离 0（即 scale 偏离 1.0）。
            # 防止物体为了对齐 Mask 而无限制地膨胀。
            loss_reg_scale_mag = torch.norm(current_log_scale)

            # --- 5. Smooth loss --- 
            # 防止优化过程中出现明显的抖动现象
            ext_params, _ = self.cameras.parameters()
            loss_smooth_1st, loss_smooth_2nd = self.smoothness_loss(ext_params)

            #loss_reg_scale_var = torch.var(current_log_scale)

            # --- 总 Loss 合成 ---
            # 公式：L = w1*L_mask + w2*L_depth + w3*L_score
            total_loss = self.w_mask * loss_mask \
                    + self.w_depth * loss_depth \
                    + self.w_score * loss_score \
                    + self.w_reg_mag * loss_reg_scale_mag \
                    + self.w_smooth_1st * loss_smooth_1st \
                    + self.w_smooth_2nd * loss_smooth_2nd

            # debug
            # params = {
            #     "ext_params": ext_params,
            #     "log_scale": self.log_scale, 
            # }
            # from torchviz import make_dot
            # dot = make_dot(total_loss, params=params)
            # dot.render("camera_optimization_graph", format="pdf")
            
            # --- 反向传播 ---
            total_loss.backward()

            print(ext_params.grad)

            self.optimizer.step()

            # 更新进度条
            # loop.set_description(
            #     print(f'Loss: {total_loss.item():.4f} | D: {loss_depth.item():.4f} | M: {loss_mask.item():.4f} | F: {loss_score.item():.4f}')
            # )
            if i % 2 == 0:
                print(f'Loss: {total_loss.item():.4f} | D: {loss_depth.item():.4f} | M: {loss_mask.item():.4f} | F: {loss_score.item():.4f} | L1: {loss_smooth_1st.item():.4f} | L2: {loss_smooth_2nd.item():.4f} ')

            if i % 2 == 0:
                visualize_result(render_feature, render_mask, render_depth, masks, depth, save_dir=f"render_result_{i}") # TODO: change this visualize function
        
        return self.get_object_pose()
    
import numpy as np
import torch

# --- 使用示例 ---
# 假设你已经初始化好了 model
# 1. 运行模型得到渲染结果
visible_volume_getter = VolumeOptimizer(coords[...,1:], weights, init_R=poses["rotation"], 
                                                init_S=poses["scale"], init_T=poses["translation"], init_fov=float(fov))
# with torch.no_grad():
#     # rendered_images 形状为 (1, H, W, 4)
#     features, alpha, depth_map = visible_volume_getter.forward()
# print(features.shape)
# visualize_result(features, alpha, depth_map, masks, depths, save_dir=f"render_result")
#view_pose = visible_volume_getter.get_object_pose()

view_pose = visible_volume_getter.optimize(masks, depths)