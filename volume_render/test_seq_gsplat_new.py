import os
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.structures import Volumes
from pytorch3d.renderer import PerspectiveCameras
from pytorch3d.transforms import (
    quaternion_to_matrix, 
    matrix_to_rotation_6d, 
    rotation_6d_to_matrix,
    matrix_to_quaternion
)
from pytorch3d.utils import opencv_from_cameras_projection
from gsplat import rasterization

# obtain the utilized device
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
else:
    device = torch.device("cpu")

data_range = 0
data = torch.load("volume_render/voxel_attn_data_protein.pt", map_location=device)
coords = data['coords']    # (N, 3)
fov = data['fov'] # 需要进行图片裁剪后获得的fov角
max_view_num = len(data['volume_regist_dicts'][data_range:]) 
volume_regist_dicts = data['volume_regist_dicts'][data_range:]
first_view_pose = data['first_view_pose']


weights = torch.stack([regist_dict["weight"] for regist_dict in volume_regist_dicts])
uv = torch.stack([regist_dict["pos"] for regist_dict in volume_regist_dicts])
masks = torch.stack([regist_dict["mask"] for regist_dict in volume_regist_dicts])
pts = torch.stack([regist_dict["pts"] for regist_dict in volume_regist_dicts])
Ks = torch.stack([regist_dict["K"] for regist_dict in volume_regist_dicts])

render_size = pts.shape[-1]
depths = pts[:, 2,...].to(device)
masks = (masks > 0.1).to(device)

all_view_poses = [first_view_pose.copy() for _ in range(max_view_num)]

class VolumeModel(nn.Module):
    def __init__(self, coords, weights,
                 num_view,
                 Ks,
                 init_poses, # [num_view], dict
                 extent=1.0, grid_size=64, render_size=128):
        super().__init__()
        self.device = coords.device
        self.grid_size = grid_size
        self.base_extent = extent
        self.num_view = num_view
        self.render_size = render_size

        init_quats = torch.cat([pose['rotation'] for pose in init_poses], dim=0).to(self.device) if init_poses is not None else None
        init_Ts = torch.cat([pose['translation'] for pose in init_poses], dim=0).to(self.device) if init_poses is not None else None
        init_s = init_poses[0]['scale'].squeeze(0).to(self.device) if init_poses is not None else None

        self.init_poses = init_poses

        # 1. 静态数据存储 (Buffer)
        self.register_buffer("raw_coords", (((coords + 0.5) / grid_size) - 0.5) * extent)
        self.register_buffer("raw_scale", (torch.tensor(extent / grid_size * 0.7))) # 每个高斯点的大小恰好设置为两个点间隔的1.5倍
        self.register_buffer("raw_weights", weights)
        self.num_points = self.raw_coords.shape[0]
        self.Ks = Ks

        # 2. 优化参数：旋转 (R) - 6D 表示
        # 这决定了相机从哪个角度看物体
        if init_quats is not None:
            init_quats = torch.as_tensor(init_quats, dtype=torch.float32, device=self.device)
            rot_mat = quaternion_to_matrix(init_quats)
            rot_6d_init = matrix_to_rotation_6d(rot_mat)
        else:
            rot_6d_init = torch.tensor([[1, 0, 0, 0, 1, 0]], dtype=torch.float32).repeat(num_view, 1)
        self.rot_6d = nn.Parameter(rot_6d_init.to(self.device)) # [N, 6]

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

    def _get_gaussians(self):
        """init gaussians"""
        scene_scale = torch.exp(self.log_scale) * self.s_base
        means = self.raw_coords * scene_scale

        scales = torch.ones_like(self.raw_coords) * self.raw_scale * scene_scale.unsqueeze(0) 

        rgbs = self.raw_weights

        quats = torch.zeros((self.num_points, 4), device=self.device)
        quats[:, 0] = 1.0 # 设置为无旋转

        opacities = torch.ones((self.num_points), device=self.device) * 0.5

        return {
            "means": means,
            "scales": scales,
            "rgbs": rgbs,
            "quats": quats,
            "opacities": opacities,
        }

    def _get_camera(self):
        # 1. 获取当前优化的旋转
        R = rotation_6d_to_matrix(self.rot_6d)

        image_size = torch.tensor([[self.render_size, self.render_size]], device=self.device).repeat(self.num_view, 1)
    
        camera = PerspectiveCameras(
            device=self.device, R=R, T=self.T, K=self.Ks)

        image_size = torch.tensor([self.render_size, self.render_size], device=self.device).unsqueeze(0).repeat(len(camera), 1)

        rot, tvec, Ks = opencv_from_cameras_projection(camera, image_size=image_size)

        view_w2c_mats = torch.zeros(rot.shape[0], 4, 4, device=self.device, dtype=rot.dtype)
        view_w2c_mats[:, :3, :3] = rot
        view_w2c_mats[:, :3, 3] = tvec.squeeze(-1)
        view_w2c_mats[:, 3, 3] = 1.0

        return view_w2c_mats, Ks

    def forward(self):
        view_w2c_mats, Ks = self._get_camera()
        gaussians = self._get_gaussians()

        rgbds, alphas, meta = rasterization(
            means = gaussians["means"],
            quats=gaussians["quats"],
            scales=gaussians["scales"],
            colors=gaussians["rgbs"],
            opacities=gaussians["opacities"],
            backgrounds=torch.zeros(view_w2c_mats.shape[0], 1, device=self.device),
            viewmats=view_w2c_mats,
            Ks=Ks,
            width=self.render_size,
            height=self.render_size,
            render_mode="RGB+D",
            packed=False
        )

        rgbs = rgbds[..., 0]
        depths = rgbds[..., 1]
        means2d = torch.stack([meta["means2d"][..., 1], meta["means2d"][..., 0]], dim=-1) / self.render_size # h，w
        
        return rgbs.squeeze(-1), alphas.squeeze(-1), depths.squeeze(-1), means2d
    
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
        Ks,
        init_poses,
        grid_size = 64,
        extent = 1.0,
        render_size = 518,
    ):        
        self.device = coords.device
        num_view = len(init_poses)
        self.weights = weights
        
        # 假设 VolumeModel 已经在其他地方定义
        self.model = VolumeModel(coords, weights.unsqueeze(-1), num_view=num_view, Ks=Ks, init_poses=init_poses, extent=extent, grid_size=grid_size, render_size=render_size).to(self.device)

        self.optimizer_stage1 = torch.optim.Adam([
            {'params': [self.model.rot_6d], 'lr': 0.05},
            {'params': [self.model.T], 'lr': 0.05},
        ])

        self.optimizer_stage2 = torch.optim.Adam([
            {'params': [self.model.rot_6d], 'lr': 0.01},
            {'params': [self.model.T], 'lr': 0.01},
            {'params': [self.model.log_scale], 'lr': 0.01},
        ])
        self.model.train()

        # 权重定义
        self.w_mask = 1.0
        self.w_depth = 1.0
        self.w_uv = 10.0
        self.w_viz = 1.0
        self.w_reg_mag = 0.1
        self.w_smooth_1st = 1.0 
        self.w_smooth_2nd = 1.0
        
        # 用于存储 Loss 历史
        self.loss_history = {}

    def dice_loss(self, pred, target, smooth=1e-6):
        batch_size = pred.shape[0]
        p = pred.view(batch_size, -1)
        t = target.view(batch_size, -1)
        intersection = (p * t).sum(dim=1)
        union = p.sum(dim=1) + t.sum(dim=1)
        dice = (2. * intersection + smooth) / (union + smooth)
        return (1 - dice).mean()

    def smoothness_loss(self, params):
        if params.shape[0] < 2:
            return torch.tensor(0.0).to(params.device), torch.tensor(0.0).to(params.device)
        diff_1st = params[1:] - params[:-1]
        loss_1st = torch.mean(torch.abs(diff_1st))
        if params.shape[0] > 2:
            diff_2nd = params[2:] - 2 * params[1:-1] + params[:-2]
            loss_2nd = torch.mean(torch.abs(diff_2nd))
        else:
            loss_2nd = torch.tensor(0.0).to(params.device)
        return loss_1st, loss_2nd

    def plot_loss_curves(self, save_path="training_loss.png"):
        """
        绘制 Loss 曲线并保存
        """
        if not self.loss_history:
            print("No loss history to plot.")
            return

        # 获取所有记录的 key
        keys = list(self.loss_history.keys())
        num_plots = len(keys)
        
        # 动态计算子图布局
        cols = 3
        rows = (num_plots + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        axes = axes.flatten()

        for i, key in enumerate(keys):
            ax = axes[i]
            values = self.loss_history[key]
            steps = range(len(values))
            
            ax.plot(steps, values, label=key, linewidth=2)
            ax.set_title(key)
            ax.set_xlabel("Iterations")
            ax.set_ylabel("Loss Value")
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.legend()

        # 隐藏多余的子图
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Loss curves saved to {save_path}")

    def get_pose(self, mask, depth, uv, freeze_scale=False):
        if freeze_scale:
            self.model.log_scale.requires_grad = False
        else:
            self.model.log_scale.requires_grad = True
        
        # 初始化 Loss 记录器
        self.loss_history = {
            'Total': [], 'Mask': [], 'Depth': [], 'UV': [], 
            'Viz': [], 'RegScale': [], 'Smooth1': [], 'Smooth2': []
        }

        # 创建保存目录
        os.makedirs("volume_render/debug_visuals", exist_ok=True)
        
        self.model.T.requires_grad = False
        self.model.log_scale.requires_grad = False
        for i in range(100):
            self.optimizer_stage1.zero_grad()
            render_weight, render_mask, render_depth, render_uv = self.model()
            # --- 4. Visibility Loss ---
            loss_viz = -(render_weight * render_mask).sum() / (render_mask.sum() + 1e-6)

            # --- 3. UV 监督 ---
            weight_mask = self.weights > 0.90
            if weight_mask.any():
                loss_uv = (self.weights.unsqueeze(-1) * F.l1_loss(render_uv, uv, reduction='none'))[weight_mask].sum() / (self.weights[weight_mask].sum() + 1e-6)
            else:
                loss_uv = torch.tensor(0.0).to(self.device)

            total_loss = self.w_uv * loss_uv + self.w_viz * loss_viz

            # --- 反向传播 ---
            total_loss.backward()
            self.optimizer_stage1.step()

        self.model.T.requires_grad = True
        self.model.log_scale.requires_grad = True
        for i in range(601):
            self.optimizer_stage2.zero_grad()

            render_weight, render_mask, render_depth, render_uv = self.model()

            # --- 1. Mask 监督 ---
            loss_mask = self.dice_loss(render_mask, mask.float())

            # --- 2. Depth 监督 ---
            soft_overlap = render_mask * mask.float() 
            weight_sum = soft_overlap.sum()
            if weight_sum > 1e-4:
                loss_depth = (F.l1_loss(render_depth, depth, reduction='none') * soft_overlap).sum() / weight_sum
            else:
                loss_depth = torch.tensor(0.0).to(self.device)

            # --- 3. UV 监督 ---
            weight_mask = self.weights > 0.90
            if weight_mask.any():
                loss_uv = (self.weights.unsqueeze(-1) * F.l1_loss(render_uv, uv, reduction='none'))[weight_mask].sum() / (self.weights[weight_mask].sum() + 1e-6)
            else:
                loss_uv = torch.tensor(0.0).to(self.device)

            # --- 4. Visibility Loss ---
            loss_viz = -(render_weight * render_mask).sum() / (render_mask.sum() + 1e-6)

            # --- 5. Scale 正则化 ---
            current_log_scale = self.model.log_scale
            loss_reg_scale_mag = torch.norm(current_log_scale)

            # --- 6. Smooth Loss ---
            pose_params = torch.cat([self.model.T, self.model.rot_6d], dim=-1)
            loss_smooth_1st, loss_smooth_2nd = self.smoothness_loss(pose_params)

            # --- 总 Loss ---
            total_loss = self.w_mask * loss_mask \
                    + self.w_depth * loss_depth \
                    + self.w_uv * loss_uv \
                    + self.w_viz * loss_viz \
                    + self.w_reg_mag * loss_reg_scale_mag \
                    + self.w_smooth_1st * loss_smooth_1st \
                    + self.w_smooth_2nd * loss_smooth_2nd

            # --- 记录数据 (使用 .item() 转为 Python float) ---
            self.loss_history['Total'].append(total_loss.item())
            self.loss_history['Mask'].append(loss_mask.item())
            self.loss_history['Depth'].append(loss_depth.item())
            self.loss_history['UV'].append(loss_uv.item())
            self.loss_history['Viz'].append(loss_viz.item())
            self.loss_history['RegScale'].append(loss_reg_scale_mag.item())
            self.loss_history['Smooth1'].append(loss_smooth_1st.item())
            self.loss_history['Smooth2'].append(loss_smooth_2nd.item())

            # --- 反向传播 ---
            total_loss.backward()
            self.optimizer_stage2.step()

            # --- 可视化 ---
            if i % 200 == 0:
                print(f"Iter {i}: Total Loss = {total_loss.item():.4f}")
                # 确保传入正确的参数
                visualize_result(render_weight, render_mask, render_depth, mask, depth, render_uv, self.weights, uv, save_dir=f"volume_render//step_{i}")
        
        # 训练结束后绘制曲线
        self.plot_loss_curves(save_path="volume_render//loss_curve.png")
        
        return self.model.get_object_pose()

def visualize_result(render_feature, render_mask, render_depth, mask, depth, uv, weight, gt_uv, save_dir):
    """
    可视化渲染结果并保存 (包含 Feature, Mask, Depth, UV)。
    Depth 显示范围已修改为动态适应当前图像内容。
    """
    os.makedirs(save_dir, exist_ok=True)

    # 1. 统一转换为 Numpy
    to_numpy = lambda x: x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    
    rf = to_numpy(render_feature)
    rm = to_numpy(render_mask)
    rd = to_numpy(render_depth)
    m = to_numpy(mask)
    d = to_numpy(depth)
    
    pred_uv_np = to_numpy(uv)
    gt_uv_np = to_numpy(gt_uv)
    w_np = to_numpy(weight)

    # 维度处理：确保 Mask/Depth 是 (N, H, W)
    if rm.ndim == 4: rm = rm.squeeze(1)
    if rd.ndim == 4: rd = rd.squeeze(1)
    if m.ndim == 4: m = m.squeeze(1)
    if d.ndim == 4: d = d.squeeze(1)

    # 获取 Batch Size 和 图像尺寸
    N, H, W = rm.shape[0], rm.shape[1], rm.shape[2]

    for i in range(N):
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # --- 计算动态 Depth Range (新增核心逻辑) ---
        # 1. 提取有效像素（Mask > 0 的区域），排除背景 0 值的影响
        valid_render_pixels = rd[i][rm[i] > 0]
        valid_gt_pixels = d[i][m[i] > 0]

        # 2. 计算 Render 和 GT 的并集范围，保证两者颜色标尺一致，便于肉眼对比
        # 初始化默认范围 (防止全是背景的情况)
        vmin_val, vmax_val = 0.5, 1.5 
        
        candidates = []
        if valid_render_pixels.size > 0:
            candidates.append((valid_render_pixels.min(), valid_render_pixels.max()))
        if valid_gt_pixels.size > 0:
            candidates.append((valid_gt_pixels.min(), valid_gt_pixels.max()))
        
        if candidates:
            # 取所有候选中的最小值作为 vmin，最大值作为 vmax
            vmin_val = min([x[0] for x in candidates])
            vmax_val = max([x[1] for x in candidates])
            
            # (可选) 如果 min == max，稍微扩展一下防止报错
            if vmin_val == vmax_val:
                vmin_val -= 0.1
                vmax_val += 0.1

        # --- 1. Render Feature (Masked) ---
        feat_data = rf[i]
        if feat_data.ndim == 3: 
            feat_data = np.mean(feat_data, axis=0)
        
        feat_masked = feat_data * rm[i]
        axes[0].imshow(feat_masked, cmap='viridis')
        axes[0].set_title(f"Render Feature")
        axes[0].axis('off')

        # --- 2. Render Depth (使用动态范围) ---
        depth_rendered = rd[i] * rm[i]
        # 这里使用计算好的 vmin_val, vmax_val
        im_render_depth = axes[1].imshow(depth_rendered, cmap='magma', vmin=vmin_val, vmax=vmax_val)
        plt.colorbar(im_render_depth, ax=axes[1], label=f'Depth [{vmin_val:.2f}, {vmax_val:.2f}]', fraction=0.046, pad=0.04)
        axes[1].set_title("Render Depth")
        axes[1].axis('off')

        # --- 3. Mask Comparison + UV Points ---
        # 叠加显示：R=Render, G=GT
        # 注意：为了显示清晰，背景设为黑色，这里用 stack 构建 RGB
        mask_diff = np.stack([rm[i], m[i], np.zeros_like(m[i])], axis=-1)
        axes[2].imshow(mask_diff)
        axes[2].set_title("Mask & UVs")
        axes[2].axis('off')

        scale = np.array([H, W]) 

        # A. GT UV
        curr_gt_uv = gt_uv_np[i]
        if curr_gt_uv.ndim == 1: curr_gt_uv = curr_gt_uv[None, :]
        pts_gt_pixel = curr_gt_uv * scale
        axes[2].scatter(
            pts_gt_pixel[:, 1], pts_gt_pixel[:, 0], 
            c='white', s=1, marker=',', linewidths=0, label='GT'
        )

        # B. Pred UV
        curr_pred_uv = pred_uv_np[i]
        pts_pred_pixel = curr_pred_uv * scale
        
        if w_np is not None:
            curr_weights = w_np[i]
            valid_mask = curr_weights > 0.95
            valid_pts = pts_pred_pixel[valid_mask]
        else:
            valid_pts = pts_pred_pixel

        if len(valid_pts) > 0:
            axes[2].scatter(
                valid_pts[:, 1], valid_pts[:, 0], 
                c='deepskyblue', s=1, marker=',', linewidths=0, label='Pred'
            )

        lgnd = axes[2].legend(loc='upper right', fontsize='small', framealpha=0.8, facecolor='gray')
        for handle in lgnd.legend_handles:
            handle.set_sizes([30.0]) 

        axes[2].set_xlim(0, W)
        axes[2].set_ylim(H, 0)

        # --- 4. GT Depth (使用动态范围) ---
        depth_gt = d[i] * m[i]
        # 同样使用统一的 vmin_val, vmax_val
        im_gt_depth = axes[3].imshow(depth_gt, cmap='magma', vmin=vmin_val, vmax=vmax_val)
        plt.colorbar(im_gt_depth, ax=axes[3], label='Depth Range', fraction=0.046, pad=0.04)
        axes[3].set_title("GT Depth")
        axes[3].axis('off')

        plt.tight_layout()
        save_path = os.path.join(save_dir, f"result_batch_{i:04d}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)

    print(f"可视化完成，共保存 {N} 张组合图至: {save_dir}")

visible_volume_getter = VolumeOptimizer(coords[...,1:], weights, Ks=Ks, init_poses=all_view_poses, render_size=render_size)

# with torch.no_grad():
#     # rendered_images 形状为 (1, H, W, 4)
#     render_weight, render_mask, render_depth, render_uv = visible_volume_getter.model()
# visualize_result(render_weight, render_mask, render_depth, masks, depths, render_uv, weights, uv, save_dir=f"volume_render//step_0")

poses = visible_volume_getter.get_pose(masks, depths, uv)