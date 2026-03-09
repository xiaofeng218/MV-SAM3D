def compute_patch_stats(
    attention: torch.Tensor,
    region_name: str = "image_cropped",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-latent spatial statistics (Mean Position & Variance) over patch tokens.
    Assumes the patches form a square grid.
    
    Args:
        attention: [B, L_latent, L_cond] attention weights, B dim must be 1
        region_name: Which region to analyze
        reduce_batch: Whether to average stats over the batch dimension. 
                      Defaults to False because averaging positions across different images usually makes no sense.
    
    Returns:
        mean_pos: [B, L_latent, 2] (y, x) normalized coordinates [0, 1]
                  If reduce_batch=True, returns [L_latent, 2]
        variance: [B, L_latent] spatial variance (spread)
                  If reduce_batch=True, returns [L_latent]
    """
    if region_name not in SLAT_CONDITION_LAYOUT:
        raise ValueError(f"Unknown region: {region_name}")
    
    region_start, region_end = SLAT_CONDITION_LAYOUT[region_name]
    
    # Extract patch tokens only (exclude CLS and Register)
    patch_start = region_start + PATCH_START
    patch_end = region_start + PATCH_END
    
    if patch_end > attention.shape[-1]:
        logger.warning(
            f"[compute_patch_stats] patch_end ({patch_end}) > attention L_cond ({attention.shape[-1]}), "
            f"adjusting to {region_end}"
        )
        patch_end = region_end
    
    # Get patch attention: [B, L_latent, num_patches]
    patch_attn = attention[:, :, patch_start:patch_end]
    
    B, L_latent, num_patches = patch_attn.shape
    if B != 1:
        raise ValueError(f"Unsupport batch num: {B}")
    
    # 1. Check consistency for square grid
    side_len = int(math.isqrt(num_patches))
    if side_len * side_len != num_patches:
        raise ValueError(f"Region '{region_name}' has {num_patches} patches, which is not a perfect square!")
        
    # 2. Normalize attention to be a valid Probability Mass Function (PMF)
    # Sum over patches must be 1.0 for expected value calculation
    patch_sum = patch_attn.sum(dim=-1, keepdim=True).clamp(min=1e-10)
    # pmf shape: [B, L_latent, num_patches]
    pmf = patch_attn / patch_sum 
    
    # 3. Create Coordinate Grid
    device = attention.device
    # Generate coordinates normalized to [0, 1]
    # usually consistent with image coordinates: y (H), x (W)
    rng = torch.linspace(0, 1, steps=side_len, device=device)
    grid_y, grid_x = torch.meshgrid(rng, rng, indexing="ij")
    
    # Flatten grid to match patch dimension: [num_patches]
    grid_y = grid_y.flatten() 
    grid_x = grid_x.flatten()
    
    # Expand grid for broadcasting: [1, 1, num_patches]
    grid_y = grid_y.view(1, 1, -1)
    grid_x = grid_x.view(1, 1, -1)
    
    # 4. Compute Mean Position (Expectation) -> First Moment
    # E[x] = sum(p * x)
    mu_y = (pmf * grid_y).sum(dim=-1) # [B, L_latent]
    mu_x = (pmf * grid_x).sum(dim=-1) # [B, L_latent]
    
    # Stack to get [B, L_latent, 2]
    mean_pos = torch.stack([mu_y, mu_x], dim=-1)
    
    # 5. Compute Variance (Spread) -> Second Central Moment
    # Var = sum(p * (x - mu)^2)
    # We compute total spatial variance: Var_total = Var_x + Var_y
    # This represents the "squared radius" of the attention blob
    
    # Reshape means for broadcasting: [B, L_latent, 1]
    mu_y_expanded = mu_y.unsqueeze(-1)
    mu_x_expanded = mu_x.unsqueeze(-1)
    
    dist_sq_y = (grid_y - mu_y_expanded).pow(2)
    dist_sq_x = (grid_x - mu_x_expanded).pow(2)
    
    # Total squared distance from centroid for each pixel
    dist_sq = dist_sq_y + dist_sq_x
    
    # Weighted sum of squared distances
    variance = (pmf * dist_sq).sum(dim=-1, keepdim=True) # [B, L_latent, 1]

    stats = torch.cat([variance, mean_pos], dim=-1)
        
    return stats.squeeze(0) # [B, L_latent, 2]


# =================== Foundation Pose: run_inference_embodied.py ==========================
def FP_pose_tracker(object_result: dict, Ks, view_images, view_depths, view_masks):
    fp_path = os.path.abspath("/root/MV-SAM3D/third_party/FoundationPose")
    if fp_path not in sys.path:
        sys.path.append(fp_path)
        sys.path.append(os.path.join(fp_path, "bundlesdf"))

    from third_party.FoundationPose.pose_tracker import FoundationPoseTracker
    mesh = object_result["glb"].copy()
    scale, rotation, translation = object_result["scale"], object_result["rotation"], object_result["translation"]
    # 1. 叠加缩放
    # 如果 scale 是一个标量，它会等比例缩放；如果是 [sx, sy, sz]，则非等比例缩放
    trans = Transform3d().scale(scale)
    trans_matrix = trans.get_matrix()[0].cpu().numpy()
    mesh.apply_transform(trans_matrix.T)

     # Z-up to Y-up 矩阵

    # =========== 预测的第一帧位姿转化为 FP 的位姿形式 =================
    # # PyTorch3D Pose 矩阵
    z2y_mat = np.array([
        [1, 0, 0, 0],
        [0, 0, -1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    R = quaternion_to_matrix(torch.tensor(rotation).float().unsqueeze(0))
    T = torch.tensor(translation).float().reshape(1, 3)
    
    pose_transform = Transform3d().rotate(R).translate(T)
    # 注意：PyTorch3D 矩阵通常是 Row-major 存储，这里转为 numpy 4x4
    pose_mat = pose_transform.get_matrix().squeeze(0).cpu().numpy()
    
    # 串联变换 (顶点 v @ Z2Y.T @ Pose @ Extrinsic.T)
    # 在 trimesh 中 add_geometry(transform=...) 预期的是 column-major 
    # 但由于我们这里算的是顶点变换流，组合如下：
    pose = z2y_mat.T @ pose_mat

    pose[:, :2] *= -1 
    
    tracker = FoundationPoseTracker(mesh, Ks[0])
    poses = tracker.run_sequence(view_images, view_depths, view_masks, Ks, initial_pose=pose.T)

    all_view_poses = []
    z2y_mat = torch.tensor([
        [1, 0, 0, 0],
        [0, 0, -1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1]
    ]).float()
    for i, pose_view in enumerate(poses):
        mat = torch.tensor(pose_view).T
        mat[:, :2] *= -1

        mat = z2y_mat @ mat

        R = mat[:3, :3].unsqueeze(0)
        T = mat[3, :3].unsqueeze(0)
        quat = matrix_to_quaternion(R)
        
        all_view_poses.append({
            "scale": scale,
            "rotation": quat,
            "translation": translation,
        })
    
    return all_view_poses

import pickle
import lzma
import os
import numpy as np
def save_fp_inputs(result, intrinsics, images, depths, masks, filename="fp_debug_data.pkl"):
    """
    保存 FP_pose_tracker 的所有输入参数
    """
    print(f"正在保存调试数据至 {filename}...")
    
    # 提取并整理 result 中的关键信息
    # 注意：trimesh 对象可以直接被 pickle 序列化
    save_data = {
        "result": {
            "mesh": result["glb"].copy(), # trimesh.Trimesh
            "scale": result["scale"],
            "rotation": result["rotation"],
            "translation": result["translation"]
        },
        "intrinsics": intrinsics, # np.ndarray (3,3)
        "view_images": images,    # List of np.ndarray 或 np.ndarray
        "view_depths": depths,    # List of np.ndarray 或 np.ndarray
        "view_masks": masks       # List of np.ndarray 或 np.ndarray
    }

    # 使用压缩模式保存，节省磁盘空间（尤其是有大量深度图时）
    with lzma.open(filename, "wb") as f:
        pickle.dump(save_data, f)
    print(f"保存完成！文件大小: {os.path.getsize(filename) / 1024**2:.2f} MB")

# del inference
# import gc
# torch.cuda.empty_cache()
# gc.collect()
# Ks = [K.cpu().numpy() for K in result['Ks']]
# depths = [depth.cpu().numpy() for depth in result['depths']]
# # debug
# # save_fp_inputs(result, Ks, view_images, depths, view_masks)
# # exit(0)
# all_view_poses = FP_pose_tracker(result, Ks, view_images, depths, view_masks)


# inference_pipeline: 2049

def opt_pose_for_all_view(
        self,
        first_view_pose: dict,
        volume_regist_dicts: List[dict], 
        coords: torch.Tensor, #[M] 
        fov: float
    ):
        from sam3d_objects.utils.kalman_filter_6d import KalmanFilterTorch
        from sam3d_objects.utils.visible_volume import VolumeOptimizer
        raw_poses = []
        # use kf to get a smoother result
        #kf_filter = KalmanFilterTorch(device=DEVICE)
        visible_volume_getter = VolumeOptimizer(coords[...,1:], volume_regist_dicts[0]["weight"], init_R=first_view_pose["rotation"][0], 
                                                init_S=first_view_pose["scale"][0], init_T=first_view_pose["translation"][0], init_fov=fov)
        for view_idx, view_dict in enumerate(volume_regist_dicts):
            if view_idx == 0:
                view_pose = visible_volume_getter.get_pose(view_dict["weight"], view_dict["mask"], view_dict["pts"])
            else:
                view_pose = visible_volume_getter.get_pose(view_dict["weight"], view_dict["mask"], view_dict["pts"], freeze_scale=True)
            
            quat, T, S = view_pose["quaternion"], view_pose["translation"], view_pose["scale"]

            raw_pose = {"rotation": quat, "translation": T, "scale": S}

            # # Kalman Filter
            # if view_idx == 0:
            #     kf_filter.initiate(T, quat)
            #     raw_pose = {"rotation": quat, "translation": T, "scale": S}
            # else:
            #     kf_filter.predict()
            #     kf_filter.update(T, quat, fitness_score=loss)
            #     T_smooth, quat_smooth = kf_filter.current_pose
            #     T_smooth = T_smooth.reshape(*T.shape)
            #     quat_smooth = quat_smooth.reshape(*quat.shape)
            #     raw_pose = {"rotation": quat_smooth, "translation": T_smooth, "scale": S}
            raw_poses.append(raw_pose)
        
        return raw_poses