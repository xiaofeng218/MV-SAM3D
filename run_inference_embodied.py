"""
SAM 3D Objects Weighted Inference Script

This script extends the standard inference with attention-based weighted fusion.
Instead of simple averaging across views, it uses attention entropy to determine
per-latent fusion weights.

Key features:
    - Per-latent weighting based on attention entropy
    - Configurable weighting parameters (alpha, layer, step)
    - Optional visualization of weights and entropy
    - Extensible architecture for adding new confidence factors
    - Support for external pointmaps from DA3 (Depth Anything 3)
    - GLB merge visualization (SAM3D output + DA3 scene)

Usage:
    # Basic weighted inference (default: use entropy weighting)
    python run_inference_weighted.py --input_path ./data --mask_prompt stuffed_toy --image_names 0,1,2,3
    
    # Disable weighting (simple average, like original)
    python run_inference_weighted.py --input_path ./data --mask_prompt stuffed_toy --image_names 0,1,2,3 --no_weighting
    
    # With visualization
    python run_inference_weighted.py --input_path ./data --mask_prompt stuffed_toy --image_names 0,1,2,3 --visualize_weights
    
    # Custom weighting parameters
    python run_inference_weighted.py --input_path ./data --mask_prompt stuffed_toy --image_names 0,1,2,3 \
        --entropy_alpha 3.0 --attention_layer 6 --attention_step 0
    
    # Use external pointmaps from DA3 (Depth Anything 3) and merge GLB for comparison
    # First run: python scripts/run_da3.py --image_dir ./data/example/images --output_dir ./da3_outputs/example
    # Then:
    python run_inference_weighted.py --input_path ./data --mask_prompt stuffed_toy --image_names 0,1,2,3 \
        --da3_output ./da3_outputs/example/da3_output.npz --merge_da3_glb
"""
import sys
import argparse
from pathlib import Path
import subprocess
import tempfile
import shutil
from typing import List, Optional
from datetime import datetime
import numpy as np
import torch
from loguru import logger
import torch
from PIL import Image as PILImage
import os
import torch.nn.functional as F

from sam3d_objects.utils.latent_weighting import WeightingConfig

import trimesh

# Import inference code
sys.path.append("notebook")
from inference import Inference
from load_images_and_masks import load_images_and_masks_from_path, load_hand_masks_and_poses_from_path
from sam3d_objects.utils.mano_hand_mesh import HandProcessor

from sam3d_objects.data.dataset.tdfy.img_and_mask_transforms import SSIPointmapNormalizer

def convert_da3_extrinsics_to_camera_poses(
    da3_extrinsics: np.ndarray,
) -> List[dict]:
    """
    Convert DA3 extrinsics (world-to-camera) to camera_poses format.
    
    DA3 extrinsics are (N, 3, 4) or (N, 4, 4) w2c matrices.
    
    Args:
        da3_extrinsics: DA3 camera extrinsics, shape (N, 3, 4) or (N, 4, 4)
    
    Returns:
        List of camera pose dicts, each containing:
            - 'view_idx': int
            - 'c2w': (4, 4) camera-to-world matrix
            - 'w2c': (4, 4) world-to-camera matrix
            - 'R_c2w': (3, 3) rotation matrix
            - 't_c2w': (3,) translation vector
            - 'camera_position': (3,) camera position in world coordinates
    """
    num_views = da3_extrinsics.shape[0]
    camera_poses = []
    
    for view_idx in range(num_views):
        w2c_raw = da3_extrinsics[view_idx]  # (3, 4) or (4, 4)
        
        # Convert to (4, 4) format
        if w2c_raw.shape == (3, 4):
            w2c = np.eye(4)
            w2c[:3, :] = w2c_raw
        else:
            w2c = w2c_raw
        
        # Compute c2w = inv(w2c)
        c2w = np.linalg.inv(w2c)
        
        # Extract rotation and translation
        R_c2w = c2w[:3, :3]
        t_c2w = c2w[:3, 3]
        camera_position = t_c2w  # Camera position is the translation part of c2w
        
        camera_poses.append({
            'view_idx': view_idx,
            'c2w': c2w,
            'w2c': w2c,
            'R_c2w': R_c2w,
            't_c2w': t_c2w,
            'camera_position': camera_position,
        })
    
    logger.info(f"[DA3 Extrinsics] Converted {num_views} extrinsics to camera poses")
    return camera_poses

def overlay_sam3d_on_pointmap(
    merged_scene,
    sam3d_glb_path: Path,
    input_pointmap,
    sam3d_pose: dict,
    input_mask = None,
    input_image = None,
    left_hand_mesh = None,
    right_hand_mesh = None,
    view_index: int = 0,
    pointmap_scale: Optional[np.ndarray] = None,
    pointmap_shift: Optional[np.ndarray] = None,
    input_extrinsic: Optional[np.ndarray] = None,
) -> Optional[Path]:
    #- X: 左 (正)
    #- Y: 上 (正，但物体在图像中心偏上时为负)
    #- Z: 前 (正，远离相机)
    try:
        import trimesh
        from pytorch3d.transforms import quaternion_to_matrix, Transform3d
    except ImportError:
        print("Required libraries (trimesh, pytorch3d) not installed")
        return None
    
    if not sam3d_glb_path.exists():
        return None
    
    try:
        # ============= 1. 处理背景点云 ==============
        pm_np = input_pointmap
        if torch.is_tensor(pm_np):
            pm_tensor = pm_np.detach().cpu()
        else:
            pm_tensor = torch.from_numpy(pm_np).float()
            
        while pm_tensor.ndim > 3:
            pm_tensor = pm_tensor[0]
        
        if pm_tensor.ndim == 3 and pm_tensor.shape[0] != 3:
            pm_tensor = pm_tensor.permute(2, 0, 1)
        
        # 反归一化
        if pointmap_scale is not None and pointmap_shift is not None:
            normalizer = SSIPointmapNormalizer()
            scale_t = torch.as_tensor(pointmap_scale).float().view(-1)
            shift_t = torch.as_tensor(pointmap_shift).float().view(-1)
            pm_tensor = normalizer.denormalize(pm_tensor, scale_t, shift_t)
        
        pm_np = pm_tensor.permute(1, 2, 0).numpy()
        H, W = pm_np.shape[:2]
        
        # 颜色处理
        colors = None
        if input_image is not None:
            # 1. 判断并转换 torch.Tensor
            if torch.is_tensor(input_image):
                # 移至 CPU, 脱离梯度, 转为 numpy
                img_np = input_image.detach().cpu().numpy()

                while img_np.ndim > 3:
                    img_np = img_np[0]
                
                # 如果是 (C, H, W) 格式 (PyTorch 常用)，转为 (H, W, C)
                if img_np.ndim == 3 and img_np.shape[0] in [1, 3, 4]:
                    img_np = img_np.transpose(1, 2, 0)
            else:
                # 原有的 PIL 或 numpy 处理逻辑
                img_np = np.array(input_image.convert("RGB")) if hasattr(input_image, 'convert') else input_image
            
            # 2. 统一处理尺寸缩放
            if img_np.shape[:2] != (H, W):
                img_pil = PILImage.fromarray(img_np.astype(np.uint8))
                img_np = np.array(img_pil.resize((W, H), PILImage.BILINEAR))
            
            # 3. 展平颜色通道
            colors = img_np.reshape(-1, 3)

        if input_mask is not None:
            # 1. 判断并转换 torch.Tensor
            if torch.is_tensor(input_mask):
                # 移至 CPU, 脱离梯度, 转为 numpy
                mask_np = input_mask.detach().cpu().numpy()
            else:
                # 原有的 PIL 或 numpy 处理逻辑
                mask_np = np.array(input_mask)
            
            while mask_np.ndim > 2:
                mask_np = mask_np[0]
            
            # 2. 统一处理尺寸缩放
            if mask_np.shape[:2] != (H, W):
                mask_pil = PILImage.fromarray(mask_np.astype(np.uint8))
                mask_np = np.array(mask_pil.resize((W, H), PILImage.NEAREST))
            
            # 3. 展平
            mask = mask_np.reshape(-1)
        else: 
            mask = np.zeros(H * W)
        
        valid_mask = np.all(np.isfinite(pm_np), axis=-1)
        pm_points = pm_np[valid_mask].reshape(-1, 3)
        colors = colors.reshape(H, W, 3)[valid_mask].reshape(-1, 3) if colors is not None else np.full((len(pm_points), 3), 128)

        # 如果输入了mask，就只保留背景，去掉前景物体
        pm_points = pm_points[mask == 0]
        colors = colors[mask == 0]
        
        # 下采样并添加点云
        if len(pm_points) > 100000:
            step = len(pm_points) // 100000
            pm_points, colors = pm_points[::step], colors[::step]
        
        pc_node_name = f"view_{view_index}_pointcloud"
        point_cloud = trimesh.points.PointCloud(vertices=pm_points, colors=colors)
        if input_extrinsic is not None:
            point_cloud.apply_transform(input_extrinsic)
        merged_scene.add_geometry(point_cloud, node_name=pc_node_name)

        # ======================= 2. 处理 SAM3D Mesh =====================
        # A. 计算 4x4 变换矩阵
        scale = sam3d_pose.get('scale', np.ones(3)).flatten()
        rotation_quat = sam3d_pose.get('rotation', np.array([1, 0, 0, 0])).flatten()
        translation = sam3d_pose.get('translation', np.zeros(3)).flatten()
        
        # Z-up to Y-up 矩阵
        z2y_mat = np.array([
            [1, 0, 0, 0],
            [0, 0, -1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # PyTorch3D Pose 矩阵
        R = quaternion_to_matrix(torch.tensor(rotation_quat).float().unsqueeze(0))
        S = torch.tensor(scale).float().reshape(1, 3)
        T = torch.tensor(translation).float().reshape(1, 3)
        
        pose_transform = Transform3d().scale(S).rotate(R).translate(T)
        # 注意：PyTorch3D 矩阵通常是 Row-major 存储，这里转为 numpy 4x4
        pose_mat = pose_transform.get_matrix().squeeze(0).cpu().numpy()
        
        # 串联变换 (顶点 v @ Z2Y.T @ Pose @ Extrinsic.T)
        # 在 trimesh 中 add_geometry(transform=...) 预期的是 column-major 
        # 但由于我们这里算的是顶点变换流，组合如下：
        final_transform = z2y_mat.T @ pose_mat
        if input_extrinsic is not None:
            final_transform = final_transform @ input_extrinsic.T

        # B. 检查并加载唯一几何体
        # 使用文件名作为 Key 确保唯一性
        sam3d_geo_id = f"sam3d_geometry_{sam3d_glb_path.stem}"
        
        if sam3d_geo_id not in merged_scene.geometry:
            temp_scene = trimesh.load(str(sam3d_glb_path))
            # 从加载的场景中提取第一个几何体（SAM3D GLB 通常只有一个主体）
            if isinstance(temp_scene, trimesh.Scene):
                if len(temp_scene.geometry) > 0:
                    first_key = list(temp_scene.geometry.keys())[0]
                    base_geometry = temp_scene.geometry[first_key]
                else:
                    return None
            else:
                base_geometry = temp_scene
            # 将原始几何体存入公共库
            merged_scene.geometry[sam3d_geo_id] = base_geometry
        else:
            base_geometry = merged_scene.geometry[sam3d_geo_id]

        # C. 增加节点实例
        merged_scene.add_geometry(
            geometry=base_geometry,
            node_name=f"view_{view_index}_sam3d_instance",
            transform=final_transform.T,
        )

        # ============== 3. 添加手部mesh ====================
        for is_right, hand_mesh in enumerate([left_hand_mesh, right_hand_mesh]):
            if hand_mesh is None:
                continue

            # Convert Hand Mesh from OpenCV to PyTorch3D coordinate system
            # (Flip X and Y axes) to match the input_pointmap and expected input_extrinsic space
            opencv_to_pytorch3d = np.eye(4)
            opencv_to_pytorch3d[0, 0] = -1
            opencv_to_pytorch3d[1, 1] = -1
            hand_mesh.apply_transform(opencv_to_pytorch3d)
            
            if input_extrinsic is not None:
                hand_mesh.apply_transform(input_extrinsic)
            
            pc_node_name = f"view_{view_index}_hand_{'right' if is_right else 'left'}"
            merged_scene.add_geometry(hand_mesh, node_name=pc_node_name)

        return True
        
    except Exception as e:
        print(f"Error in overlay: {e}")
        return None
    

def parse_image_names(image_names_str: Optional[str]) -> Optional[List[str]]:
    """Parse image names string."""
    if image_names_str is None or image_names_str == "":
        return None
    names = [x.strip() for x in image_names_str.split(",") if x.strip()]
    return names if names else None


def get_output_dir(
    input_path: Path, 
    mask_prompt: Optional[str] = None, 
    image_names: Optional[List[str]] = None,
    is_single_view: bool = False,
    use_weighting: bool = True,
    entropy_alpha: float = 30.0,
) -> Path:
    """Create output directory based on input path and parameters."""
    visualization_dir = Path("visualization")
    visualization_dir.mkdir(exist_ok=True)
    
    if mask_prompt:
        dir_name = mask_prompt
    else:
        dir_name = input_path.name if input_path.is_dir() else input_path.parent.name
    
    # Add weighting suffix with alpha value
    if use_weighting:
        # Format alpha: remove trailing zeros, e.g., 5.0 -> "5", 5.5 -> "5.5"
        alpha_str = f"{entropy_alpha:g}"
        suffix = f"_weighted_a{alpha_str}"
    else:
        suffix = "_avg"
    
    if is_single_view:
        if image_names and len(image_names) == 1:
            safe_name = image_names[0].replace("/", "_").replace("\\", "_")
            dir_name = f"{dir_name}_{safe_name}{suffix}"
        else:
            dir_name = f"{dir_name}_single{suffix}"
    elif image_names:
        if len(image_names) == 1:
            safe_name = image_names[0].replace("/", "_").replace("\\", "_")
            dir_name = f"{dir_name}_{safe_name}{suffix}"
        else:
            safe_names = [name.replace("/", "_").replace("\\", "_") for name in image_names]
            dir_name = f"{dir_name}_{'_'.join(safe_names[:3])}{suffix}"
            if len(safe_names) > 3:
                dir_name += f"_and_{len(safe_names)-3}_more"
    else:
        dir_name = f"{dir_name}_multiview{suffix}"
    
    # Add timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"{dir_name}_{timestamp}"
    
    output_dir = visualization_dir / dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Output directory: {output_dir}")
    return output_dir


def move_to_cpu(data):
    """
    递归地将字典、列表或元组中的所有 torch.Tensor 转移到 CPU。
    """
    if isinstance(data, torch.Tensor):
        return data.cpu()
    elif isinstance(data, dict):
        return {k: move_to_cpu(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [move_to_cpu(v) for v in data]
    elif isinstance(data, tuple):
        return tuple(move_to_cpu(v) for v in data)
    else:
        # 对于 numpy 数组、字符串、数值等其他类型，原样返回
        return data

def get_mesh_from_manoparam(hand_data, hand_proc):
    is_right = hand_data["right"][0]
    hand_mesh, _ = hand_proc.reconstruct_hand_from_mano(hand_data, is_right)

    # pytorch3d mesh to trimesh
    verts = hand_mesh.verts_padded().squeeze(0).cpu().numpy()
    faces = hand_mesh.faces_padded().squeeze(0).cpu().numpy()
    hand_trimesh = trimesh.Trimesh(vertices=verts, faces=faces)

    return hand_trimesh

def run_weighted_inference(
    input_path: Path,
    mask_prompt: Optional[str] = None,
    image_names: Optional[List[str]] = None,
    seed: int = 42,
    stage1_steps: int = 50,
    stage2_steps: int = 25,
    decode_formats: List[str] = None,
    model_tag: str = "hf",
    # Weighting parameters
    use_weighting: bool = True,
    entropy_alpha: float = 30.0,
    attention_layer: int = 6,
    attention_step: int = 0,
    min_weight: float = 0.01,
    # External pointmap (from DA3 etc.)
    da3_output_path: str = None,
    # External handpose (from Haptic etc.)
    hand_pose_path: Optional[str] = None,
    # Weight source selection
    weight_source: str = "entropy",  # "entropy", "visibility", "mixed"
):
    """
    Run weighted inference.
    
    Args:
        input_path: Input path
        mask_prompt: Mask folder name
        image_names: List of image names
        seed: Random seed
        stage1_steps: Stage 1 inference steps
        stage2_steps: Stage 2 inference steps
        decode_formats: List of decode formats
        model_tag: Model tag
        use_weighting: Whether to use entropy-based weighting (default True)
        entropy_alpha: Gibbs temperature for entropy weighting
        attention_layer: Which layer to use for weight computation
        attention_step: Which step to use for weight computation
        min_weight: Minimum weight to prevent complete zeroing
        visualize_weights: Whether to save weight visualizations
        save_attention: Whether to save attention weights
        attention_layers_to_save: Which layers to save attention for
        save_coords: Whether to save 3D coordinates
        save_stage2_init: Whether to save Stage 2 initial latent for stability analysis
        da3_output_path: Path to DA3 output npz file (from run_da3.py), Must be provided
    """
    config_path = f"checkpoints/{model_tag}/pipeline.yaml"
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Model config file not found: {config_path}")
    
    # Object Generation Model
    logger.info(f"Loading model: {config_path}")
    inference = Inference(config_path, compile=False)
    
    if hasattr(inference._pipeline, 'rendering_engine'):
        if inference._pipeline.rendering_engine != "pytorch3d":
            logger.warning(f"Rendering engine is set to {inference._pipeline.rendering_engine}, changing to pytorch3d")
            inference._pipeline.rendering_engine = "pytorch3d"
    
    logger.info(f"Loading data: {input_path}")
    if mask_prompt:
        logger.info(f"Mask prompt: {mask_prompt}")
    
    view_images, view_masks = load_images_and_masks_from_path( 
        input_path=input_path,
        mask_prompt=mask_prompt,
        image_names=image_names,
    )
    
    num_views = len(view_images)
    logger.info(f"Successfully loaded {num_views} views")
    
    # ================= Load external pointmaps from DA3 =========================
    assert da3_output_path is not None
    view_pointmaps = None
    da3_extrinsics = None  # Camera extrinsics for alignment
    da3_intrinsics = None  # Camera intrinsics (if available)
    da3_depths = None # depths
    da3_pointmaps = None  # Raw pointmaps for alignment visualization
    da3_path = Path(da3_output_path)
    if not da3_path.exists():
        raise FileNotFoundError(
            f"DA3 output file not found: {da3_path}\n"
            f"Please run: python scripts/run_da3.py --image_dir <your_image_dir> --output_dir <output_dir>"
        )
    logger.info(f"Loading external pointmaps from DA3: {da3_path}")
    da3_data = dict(np.load(da3_path))
    # filter input depth data
    if image_names is not None:
        image_names_candidates = [i + ".png" for i in image_names] + [i + ".jpg" for i in image_names]
        da3_view_idx = [i for i, j in enumerate(da3_data["image_files"]) if Path(str(j)).name in image_names_candidates]
    else:
        da3_view_idx = range(len(da3_data["image_files"]))
    # Check if pointmaps_sam3d exists
    if "pointmaps_sam3d" not in da3_data:
        raise ValueError(
            f"No 'pointmaps_sam3d' found in DA3 output: {da3_path}\n"
            f"Available keys: {list(da3_data.keys())}\n"
            f"Please regenerate DA3 output with the latest run_da3.py script."
        )
    da3_depths = da3_data["depth"][da3_view_idx]
    da3_pointmaps = da3_data["pointmaps_sam3d"][da3_view_idx]
    da3_extrinsics = da3_data["extrinsics"][da3_view_idx]
    da3_intrinsics = da3_data["intrinsics"][da3_view_idx]
    # Check if number of pointmaps matches number of views
    if da3_pointmaps.shape[0] < num_views:
        raise ValueError(
            f"DA3 pointmap count mismatch!\n"
            f"  DA3 has {da3_pointmaps.shape[0]} pointmaps\n"
            f"  But inference needs {num_views} views\n"
            f"  DA3 output: {da3_path}\n"
            f"Please ensure DA3 was run on the SAME images you're using for inference.\n"
            f"Run: python scripts/run_da3.py --image_dir <correct_image_dir> --output_dir <output_dir>"
        )
    elif da3_pointmaps.shape[0] > num_views:
        # If DA3 has more pointmaps, use first N (this is acceptable)
        logger.warning(f"  DA3 has {da3_pointmaps.shape[0]} pointmaps but only {num_views} views, using first {num_views}")
    # Exact match
    view_pointmaps = [da3_pointmaps[i] for i in range(num_views)]
    view_Ks = [da3_intrinsics[i] for i in range(num_views)]
    view_depths = [da3_depths[i] for i in range(num_views)]
    logger.info(f"  Successfully loaded {num_views} external pointmaps from DA3")

    # ================= Load Hand Pose from Haptic =========================
    left_hand_pose, right_hand_pose, hand_proc = None, None, None
    if hand_pose_path is not None:
        right_hand_pose, left_hand_pose = load_hand_masks_and_poses_from_path(hand_pose_path, image_names) 
        hand_proc = HandProcessor("cuda")
        
    output_dir = get_output_dir(input_path, mask_prompt, image_names, use_weighting, entropy_alpha)
    
    # Setup logging
    log_file = output_dir / "inference.log"
    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="INFO",
    )
    
    decode_formats = decode_formats or ["gaussian", "mesh"]
    
    # Setup weighting config
    weighting_config = WeightingConfig(
        use_entropy=use_weighting,
        entropy_alpha=entropy_alpha,
        attention_layer=attention_layer,
        attention_step=attention_step,
        min_weight=min_weight,
        weight_source=weight_source,
    )
    
    logger.info(f"Weighting config: use_weighting={use_weighting}, weight_source={weight_source}, "
                f"entropy_alpha={entropy_alpha},"
                f"layer={attention_layer}, step={attention_step}, min_weight={min_weight}")
    logger.info(f"Multi-view inference mode ({'weighted' if use_weighting else 'average'})")

    result = inference._pipeline.run_multi_view(
        view_images=view_images,
        view_masks=view_masks,
        view_pointmaps=view_pointmaps,  # External pointmaps from DA3
        view_Ks=view_Ks,
        view_depths=view_depths,
        seed=seed,
        mode="multidiffusion",
        stage1_inference_steps=stage1_steps,
        stage2_inference_steps=stage2_steps,
        decode_formats=decode_formats,
        with_mesh_postprocess=False,
        with_texture_baking=False,
        use_vertex_color=True,
        hand_pose=[right_hand_pose, left_hand_pose],
        # Pass weighting config for weighted fusion
        weighting_config=weighting_config if use_weighting else None,
        requrie_all_view_poses=True
    )

    result = move_to_cpu(result)
    all_view_poses = result["all_view_poses"]
    left_hand_pose, right_hand_pose = result["left_hand_pose"], result["right_hand_pose"]

    # save valid images to visualization folder
    if "valid_view_ids" in result:
        valid_view_ids = result["valid_view_ids"]
        images_folder = output_dir / "valid_images"
        images_folder.mkdir(parents=True, exist_ok=True)
        for view_idx in valid_view_ids:
            view_image = view_images[view_idx]
            save_path = images_folder / f"{view_idx}.png"
            pil_image = PILImage.fromarray(view_image)
            pil_image.save(save_path)
        
    # Save results
    saved_files = []
    
    # 保存结果
    glb_path = None
    if 'glb' in result and result['glb'] is not None:
        # =========== Save Object ============ 
        glb_path = output_dir / "result.glb"
        result['glb'].export(str(glb_path))
        saved_files.append("result.glb")
        print(f"✓ GLB file saved to: {glb_path}")

        # =========== Save first view scene ============
        # Overlay SAM3D result on input pointmap just for the first view
        # Prepare pose parameters for alignment
        # Note: SAM3D pose parameters are already in real-world scale
        import trimesh
        first_view_merged_scene = trimesh.Scene()
        first_view_glb_output_path=str(glb_path.parent) + f"/scene.glb"
        first_view_sam3d_pose = {}
        if 'scale' in result:
            first_view_sam3d_pose['scale'] = result['scale'].cpu().numpy() if torch.is_tensor(result['scale']) else result['scale']
        if 'rotation' in result:
            first_view_sam3d_pose['rotation'] = result['rotation'].cpu().numpy() if torch.is_tensor(result['rotation']) else result['rotation']
        if 'translation' in result:
            first_view_sam3d_pose['translation'] = result['translation'].cpu().numpy() if torch.is_tensor(result['translation']) else result['translation']

        if first_view_sam3d_pose:
            pointmap_data = result['raw_pointmaps'][0]
            input_image = result["raw_images"][0]
            input_mask = result["raw_masks"][0] # 决定是否可视化物体部分以及手部分点云
            first_view_left_hand_pose, first_view_left_hand_mesh = None, None 
            if left_hand_pose[0] is not None:
                first_view_left_hand_pose = left_hand_pose[0]
                first_view_left_hand_mesh = get_mesh_from_manoparam(first_view_left_hand_pose, hand_proc)
                input_mask = input_mask.cpu().bool() | first_view_left_hand_pose["mask"].cpu().bool()
            if right_hand_pose[0] is not None:
                first_view_right_hand_pose = right_hand_pose[0]
                first_view_right_hand_mesh = get_mesh_from_manoparam(first_view_right_hand_pose, hand_proc)
                input_mask = input_mask.cpu().bool() | first_view_right_hand_pose["mask"].cpu().bool()
            logger.info(f"[Overlay] Using raw_view_pointmaps[{0}] (metric)")
            if pointmap_data is not None:
                overlay_sam3d_on_pointmap(
                    first_view_merged_scene,
                    glb_path,
                    pointmap_data,
                    first_view_sam3d_pose,
                    input_mask=input_mask,
                    input_image=input_image,
                    left_hand_mesh=first_view_left_hand_mesh,
                    right_hand_mesh=first_view_right_hand_mesh,
                    view_index=0,
                )
            else:
                logger.warning("Cannot create overlay: missing input pointmap")
        # Export
        logger.info(f"Exporting first view overlay GLB to: {first_view_glb_output_path}")
        first_view_merged_scene.export(first_view_glb_output_path)

    
        # =========== Save all view scene ============
        # Overlay SAM3D result on input pointmap for pose visualization
        # Only overlay on actually used pointmaps
        # all_view_poses = result.get("all_view_poses_decoded", None)
        if all_view_poses:
            merged_scene = trimesh.Scene()
            glb_output_path=str(glb_path.parent) + f"/overlay.glb"
            camera_poses_da3 = convert_da3_extrinsics_to_camera_poses(da3_extrinsics)
            for view_idx in range(len(all_view_poses)):
                pose_result = all_view_poses[view_idx]
                sam3d_pose = {}
                if 'scale' in pose_result:
                    sam3d_pose['scale'] = pose_result['scale'].cpu().numpy() if torch.is_tensor(pose_result['scale']) else pose_result['scale']
                if 'rotation' in pose_result:
                    sam3d_pose['rotation'] = pose_result['rotation'].cpu().numpy() if torch.is_tensor(pose_result['rotation']) else pose_result['rotation']
                if 'translation' in pose_result:
                    sam3d_pose['translation'] = pose_result['translation'].cpu().numpy() if torch.is_tensor(pose_result['translation']) else pose_result['translation']

                if sam3d_pose:
                    pm_shift_np = None
                    pm_scale_np = None

                    pointmap_data = result['raw_pointmaps'][view_idx]
                    input_image = result["raw_images"][view_idx]
                    input_mask = result["raw_masks"][view_idx]
                    
                    left_hand_mesh, right_hand_mesh = None, None
                    if left_hand_pose[view_idx] is not None:
                        view_left_hand_pose = left_hand_pose[view_idx]
                        left_hand_mesh = get_mesh_from_manoparam(view_left_hand_pose, hand_proc)
                        input_mask = input_mask.cpu().bool() | view_left_hand_pose["mask"].cpu().bool()
                    if right_hand_pose[view_idx] is not None:
                        view_right_hand_pose = right_hand_pose[view_idx]
                        right_hand_mesh = get_mesh_from_manoparam(view_right_hand_pose, hand_proc)
                        input_mask = input_mask.cpu().bool() | view_right_hand_pose["mask"].cpu().bool()

                    logger.info(f"[Overlay] Using raw_view_pointmaps[{view_idx}] (metric)")
                    c2w = camera_poses_da3[view_idx]["c2w"]
                    # pointmap经过了camera_to_pytorch3d: (x, y, z) -> (-x, -y, z)处理，应用同样的处理到c2w
                    c2w[:, :2] *= -1

                    overlay_sam3d_on_pointmap(
                        merged_scene,
                        glb_path,
                        pointmap_data,
                        sam3d_pose,
                        input_mask=input_mask,
                        input_image=input_image,
                        left_hand_mesh=left_hand_mesh,
                        right_hand_mesh=right_hand_mesh,
                        view_index=view_idx,
                        pointmap_scale=pm_scale_np,
                        pointmap_shift=pm_shift_np,
                        input_extrinsic=c2w,
                    )

            # Export
            logger.info(f"Exporting overlay GLB to: {glb_output_path}")
            merged_scene.export(glb_output_path)
        
    # output savefiles
    print(f"\n{'='*60}")
    print(f"All output files saved to: {output_dir}")
    print(f"Saved files: {', '.join(saved_files)}")
    print(f"{'='*60}")

def main():
    parser = argparse.ArgumentParser(
        description="SAM 3D Objects Weighted Inference - Per-latent weighted multi-view fusion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # Input/Output
    parser.add_argument("--input_path", type=str, required=True, help="Input path")
    parser.add_argument("--mask_prompt", type=str, default=None, help="Mask folder name")
    parser.add_argument("--max_image_num", type=int, default=-1, help="max image num")
    parser.add_argument("--model_tag", type=str, default="hf", help="Model tag")
    
    # Inference parameters
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--stage1_steps", type=int, default=50, help="Stage 1 steps")
    parser.add_argument("--stage2_steps", type=int, default=25, help="Stage 2 steps")
    parser.add_argument("--decode_formats", type=str, default="gaussian,mesh", help="Decode formats")
    
    # Weighting parameters
    parser.add_argument("--no_weighting", action="store_true", 
                        help="Disable entropy-based weighting (use simple average)")
    parser.add_argument("--entropy_alpha", type=float, default=30.0,
                        help="Gibbs temperature for entropy weighting (higher = more contrast)")
    parser.add_argument("--attention_layer", type=int, default=6,
                        help="Which attention layer to use for weight computation")
    parser.add_argument("--attention_step", type=int, default=0,
                        help="Which diffusion step to use for weight computation")
    parser.add_argument("--min_weight", type=float, default=0.001,
                        help="Minimum weight to prevent complete zeroing")
    
    # External pointmap (from DA3)
    parser.add_argument("--da3_output", type=str, default=None,
                        help="Path to DA3 output npz file (from run_da3.py). "
                             "If provided, uses external pointmaps instead of internal depth model")
    
    # External Hand Pose (from Haptic)
    parser.add_argument("--hand_pose_path", type=str, default=None,
                        help="Path to Hand Pose Dir. ")
    
    # Weight source selection
    parser.add_argument("--weight_source", type=str, default="entropy",
                        choices=["entropy", "visibility", "mixed"],
                        help="Source for multi-view fusion weights: "
                             "'entropy' (default): Use attention entropy only. "
                             "'visibility': Use self-occlusion based visibility (requires DA3 for camera poses). "
                             "'mixed': Combine entropy and visibility.")
    
    args = parser.parse_args()
    
    input_path = Path(args.input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    
    if args.max_image_num == -1:
        image_names = None
    else:
        image_names = [f"{i:04d}" for i in range(args.max_image_num)]
    # image_names = parse_image_names(args.image_names)
    decode_formats = [fmt.strip() for fmt in args.decode_formats.split(",") if fmt.strip()]
    
    try:
        run_weighted_inference(
            input_path=input_path,
            mask_prompt=args.mask_prompt,
            image_names=image_names,
            seed=args.seed,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            decode_formats=decode_formats,
            model_tag=args.model_tag,
            use_weighting=not args.no_weighting,
            entropy_alpha=args.entropy_alpha,
            attention_layer=args.attention_layer,
            attention_step=args.attention_step,
            min_weight=args.min_weight,
            da3_output_path=args.da3_output,
            hand_pose_path=args.hand_pose_path,
            weight_source=args.weight_source,
        )
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

