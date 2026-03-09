import sys
import os
import os.path as osp
import argparse
import pickle
import cv2
import torch
import numpy as np
from pathlib import Path

# --- 1. Setup Paths (Same as run_haptic.py) ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # Corrected: SCRIPT_ROOT -> SCRIPT_DIR
HAPTIC_ROOT = PROJECT_ROOT / "third_party" / "haptic"

if not HAPTIC_ROOT.exists():
    raise FileNotFoundError(f"Haptic root not found at {HAPTIC_ROOT}")

sys.path.insert(0, str(HAPTIC_ROOT))
sys.path.insert(0, str(HAPTIC_ROOT/"ViTPose"))

# --- Imports from internal libs ---
from nnutils.hand_utils import ManopthWrapper
from nnutils.visualizer import Visualizer
from nnutils import mesh_utils
from nnutils import geom_utils  # Import geom_utils
from pytorch3d.structures import Meshes
# from pytorch3d.renderer.cameras import PerspectiveCameras # Not directly used in current setup_camera
from torchvision.transforms import ToTensor

def load_pickle(pkl_path):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)

def build_hand_mesh(verts, is_right, wrapper, device):
    """
    根据顶点和 ManopthWrapper 构建 PyTorch3D Mesh。
    对应 vis_seq 中的逻辑。
    """
    # 1. 获取面索引 (Faces)
    faces = wrapper.hand_faces
    
    # 2. 如果是左手，需要翻转面索引
    if not is_right:
        faces = torch.flip(faces, [-1])
    
    # 3. 构建 Meshes 对象
    # verts shape: (1, V, 3)
    # faces shape: (1, F, 3)
    hand_mesh = Meshes(
        verts=verts.to(device),
        faces=faces.repeat(len(verts), 1, 1).to(device)
    )
    
    # 4. 赋予颜色 (蓝色)
    hand_mesh.textures = mesh_utils.pad_texture(hand_mesh, "blue")
    
    return hand_mesh

def setup_camera(intrinsics_matrix, H, W, device):
    """
    根据 3x3 内参矩阵和图像尺寸构建 PyTorch3D 相机
    """
    intr_tensor = torch.from_numpy(intrinsics_matrix).float().unsqueeze(0).unsqueeze(0).to(device) # (1, 1, 3, 3)
    
    # 调用 Visualizer.get_cameras 来确保相机参数的转换逻辑一致
    cameras = Visualizer.get_cameras(intr_tensor, H, W).to(device)
    return cameras

def reconstruct_hand_from_mano(data, wrapper, device, is_right):
    """
    从 MANO 参数重建手部 Mesh (Canonical -> Camera Space)
    """
    print("Reconstructing hand from MANO parameters...")
    
    # 1. Extract MANO params from pickle data
    # Check keys
    if 'hand_pose' not in data or 'global_orient' not in data or 'betas' not in data or 'cam_full' not in data:
        raise ValueError("Missing MANO parameters or camera translation in pickle.")

    # Load and move to device
    hand_pose = torch.tensor(data['hand_pose'], device=device, dtype=torch.float32)       # (1, 3, 3) or (1, 15, 3, 3)
    global_orient = torch.tensor(data['global_orient'], device=device, dtype=torch.float32) # (1, 3, 3)
    betas = torch.tensor(data['betas'], device=device, dtype=torch.float32)                 # (1, 10)
    cam_full = torch.tensor(data['cam_full'], device=device, dtype=torch.float32)           # (1, 3)

    # Handle shapes (ensure batch dim)
    if hand_pose.ndim == 2 and hand_pose.shape[-1] == 3 and hand_pose.shape[-2] == 3: # Single Matrix (3,3) -> (1, 3, 3)? No, hand pose is usually (15, 3, 3) or (16*3)
        # Check specific structure
        pass
    if hand_pose.ndim == 3: # (N, J, 3) or similar? 
        # Usually stored as (B, 15, 3, 3) in some frameworks, or (B, 45) axis angle
        # In run_haptic.py: pred["pred_mano_params"]["hand_pose"] is likely rotation matrices based on `matrix_to_axis_angle` usage
        pass

    # Ensure batch dimension B=1
    if hand_pose.shape[0] != 1:
        if hand_pose.ndim > 2: # e.g. (15, 3, 3)
            hand_pose = hand_pose.unsqueeze(0)
            global_orient = global_orient.unsqueeze(0)
            betas = betas.unsqueeze(0)
            cam_full = cam_full.unsqueeze(0)
        else:
            pass # Already B=1?

    # Convert Matrices to Axis-Angle if necessary
    # ManopthWrapper call in cvt2camera_space:
    # geom_utils.matrix_to_axis_angle(hand_pose).reshape(-1, 45)
    # geom_utils.matrix_to_axis_angle(global_orient).reshape(-1, 3)
    
    # So we should do the same conversion
    # Check if they are matrices (last dim 3x3)
    if hand_pose.shape[-1] == 3 and hand_pose.shape[-2] == 3:
        hand_pose_aa = geom_utils.matrix_to_axis_angle(hand_pose).reshape(hand_pose.shape[0], -1) # (B, 45)
    else:
        hand_pose_aa = hand_pose # Assume already axis angle or compatible

    if global_orient.shape[-1] == 3 and global_orient.shape[-2] == 3:
        global_orient_aa = geom_utils.matrix_to_axis_angle(global_orient).reshape(global_orient.shape[0], -1) # (B, 3)
    else:
        global_orient_aa = global_orient

    # 2. Call MANO Wrapper (Canonical Space)
    # wrapper(global_orient, hand_pose, betas, ...)
    # Note: ManopthWrapper signature might vary, usually it's forward(global_orient, hand_pose, betas, transl, ...)
    # In run_haptic.py: wrapper(None, hand_pose_aa, global_orient_aa, th_betas=betas)
    # It passes None as first arg? Let's check call in cvt2camera_space:
    # wrapper(None, hand_pose_aa, global_orient_aa, th_betas=betas)
    # Wait, looking at cvt2camera_space:
    # pHand_pred, pJoint_pred = wrapper(None, hand_pose_aa, global_orient_aa, th_betas=betas)
    
    pHand_pred, pJoint_pred = wrapper(
        None, 
        hand_pose_aa, 
        global_orient_aa, 
        th_betas=betas
    )

    # 3. Transform to Camera Space
    # cTp = geom_utils.axis_angle_t_to_matrix(torch.zeros_like(cam_full), cam_full)
    cTp = geom_utils.axis_angle_t_to_matrix(t=cam_full) # axisang defaults to 0
    
    cHand_pred = mesh_utils.apply_transform(pHand_pred, cTp)
    cJoint_pred = mesh_utils.apply_transform(pJoint_pred, cTp)

    # 4. Handle Left/Right Flip
    if not is_right:
        print("Flipping mesh for Left Hand...")
        # Verts flip X
        verts = cHand_pred.verts_padded()
        verts[..., 0] = -verts[..., 0]
        
        # Faces flip
        faces = cHand_pred.faces_padded()
        faces = torch.flip(faces, [-1])
        
        cHand_pred = Meshes(verts, faces)
        
        # Joints flip X
        cJoint_pred[..., 0] = -cJoint_pred[..., 0]

    return cHand_pred, cJoint_pred


def convert_to_world_space(cHand_pred, data, device):
    """
    Transform Camera Space Mesh to World Space using cTw
    """
    if 'cTw' not in data:
        print("No cTw found in pickle, skipping World Space conversion.")
        return None
    
    print("Converting to World Space...")
    cTw = torch.tensor(data['cTw'], device=device, dtype=torch.float32) # (1, 4, 4)
    if cTw.ndim == 2:
        cTw = cTw.unsqueeze(0)
        
    # wTc = inverse(cTw)
    wTc = geom_utils.inverse_rt_v2(cTw)
    
    wHand_pred = mesh_utils.apply_transform(cHand_pred, wTc)
    return wHand_pred

def main():
    parser = argparse.ArgumentParser(description="Render Hand Mesh on Image (Reconstructed from Params)")
    parser.add_argument("--img", type=str, required=True, help="Path to input image")
    parser.add_argument("--pkl", type=str, required=True, help="Path to input pickle file (.pkl)")
    parser.add_argument("--out", type=str, default="output_render.jpg", help="Path to save output image")
    parser.add_argument("--focal", type=float, default=None, help="Optional: Override focal length")
    
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}")

    # 1. Load Data
    print(f"Loading image: {args.img}")
    img_bgr = cv2.imread(args.img)
    if img_bgr is None:
        raise ValueError(f"Could not read image at {args.img}")
    
    H_orig, W_orig = img_bgr.shape[:2] # Original image dimensions
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    print(f"Loading pickle: {args.pkl}")
    data = load_pickle(args.pkl)

    # Extract necessary data from pickle
    # Get handedness, default to True (right hand)
    is_right = data.get('right', [True])[0] # Consistent with visualizer.py
    
    print(f"Handedness: {'Right' if is_right else 'Left'}")

    # Determine image dimensions for camera intrinsics
    # Prioritize img_size from pickle if available, else use original image size
    current_W, current_H = W_orig, H_orig
    if 'img_size' in data:
        img_size_pkl = data['img_size']
        if torch.is_tensor(img_size_pkl):
            img_size_pkl = img_size_pkl.cpu().numpy()
        if img_size_pkl.ndim == 2: # (1, 2)
            img_size_pkl = img_size_pkl[0]
        
        # In run_haptic.py (e.g., cvt2camera_space), img_size is (W, H)
        if len(img_size_pkl) == 2:
            current_W, current_H = int(img_size_pkl[0]), int(img_size_pkl[1])
            print(f"Using image size from pickle: W={current_W}, H={current_H}")
        else:
            print("Warning: img_size in pickle has unexpected format. Using original image size.")
    else:
        print("Using original image size from file for camera intrinsics.")
    
    # 2. Setup MANO Wrapper (Need this for faces AND reconstruction)
    print("Initializing MANO wrapper...")
    wrapper = ManopthWrapper().to(device)

    # 3. Reconstruct Hand Mesh from MANO Params
    # We prioritize reconstruction from params if available, otherwise fallback to cHands
    if 'hand_pose' in data and 'cam_full' in data:
        cHand_pred, cJoint_pred = reconstruct_hand_from_mano(data, wrapper, device, is_right)
        
        # Optional: Convert to World Space
        wHand_pred = convert_to_world_space(cHand_pred, data, device)
        if wHand_pred is not None:
             print("World Space Mesh computed (wHands).")
             # You could save or visualize this if needed.
             
        # Use the reconstructed camera space mesh for rendering
        hand_mesh = cHand_pred
        # Color it
        hand_mesh.textures = mesh_utils.pad_texture(hand_mesh, "blue")

    elif 'cHands' in data:
        print("MANO parameters not found, falling back to saved 'cHands' vertices...")
        verts = data['cHands'] # Tensor or numpy
        if not torch.is_tensor(verts):
            verts = torch.from_numpy(verts)
        if verts.ndim == 2:
            verts = verts.unsqueeze(0)
        hand_mesh = build_hand_mesh(verts, is_right, wrapper, device)
    else:
        raise ValueError("Pickle file missing both 'hand_pose' and 'cHands'. Cannot reconstruct mesh.")


    # 4. Setup Camera Intrinsics
    intrinsics_matrix = None
    if args.focal is not None:
        # Construct simple intrinsics from focal length
        intrinsics_matrix = np.eye(3)
        intrinsics_matrix[0, 0] = args.focal
        intrinsics_matrix[1, 1] = args.focal
        intrinsics_matrix[0, 2] = current_W / 2
        intrinsics_matrix[1, 2] = current_H / 2
        print(f"Using focal length override: {args.focal}")
    elif 'intr' in data: # Use intrinsics from pickle
        intrinsics_matrix = data['intr']
        if torch.is_tensor(intrinsics_matrix):
            intrinsics_matrix = intrinsics_matrix.cpu().numpy()
        # Handle batch dim if present (e.g., (1,3,3) -> (3,3))
        if intrinsics_matrix.ndim == 3:
            intrinsics_matrix = intrinsics_matrix[0]
        print("Using camera intrinsics from pickle.")
    else:
        # Default fallback: Estimate from current_W, current_H
        print("Warning: No intrinsics found in pickle or via --focal. Estimating from image size.")
        focal_est = (current_W**2 + current_H**2)**0.5 # Rough estimate
        intrinsics_matrix = np.eye(3)
        intrinsics_matrix[0, 0] = focal_est
        intrinsics_matrix[1, 1] = focal_est
        intrinsics_matrix[0, 2] = current_W / 2
        intrinsics_matrix[1, 2] = current_H / 2

    print("Camera Intrinsics:", intrinsics_matrix)
    cameras = setup_camera(intrinsics_matrix, current_H, current_W, device)

    # 5. Render
    print("Rendering...")
    vis = Visualizer()
    
    # Visualizer expects background as (N, 3, H, W) tensor, normalized [0, 1]
    # Resize original image to current_W, current_H if they differ
    if W_orig != current_W or H_orig != current_H:
        img_rgb_resized = cv2.resize(img_rgb, (current_W, current_H), interpolation=cv2.INTER_AREA)
        bg_tensor = ToTensor()(img_rgb_resized).unsqueeze(0).to(device) # (1, 3, H, W)
    else:
        bg_tensor = ToTensor()(img_rgb).unsqueeze(0).to(device) # (1, 3, H, W)

    # img_size here needs to be (W, H) for visualizer.py
    img_size_tensor_for_vis = torch.tensor([[current_W, current_H]]).to(device).unsqueeze(0)

    # render output is (T, B, 3, H, W) -> usually (1, 1, 3, H, W)
    out_tensor = vis.vis_in_cam(
        hand_mesh, 
        B=1, 
        F=1, 
        cameras=cameras, 
        img_size=img_size_tensor_for_vis, 
        bg=bg_tensor
    )

    # 6. Save Result
    # Output tensor is RGB, [0, 1]. Need to convert to BGR, [0, 255]
    out_img = out_tensor.squeeze().permute(1, 2, 0).cpu().numpy() # (H, W, 3)
    out_img = (out_img * 255).astype(np.uint8)
    out_img_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)

    cv2.imwrite(args.out, out_img_bgr)
    print(f"Saved result to {args.out}")

if __name__ == "__main__":
    main()
