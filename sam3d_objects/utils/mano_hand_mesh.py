import sys
import os
import os.path as osp
import argparse
import pickle
import cv2
import torch
import numpy as np
from pathlib import Path
import trimesh

# --- Imports from internal libs ---
sys.path.append("third_party/haptic")
from nnutils.hand_utils import ManopthWrapper
from nnutils.visualizer import Visualizer
from nnutils import mesh_utils
from nnutils import geom_utils  # Import geom_utils
from pytorch3d.structures import Meshes
# from pytorch3d.renderer.cameras import PerspectiveCameras # Not directly used in current setup_camera
from torchvision.transforms import ToTensor

def trimesh_to_pytorch3d_meshes(trimesh_mesh, device):
    """
    Converts a trimesh.Trimesh object to pytorch3d.structures.Meshes.
    """
    verts = torch.from_numpy(trimesh_mesh.vertices).float().unsqueeze(0).to(device)
    faces = torch.from_numpy(trimesh_mesh.faces).long().unsqueeze(0).to(device)
    
    # Recreate PyTorch3D Meshes
    pytorch3d_mesh = Meshes(
        verts=verts,
        faces=faces
    )
    # Reapply blue color for PyTorch3D visualizer
    pytorch3d_mesh.textures = mesh_utils.pad_texture(pytorch3d_mesh, "blue")
    return pytorch3d_mesh

def pytorch3d_meshes_to_trimesh(pytorch3d_mesh: Meshes) -> trimesh.Trimesh:
    """
    Converts a pytorch3d.structures.Meshes object to a trimesh.Trimesh object.
    Assumes the Meshes object contains a single mesh.
    """
    if len(pytorch3d_mesh) > 1:
        print("Warning: pytorch3d_mesh contains multiple meshes. Converting only the first one.")
        verts = pytorch3d_mesh.verts_list()[0].cpu().numpy()
        faces = pytorch3d_mesh.faces_list()[0].cpu().numpy()
    else:
        verts = pytorch3d_mesh.verts_padded().squeeze(0).cpu().numpy()
        faces = pytorch3d_mesh.faces_padded().squeeze(0).cpu().numpy()
    
    # Create trimesh object
    trimesh_mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    
    return trimesh_mesh

class HandProcessor:
    def __init__(self, device):
        self.wrapper = ManopthWrapper().to(device)
        self.device = device

    def reconstruct_hand_from_mano(self, data, is_right):
        """
        从 MANO 参数重建手部 Mesh (Canonical -> Camera Space)
        """
        wrapper = ManopthWrapper().to(self.device)

        # 1. Extract MANO params from pickle data
        # Check keys
        if 'hand_pose' not in data or 'global_orient' not in data or 'betas' not in data or 'cam_full' not in data:
            raise ValueError("Missing MANO parameters or camera translation in pickle.")

        # Load and move to device
        hand_pose = torch.tensor(data['hand_pose'], device=self.device, dtype=torch.float32)       # (1, 3, 3) or (1, 15, 3, 3)
        global_orient = torch.tensor(data['global_orient'], device=self.device, dtype=torch.float32) # (1, 3, 3)
        betas = torch.tensor(data['betas'], device=self.device, dtype=torch.float32)                 # (1, 10)
        cam_full = torch.tensor(data['cam_full'], device=self.device, dtype=torch.float32)           # (1, 3)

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

        # # 4. Handle Left/Right Flip
        if not is_right:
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