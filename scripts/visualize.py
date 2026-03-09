import viser
import trimesh
import numpy as np
import time
import viser.transforms as tf
from pathlib import Path
from typing import Optional

def main(
    glb_path: Path,
    fps: float = 5.0,
    share: bool = False,
) -> None:
    server = viser.ViserServer()
    if share:
        server.request_share_url()

    print(f"Loading GLB: {glb_path}")
    tm_scene: trimesh.Scene = trimesh.load(glb_path, force="scene")

    if len(tm_scene.geometry) == 0:
        raise RuntimeError("GLB contains no geometry")

    pointcloud_data: dict[int, dict] = {} 
    sam3d_poses: dict[int, np.ndarray] = {}
    shared_sam3d_geom: Optional[trimesh.Trimesh] = None
    hand_data: dict[int, list[trimesh.Trimesh]] = {}

    graph = tm_scene.graph
    for node_name in graph.nodes:
        if node_name == 'world': continue
        
        matrix, _ = graph.get(node_name) 

        try:
            parts = node_name.split("_")
            v_idx = int(parts[1])
            part_type = parts[2]
        except (ValueError, IndexError):
            continue

        geom_key = graph.nodes.mapping[node_name].get('geometry')
        geom = tm_scene.geometry.get(geom_key)

        if "pointcloud" in part_type and geom is not None:
            # ------------------------------------------------------------
            # 修改点 2: 提取 Numpy 数组而不是导出 GLB
            # ------------------------------------------------------------
            # 处理颜色，确保是 RGB 或 RGBA
            if hasattr(geom.visual, "vertex_colors") and len(geom.visual.vertex_colors) > 0:
                colors = geom.visual.vertex_colors
                # trimesh 颜色通常是 uint8，Viser 处理得很好
            else:
                # 默认白色
                colors = np.ones((len(geom.vertices), 3), dtype=np.uint8) * 255

            pointcloud_data[v_idx] = {
                "points": geom.vertices.astype(np.float32),
                "colors": colors[:, :3] # 取 RGB，忽略 Alpha 以防万一
            }
        
        elif "sam3d" in part_type:
            sam3d_poses[v_idx] = matrix
            if shared_sam3d_geom is None and geom is not None:
                shared_sam3d_geom = geom

        elif "hand" in part_type and geom is not None:
            if v_idx not in hand_data:
                hand_data[v_idx] = []
            hand_data[v_idx].append(geom)

    view_indices = sorted(pointcloud_data.keys())
    num_views = len(view_indices)
    print(f"Successfully parsed {num_views} views.")

    world_frame = server.scene.add_frame(
        "/frames",
        wxyz=tf.SO3.exp(np.array([-np.pi / 2.0, 0.0, 0.0])).wxyz,
        show_axes=False,
    )

    # A. 加载 SAM3D (保持原样，因为这是 Mesh)
    sam3d_handle = None
    if shared_sam3d_geom is not None:
        sam_bytes = trimesh.Scene(shared_sam3d_geom).export(file_type="glb")
        sam3d_handle = server.scene.add_glb(
            name="/frames/sam3d_instance",
            glb_data=sam_bytes,
        )

    # ------------------------------------------------------------
    # 修改点 3: 使用 add_point_cloud 并设置 point_size
    # ------------------------------------------------------------
    # 注意：类型变成了 PointCloudHandle
    pc_handles: list[viser.PointCloudHandle] = []
    
    # 初始点大小
    INITIAL_POINT_SIZE = 0.002 

    for v_idx in view_indices:
        data = pointcloud_data[v_idx]
        handle = server.scene.add_point_cloud(
            name=f"/frames/pc_{v_idx}",
            points=data["points"],
            colors=data["colors"],
            point_size=INITIAL_POINT_SIZE, # <--- 这里控制点的大小
            point_shape="circle",          # 可选 'circle', 'square', 'rounded'
            visible=False,
        )
        pc_handles.append(handle)

    # ------------------------------------------------------------
    # Add Hand Meshes
    # ------------------------------------------------------------
    hand_handles: dict[int, list] = {}

    for v_idx in view_indices:
        if v_idx in hand_data:
            hand_handles[v_idx] = []
            for i, mesh in enumerate(hand_data[v_idx]):
                # Create mesh handle
                # Use a distinct color for hands (e.g., light blue/cyan)
                handle = server.scene.add_mesh_trimesh(
                    name=f"/frames/hand_{v_idx}_{i}",
                    mesh=mesh,
                    visible=False,
                )
                hand_handles[v_idx].append(handle)

    # ------------------------------------------------------------
    # UI 与 动画逻辑
    # ------------------------------------------------------------
    with server.gui.add_folder("Playback"):
        gui_timestep = server.gui.add_slider("Timestep", min=0, max=num_views-1, step=1, initial_value=0)
        gui_playing = server.gui.add_checkbox("Playing", True)
        gui_fps = server.gui.add_slider("FPS", min=1, max=30, step=1, initial_value=fps)
        
        # ------------------------------------------------------------
        # 修改点 4: 添加实时调整点大小的滑块
        # ------------------------------------------------------------
        gui_point_size = server.gui.add_slider("Point Size", min=0.000, max=0.005, step=0.001, initial_value=INITIAL_POINT_SIZE)

    current_idx = [0]

    # 添加点大小的回调函数
    @gui_point_size.on_update
    def _(_) -> None:
        # 更新所有点云的大小（或者只更新当前可见的也可以，但更新所有比较简单）
        size = gui_point_size.value
        for handle in pc_handles:
            handle.point_size = size

    def update_to_step(idx: int):
        prev = current_idx[0]
        # Get actual view indices
        prev_v_idx = view_indices[prev]
        curr_v_idx = view_indices[idx]

        with server.atomic():
            pc_handles[prev].visible = False
            pc_handles[idx].visible = True
            
            # Hide previous hands
            if prev_v_idx in hand_handles:
                for h in hand_handles[prev_v_idx]:
                    h.visible = False
            
            # Show current hands
            if curr_v_idx in hand_handles:
                for h in hand_handles[curr_v_idx]:
                    h.visible = True
            
            if sam3d_handle is not None and curr_v_idx in sam3d_poses:
                mat = sam3d_poses[curr_v_idx]
                m33 = mat[:3, :3]
                scales = np.linalg.norm(m33, axis=0)
                eps = 1e-8
                rot_mat = m33 / (scales + eps)
                sam3d_handle.position = mat[:3, 3]
                sam3d_handle.wxyz = tf.SO3.from_matrix(rot_mat).wxyz
                sam3d_handle.scale = tuple(scales.tolist())
        
        current_idx[0] = idx

    @gui_timestep.on_update
    def _(_) -> None:
        update_to_step(gui_timestep.value)

    update_to_step(0)

    while True:
        if gui_playing.value:
            new_val = (gui_timestep.value + 1) % num_views
            gui_timestep.value = new_val
        time.sleep(1.0 / gui_fps.value)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb_path", type=str, required=True, help="Path to overlay GLB")
    args = parser.parse_args()
    main(Path(args.glb_path))