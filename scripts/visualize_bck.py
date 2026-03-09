import time
from pathlib import Path

import numpy as np
import trimesh
import tyro

import viser
import viser.transforms as tf
import shutil # Keep this for temporary folder cleanup during trimesh export


def main(
    glb_path: Path,
    fps: float = 2.0,
    share: bool = False,
) -> None:
    # ------------------------------------------------------------
    # Start viser server
    # ------------------------------------------------------------
    # IMPORTANT: We no longer pass http_server_path_override as we are not using static files
    server = viser.ViserServer()
    if share:
        server.request_share_url()

    # ------------------------------------------------------------
    # Load GLB via trimesh (Parsing logic remains the same)
    # ------------------------------------------------------------
    print(f"Loading GLB: {glb_path}")
    tm_scene: trimesh.Scene = trimesh.load(glb_path, force="scene")

    if len(tm_scene.geometry) == 0:
        raise RuntimeError("GLB contains no geometry")

    # ------------------------------------------------------------
    # Parse views from node names (Skipping the parsing details for brevity, assume 'views' is populated)
    # ------------------------------------------------------------
    views: dict[int, dict[str, trimesh.Trimesh]] = {}
    
    # --- (Re-insert the full parsing logic here from the previous code) ---
    graph = tm_scene.graph
    parents = graph.transforms.parents
    children_map = {}
    for child, parent in parents.items():
        if child == parent: continue
        children_map.setdefault(parent, []).append(child)
    world_children = sorted(children_map.get('world', []))

    for parent_node in world_children:
        geom = tm_scene.geometry.get(graph.nodes.mapping[parent_node].get('geometry'))
        try:
            _, view_idx_str, part_name = parent_node.split("_")
            view_idx = int(view_idx_str)
        except ValueError: continue

        if geom is not None: views.setdefault(view_idx, {})[part_name] = geom
        for child_node in children_map.get(parent_node, []):
            child_geom = tm_scene.geometry.get(graph.nodes.mapping[child_node].get('geometry'))
            try:
                child_part_name = child_node.split("_")[2]
            except IndexError:
                child_part_name = child_node
            if child_geom is not None:
                 views.setdefault(view_idx, {})[child_part_name] = child_geom
    # --- (End of parsing logic) ---
    
    if len(views) == 0:
        raise RuntimeError("No valid view_* nodes found and parsed in GLB")

    view_indices = sorted(views.keys())
    num_views = len(view_indices)

    print(f"Detected {num_views} views")

    # ------------------------------------------------------------
    # Initial camera pose
    # ------------------------------------------------------------
    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = (-2.0, -2.0, 2.0)
        client.camera.look_at = (0.0, 0.0, 0.5)

    # ------------------------------------------------------------
    # Playback UI (No change)
    # ------------------------------------------------------------
    with server.gui.add_folder("Playback"):
        gui_timestep = server.gui.add_slider(
            "Timestep",
            min=0,
            max=num_views - 1,
            step=1,
            initial_value=0,
            disabled=True,
        )
        gui_next = server.gui.add_button("Next Frame", disabled=True)
        gui_prev = server.gui.add_button("Prev Frame", disabled=True)
        gui_playing = server.gui.add_checkbox("Playing", True)
        gui_fps = server.gui.add_slider(
            "FPS", min=1, max=60, step=0.1, initial_value=fps
        )
        gui_fps_opts = server.gui.add_button_group(
            "FPS options", ("10", "20", "30", "60")
        )

    # ------------------------------------------------------------
    # GUI callbacks (No change)
    # ------------------------------------------------------------
    @gui_next.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value + 1) % num_views

    @gui_prev.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value - 1) % num_views

    @gui_playing.on_update
    def _(_) -> None:
        gui_timestep.disabled = gui_playing.value
        gui_next.disabled = gui_playing.value
        gui_prev.disabled = gui_playing.value

    @gui_fps_opts.on_click
    def _(_) -> None:
        gui_fps.value = int(gui_fps_opts.value)

    # ------------------------------------------------------------
    # Scene root
    # ------------------------------------------------------------
    server.scene.add_frame(
        "/frames",
        wxyz=tf.SO3.exp(np.array([np.pi / 2.0, 0.0, 0.0])).wxyz,
        show_axes=False,
    )

    # ------------------------------------------------------------
    # 7. Build one GLB per view (BACK TO PRE-LOADING ALL DATA AS BYTES)
    # ------------------------------------------------------------
    glb_nodes: list[viser.GlbHandle] = []
    
    print("Exporting and loading all GLB frames into Viser memory...")

    for view_idx in view_indices:
        subscene = trimesh.Scene()
        for geom in views[view_idx].values():
            subscene.add_geometry(geom)

        # Export to bytes (in-memory)
        glb_bytes = subscene.export(file_type="glb")

        # Use glb_data argument as required by your Viser version
        handle = server.scene.add_glb(
            name=f"/frames/view_{view_idx}",
            glb_data=glb_bytes, # <-- Using bytes now
            visible=False,
        )
        glb_nodes.append(handle)
        
    print(f"Successfully loaded {len(glb_nodes)} frames. Initial browser load may be slow.")

    # Show first view
    if glb_nodes:
        glb_nodes[0].visible = True

    # ------------------------------------------------------------
    # 8. Visibility switching (Back to turning nodes on/off)
    # ------------------------------------------------------------
    prev_timestep = 0

    @gui_timestep.on_update
    def _(_) -> None:
        nonlocal prev_timestep
        cur = gui_timestep.value
        with server.atomic():
            glb_nodes[prev_timestep].visible = False
            glb_nodes[cur].visible = True
        prev_timestep = cur
        server.flush()

    # ------------------------------------------------------------
    # Playback loop
    # ------------------------------------------------------------
    while True:
        if gui_playing.value:
            gui_timestep.value = (gui_timestep.value + 1) % num_views
        time.sleep(1.0 / gui_fps.value)


if __name__ == "__main__":
    tyro.cli(main)