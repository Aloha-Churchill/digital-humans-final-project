"""Visualize a matched GT + TokenHMR mesh pair in viser."""
import time
from pathlib import Path

import numpy as np
import viser

from .loaders.smpl_loader import load_smpl
from .loaders.smpl_tokenhmr_loader import load_smpl_tokenhmr
from .utils.smpl_utils import get_smpl_faces
from .config import person_color

_CONNECTOR_COLOR = (255, 220, 30)   # bright yellow centroid line


def visualize_meshes(
    sub_seq_path: str | Path,
    frame_id: int,
    recon_person_id: int = 0,
    gt_person_id: int = 1,
    host: str = "0.0.0.0",
    port: int = 8081,
) -> None:
    """
    Start a viser server showing one matched GT ↔ TokenHMR mesh pair.

    - GT mesh (aria{gt_person_id:02d}):    solid person color
    - TokenHMR mesh (person_{recon_id}):   same color, more transparent
    - Yellow line between centroids shows the spatial offset

    Blocks until Enter is pressed, then stops the server so the caller can
    move on to the next pair.
    """
    sub_seq_path = Path(sub_seq_path)
    gt_name    = f"aria{gt_person_id:02d}"
    recon_name = f"person_{recon_person_id}"

    gt_data    = load_smpl(sub_seq_path, frame_id)
    recon_data = load_smpl_tokenhmr(sub_seq_path, frame_id)
    faces      = get_smpl_faces()

    if faces is None or len(faces) == 0:
        print("ERROR: Could not load SMPL faces. Mesh rendering disabled.")
        return

    gt_params    = gt_data.get(gt_name)
    recon_params = recon_data.get(recon_name)

    if gt_params is None:
        print(f"GT person '{gt_name}' not found. Available: {sorted(gt_data.keys())}")
        return
    if recon_params is None:
        print(f"TokenHMR person '{recon_name}' not found. Available: {sorted(recon_data.keys())}")
        return

    gt_verts    = np.array(gt_params["vertices"],    dtype=np.float32)  # (6890, 3)
    recon_verts = np.array(recon_params["vertices"], dtype=np.float32)  # (6890, 3)

    color           = person_color(gt_name, gt_person_id - 1)
    gt_color_u8     = (np.array([*color, 0.85]) * 255).astype(np.uint8)
    recon_color_u8  = (np.array([*color, 0.45]) * 255).astype(np.uint8)

    gt_c    = gt_verts.mean(axis=0)
    recon_c = recon_verts.mean(axis=0)
    pve_mm  = float(np.linalg.norm(gt_verts - recon_verts, axis=1).mean()) * 1000
    dist_cm = float(np.linalg.norm(gt_c - recon_c)) * 100

    server = viser.ViserServer(host=host, port=port)
    print(f"\n{'─'*55}")
    print(f"  Frame {frame_id:05d}  |  {gt_name} ↔ {recon_name}")
    print(f"  PVE = {pve_mm:.1f} mm  |  centroid dist = {dist_cm:.1f} cm")
    print(f"  Viser → http://localhost:{port}")
    print(f"{'─'*55}")

    with server.atomic():
        server.scene.add_frame("/world", axes_length=0.3)

        def _add_mesh(name: str, verts: np.ndarray, color_u8: np.ndarray) -> None:
            try:
                import trimesh
                mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                mesh.visual.vertex_colors = np.tile(color_u8, (len(verts), 1))
                server.scene.add_mesh_trimesh(name=name, mesh=mesh)
            except Exception:
                server.scene.add_mesh_simple(
                    name=name,
                    vertices=verts,
                    faces=faces.astype(np.uint32),
                    color=tuple(color_u8[:3].tolist()),
                    opacity=float(color_u8[3]) / 255.0,
                )

        _add_mesh("/gt_smpl",  gt_verts,    gt_color_u8)
        _add_mesh("/tokenhmr", recon_verts, recon_color_u8)

        server.scene.add_spline_catmull_rom(
            name="/centroid_line",
            points=np.stack([gt_c, recon_c], axis=0),
            line_width=4.0,
            color=_CONNECTOR_COLOR,
        )

    input("  Press Enter to continue...\n")
    server.stop()
