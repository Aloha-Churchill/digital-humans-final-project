"""Render COLMAP sparse point cloud."""
import numpy as np
import viser
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MAX_POINTCLOUD_PTS


def render_pointcloud(server: viser.ViserServer, points3d: np.ndarray, point_size: float = 0.01):
    """points3d: (N, 6) array of XYZ + RGB (floats 0-1)."""
    if points3d.shape[0] == 0:
        server.scene.remove_by_name("/pointcloud")
        return

    xyz = points3d[:, :3]
    rgb = points3d[:, 3:6]

    if xyz.shape[0] > MAX_POINTCLOUD_PTS:
        idx = np.random.choice(xyz.shape[0], MAX_POINTCLOUD_PTS, replace=False)
        xyz = xyz[idx]
        rgb = rgb[idx]

    colors_uint8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    server.scene.add_point_cloud(
        name="/pointcloud",
        points=xyz.astype(np.float32),
        colors=colors_uint8,
        point_size=point_size,
    )


def remove_pointcloud(server: viser.ViserServer):
    try:
        server.scene.remove_by_name("/pointcloud")
    except Exception:
        pass
