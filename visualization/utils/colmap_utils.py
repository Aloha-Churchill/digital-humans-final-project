"""Pure-Python COLMAP txt-format parser (fallback when pycolmap is unavailable)."""
import numpy as np
from pathlib import Path
from config import COLMAP_PARAM_COUNTS


def _parse_cameras_txt(path: Path) -> dict:
    cameras = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width, height = int(parts[2]), int(parts[3])
            params = np.array([float(x) for x in parts[4:]], dtype=np.float64)
            cameras[cam_id] = {"model": model, "width": width, "height": height, "params": params}
    return cameras


def _parse_images_txt(path: Path) -> dict:
    """Parse images.txt – every other non-comment line is metadata (skip point2d lines)."""
    images = {}
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        img_id = int(parts[0])
        qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
        cam_id = int(parts[8])
        name = parts[9]
        R = _quat_to_rotation(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        images[img_id] = {"name": name, "camera_id": cam_id, "R": R, "t": t}
        i += 2  # skip the point2d line
    return images


def _parse_points3d_txt(path: Path) -> np.ndarray:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            r, g, b = float(parts[4]), float(parts[5]), float(parts[6])
            rows.append([x, y, z, r / 255.0, g / 255.0, b / 255.0])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 6), dtype=np.float32)


def _quat_to_rotation(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3×3 rotation matrix."""
    n = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2*(qy**2 + qz**2),  2*(qx*qy - qz*qw),      2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),      1 - 2*(qx**2 + qz**2),  2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),      2*(qy*qz + qx*qw),      1 - 2*(qx**2 + qy**2)],
    ], dtype=np.float64)


def load_colmap_txt(model_dir: Path) -> dict:
    cameras = _parse_cameras_txt(model_dir / "cameras.txt")
    images  = _parse_images_txt(model_dir / "images.txt")
    p3d_path = model_dir / "points3D.txt"
    points3d = _parse_points3d_txt(p3d_path) if p3d_path.exists() else np.zeros((0, 6), np.float32)
    return {"cameras": cameras, "images": images, "points3d": points3d}
