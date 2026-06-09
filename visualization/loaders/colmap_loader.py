"""Load COLMAP reconstruction (txt or bin format) and align to aria01 world frame."""
from pathlib import Path
import pickle
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.colmap_utils import load_colmap_txt


def _apply_aria_transform(images: dict, points3d: np.ndarray, model_dir: Path) -> tuple[dict, np.ndarray]:
    """
    Re-express camera extrinsics and point cloud in aria01 world frame.

    The COLMAP reconstruction lives in an arbitrary-scale COLMAP world frame.
    All processed_data (poses3d, SMPL, etc.) are in aria01's world frame.
    colmap_from_aria_transforms['aria01'] = T  maps  aria01 world → COLMAP world
    with a scale factor S ≈ 1.26 baked into the rotation block.

    After this function:
      - image['R'], image['t'] satisfy  x_cam = R @ x_aria01 + t
        where R is a proper (unit) rotation matrix
      - points3d[:, :3] are in aria01 world metres
    """
    pkl_path = model_dir / "colmap_from_aria_transforms.pkl"
    if not pkl_path.exists():
        return images, points3d

    with open(pkl_path, "rb") as f:
        T_dict = pickle.load(f)

    T = T_dict.get("aria01")   # COLMAP-world ← aria01-world  (4×4, includes scale)
    if T is None:
        return images, points3d

    T = np.array(T, dtype=np.float64)
    S = float(np.linalg.norm(T[:3, 0]))  # scale embedded in rotation block
    T_inv = np.linalg.inv(T)            # aria01-world ← COLMAP-world

    # --- Transform camera extrinsics ---
    for img_data in images.values():
        R_cw = img_data["R"]  # camera ← COLMAP-world rotation (3×3)
        t_cw = img_data["t"]  # translation in COLMAP world

        # Build 4×4 world-to-camera in COLMAP frame
        M_raw = np.eye(4)
        M_raw[:3, :3] = R_cw
        M_raw[:3, 3] = t_cw

        # Transform to aria01 frame: M = M_raw @ T  (camera ← aria01-world, scaled)
        M = M_raw @ T

        # Camera position in aria01 world = inv(M)[:3, 3]
        pos_aria = np.linalg.inv(M)[:3, 3]

        # Normalized rotation (remove scale S from M[:3,:3])
        R_cw_aria = M[:3, :3] / S   # proper unit rotation: camera ← aria01-world

        # Recompute translation consistent with R @ x_world + t = x_cam convention
        t_aria = -R_cw_aria @ pos_aria

        img_data["R"] = R_cw_aria.astype(np.float64)
        img_data["t"] = t_aria.astype(np.float64)

    # --- Transform point cloud ---
    if points3d.shape[0] > 0:
        xyz = points3d[:, :3].astype(np.float64)
        ones = np.ones((xyz.shape[0], 1))
        xyz_hom = np.hstack([xyz, ones])                  # (N, 4)
        xyz_aria = (T_inv @ xyz_hom.T).T[:, :3]           # (N, 3)

        # Remove outliers: keep points within 20m of the median point
        # (COLMAP reconstructions often contain far-away spurious matches)
        med = np.median(xyz_aria, axis=0)
        dists = np.linalg.norm(xyz_aria - med, axis=1)
        mask = dists <= 20.0

        points3d = points3d[mask].copy()
        points3d[:, :3] = xyz_aria[mask].astype(np.float32)

    return images, points3d


def load_colmap(model_dir: str | Path) -> dict:
    model_dir = Path(model_dir)

    cameras, images, points3d = {}, {}, np.zeros((0, 6), np.float32)

    # Prefer pycolmap for .bin files
    has_bin = (model_dir / "cameras.bin").exists()
    if has_bin:
        try:
            import pycolmap
            rec = pycolmap.Reconstruction(str(model_dir))
            for cam_id, cam in rec.cameras.items():
                cameras[cam_id] = {
                    "model": cam.model_name,
                    "width": cam.width,
                    "height": cam.height,
                    "params": np.array(cam.params),
                }
            pts = []
            for img_id, img in rec.images.items():
                R = img.rotation_matrix()
                t = np.array(img.tvec)
                images[img_id] = {"name": img.name, "camera_id": img.camera_id, "R": R, "t": t}
            for p3d in rec.points3D.values():
                pts.append([*p3d.xyz, *p3d.color / 255.0])
            points3d = np.array(pts, dtype=np.float32) if pts else np.zeros((0, 6), np.float32)
        except Exception:
            pass

    # Fall back to txt parser
    if not cameras and (model_dir / "cameras.txt").exists():
        data = load_colmap_txt(model_dir)
        cameras  = data["cameras"]
        images   = data["images"]
        points3d = data["points3d"]

    # Align to aria01 world frame
    images, points3d = _apply_aria_transform(images, points3d, model_dir)

    return {"cameras": cameras, "images": images, "points3d": points3d}
