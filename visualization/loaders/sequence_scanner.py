"""Walk data_root, discover all sequences/frames, and cache the index."""
import json
import os
from pathlib import Path
from typing import Any


_CACHE_FILE = Path(__file__).parent.parent / ".cache" / "index.json"


def _parse_frame_ids(directory: Path, ext: str = ".npy") -> list[int]:
    if not directory.exists():
        return []
    ids = []
    for f in directory.iterdir():
        if f.suffix == ext:
            try:
                ids.append(int(f.stem))
            except ValueError:
                pass
    return sorted(ids)


def _scan_sub_sequence(sub_seq_path: Path) -> dict[str, Any]:
    pd = sub_seq_path / "processed_data"
    info: dict[str, Any] = {}

    # Frames from poses3d
    frames = _parse_frame_ids(pd / "poses3d")
    info["frames"] = frames

    info["has_poses3d"] = (pd / "poses3d").exists() and len(frames) > 0
    info["has_smpl"] = (pd / "smpl").exists()
    info["has_refine"] = (pd / "refine_poses3d").exists()
    info["has_fit"] = (pd / "fit_poses3d").exists()

    # COLMAP: look for workspace subfolder or direct
    colmap_root = sub_seq_path / "colmap"
    colmap_dir = None
    if colmap_root.exists():
        if (colmap_root / "cameras.txt").exists() or (colmap_root / "cameras.bin").exists():
            colmap_dir = colmap_root
        else:
            for sub in sorted(colmap_root.iterdir()):
                if sub.is_dir() and ((sub / "cameras.txt").exists() or (sub / "cameras.bin").exists()):
                    colmap_dir = sub
                    break
    info["has_colmap"] = colmap_dir is not None
    info["colmap_dir"] = str(colmap_dir) if colmap_dir else None

    # Person names
    persons: list[str] = []
    if info["has_poses3d"] and frames:
        try:
            import numpy as np
            sample = np.load(pd / "poses3d" / f"{frames[0]:05d}.npy", allow_pickle=True).item()
            persons = sorted(sample.keys())
        except Exception:
            pass
    info["persons"] = persons

    # Ego / exo cameras
    ego_cams, exo_cams = [], []
    ego_root = sub_seq_path / "ego"
    if ego_root.exists():
        for d in sorted(ego_root.iterdir()):
            if d.is_dir() and d.name.startswith("aria"):
                ego_cams.append(d.name)
    exo_root = sub_seq_path / "exo"
    if exo_root.exists():
        for d in sorted(exo_root.iterdir()):
            if d.is_dir() and d.name.startswith("cam"):
                exo_cams.append(d.name)
    info["has_images"] = {"ego": ego_cams, "exo": exo_cams}

    # poses2d cameras
    poses2d_root = pd / "poses2d"
    poses2d_cams = []
    if poses2d_root.exists():
        for d in sorted(poses2d_root.iterdir()):
            if d.is_dir():
                poses2d_cams.append(d.name)
    info["poses2d_cams"] = poses2d_cams

    # mesh_cam cameras
    mesh_cam_root = pd / "mesh_cam"
    mesh_cam_cams = []
    if mesh_cam_root.exists():
        for d in sorted(mesh_cam_root.iterdir()):
            if d.is_dir():
                mesh_cam_cams.append(d.name)
    info["mesh_cam_cams"] = mesh_cam_cams

    return info


def scan_data_root(data_root: str | Path, use_cache: bool = True) -> dict:
    data_root = Path(data_root)
    if use_cache and _CACHE_FILE.exists():
        with open(_CACHE_FILE) as f:
            return json.load(f)

    index: dict = {}
    for big_seq in sorted(data_root.iterdir()):
        if not big_seq.is_dir():
            continue
        for sub_seq in sorted(big_seq.iterdir()):
            if not sub_seq.is_dir():
                continue
            sub_info = _scan_sub_sequence(sub_seq)
            if not sub_info["frames"]:
                continue
            if big_seq.name not in index:
                index[big_seq.name] = {}
            index[big_seq.name][sub_seq.name] = sub_info

    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_CACHE_FILE, "w") as f:
        json.dump(index, f, indent=2)
    return index


def invalidate_cache():
    if _CACHE_FILE.exists():
        _CACHE_FILE.unlink()
