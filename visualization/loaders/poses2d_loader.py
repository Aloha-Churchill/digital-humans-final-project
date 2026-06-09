"""Load per-camera 2D whole-body keypoints."""
from pathlib import Path
import numpy as np


def load_poses2d(sub_seq_path: str | Path, cam_name: str, frame_id: int) -> list[dict]:
    """
    Returns list of dicts, each with keys:
      human_name, human_id, bbox (5,), keypoints (133,3), color
    """
    path = Path(sub_seq_path) / "processed_data" / "poses2d" / cam_name / "rgb" / f"{frame_id:05d}.npy"
    try:
        arr = np.load(path, allow_pickle=True)
        return list(arr)
    except Exception:
        return []
