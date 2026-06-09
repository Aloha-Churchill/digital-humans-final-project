"""Load SMPL per-frame npy files (vertices already in world space)."""
from pathlib import Path
import numpy as np


def load_smpl(sub_seq_path: str | Path, frame_id: int) -> dict[str, dict]:
    """Returns {person_name: {vertices, joints, global_orient, transl, body_pose, betas}} or {}."""
    path = Path(sub_seq_path) / "processed_data" / "smpl" / f"{frame_id:05d}.npy"
    try:
        data = np.load(path, allow_pickle=True).item()
        result = {}
        for person, params in data.items():
            result[person] = {k: np.array(v, dtype=np.float32) if isinstance(v, np.ndarray) else v
                              for k, v in params.items()}
        return result
    except Exception:
        return {}
