"""Load head-rig snapped SMPL meshes (after Aria snap, before optimization)."""
from pathlib import Path
import numpy as np


def load_smpl_snapped(sub_seq_path: str | Path, frame_id: int) -> dict[str, dict]:
    """Returns {person_name: {vertices}} or {} if file not found.

    Looks for files at:
        <sub_seq_path>/processed_data/smpl_snapped/<frame_id:05d>.npy
    """
    path = Path(sub_seq_path) / "processed_data" / "smpl_snapped" / f"{frame_id:05d}.npy"
    try:
        data = np.load(path, allow_pickle=True).item()
        result = {}
        for person, params in data.items():
            result[person] = {
                k: np.array(v, dtype=np.float32) if isinstance(v, np.ndarray) else v
                for k, v in params.items()
            }
        return result
    except Exception:
        return {}
