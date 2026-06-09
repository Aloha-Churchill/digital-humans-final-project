"""Load TokenHMR track.py per-frame npy files (world-space vertices)."""
from pathlib import Path
import numpy as np


def load_smpl_track(sub_seq_path: str | Path, frame_id: int) -> dict[str, dict]:
    """Returns {track_name: {vertices}} or {} if file not found.

    Looks for files at:
        <sub_seq_path>/processed_data/smpl_tokenhmr_track/<frame_id:05d>.npy
    Keys are 'track_<tid>' with stable IDs across frames.
    """
    path = Path(sub_seq_path) / "processed_data" / "smpl_tokenhmr_track" / f"{frame_id:05d}.npy"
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
