"""Load poses3d / refine_poses3d / fit_poses3d npy files."""
from pathlib import Path
import numpy as np


def load_poses3d(sub_seq_path: str | Path, frame_id: int, variant: str = "poses3d") -> dict[str, np.ndarray]:
    """
    variant: 'poses3d' | 'refine_poses3d' | 'fit_poses3d'
    Returns {person_name: np.ndarray(17, 4)} or {} on failure.
    """
    path = Path(sub_seq_path) / "processed_data" / variant / f"{frame_id:05d}.npy"
    try:
        data = np.load(path, allow_pickle=True).item()
        return {k: np.array(v, dtype=np.float32) for k, v in data.items()}
    except Exception:
        return {}
