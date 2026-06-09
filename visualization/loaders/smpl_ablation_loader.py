"""Load smplify_multiview ablation meshes from processed_data/smpl_ablation/<variant>/."""
from pathlib import Path
import numpy as np


def list_ablation_variants(sub_seq_path: str | Path) -> list[str]:
    """Return sorted list of ablation variant names present on disk."""
    abl_dir = Path(sub_seq_path) / "processed_data" / "smpl_ablation"
    if not abl_dir.exists():
        return []
    return sorted(p.name for p in abl_dir.iterdir() if p.is_dir())


def load_smpl_ablation(
    sub_seq_path: str | Path,
    frame_id: int,
    variant: str,
) -> dict[str, dict]:
    """
    Load one ablation variant for one frame.

    Returns {person_name: {vertices: (6890,3)}} or {} if not found.
    Looks in: <sub_seq_path>/processed_data/smpl_ablation/<variant>/<frame:05d>.npy
    """
    path = (
        Path(sub_seq_path)
        / "processed_data"
        / "smpl_ablation"
        / variant
        / f"{frame_id:05d}.npy"
    )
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
