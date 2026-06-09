"""SMPL face topology loader. Faces are constant – load once and cache."""
import sys
import types
import numpy as np
from functools import lru_cache
from pathlib import Path

# Bundled SMPL model location (relative to egohumans checkout)
_SMPL_PKL_CANDIDATES = [
    Path(__file__).parent.parent.parent / "error_metrics" / "SMPL_NEUTRAL.pkl",
    Path(__file__).parent.parent.parent / "egohumans/egohumans/external/cliff/data/smpl/SMPL_NEUTRAL.pkl",
    Path.home() / "body_models/smpl/SMPL_NEUTRAL.pkl",
    Path.home() / ".smpl/SMPL_NEUTRAL.pkl",
]


def _load_faces_from_pkl(pkl_path: Path) -> np.ndarray | None:
    """Load SMPL faces from a .pkl file, using a chumpy stub if needed."""
    # Install minimal chumpy stub so pickle can deserialise without the package
    if "chumpy" not in sys.modules:
        _chumpy = types.ModuleType("chumpy")
        _chumpy_ch = types.ModuleType("chumpy.ch")

        class _Ch:
            def __init__(self, *a, **kw): pass

        _chumpy.Ch = _Ch
        _chumpy_ch.Ch = _Ch
        sys.modules["chumpy"] = _chumpy
        sys.modules["chumpy.ch"] = _chumpy_ch

    import pickle
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(pkl_path, "rb") as f:
            data = pickle.load(f, encoding="latin1")

    faces = data.get("f", data.get("faces", None))
    if faces is None:
        return None
    return np.array(faces, dtype=np.int32)


@lru_cache(maxsize=1)
def get_smpl_faces() -> np.ndarray:
    """Return SMPL face array (13776, 3) int32."""
    # Try smplx with a known model path
    try:
        import smplx
        for pkl in _SMPL_PKL_CANDIDATES:
            if pkl.exists():
                model = smplx.create(str(pkl.parent), model_type="smpl", gender="neutral")
                return np.array(model.faces, dtype=np.int32)
    except Exception:
        pass

    # Fall back to loading faces directly from pkl
    for pkl in _SMPL_PKL_CANDIDATES:
        if pkl.exists():
            try:
                faces = _load_faces_from_pkl(pkl)
                if faces is not None and len(faces) > 0:
                    return faces
            except Exception:
                pass

    return np.zeros((0, 3), dtype=np.int32)
