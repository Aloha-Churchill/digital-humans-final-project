"""Lazy image loader with LRU cache."""
from pathlib import Path
from functools import lru_cache
import numpy as np

try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import IMAGE_MAX_WIDTH


def _image_path(sub_seq_path: Path, cam_name: str, frame_id: int) -> Path | None:
    if cam_name.startswith("aria"):
        p = sub_seq_path / "ego" / cam_name / "images" / "rgb" / f"{frame_id:05d}.jpg"
    else:
        p = sub_seq_path / "exo" / cam_name / "images" / f"{frame_id:05d}.jpg"
    return p if p.exists() else None


@lru_cache(maxsize=40)
def load_image(sub_seq_path: str, cam_name: str, frame_id: int, max_width: int = IMAGE_MAX_WIDTH) -> np.ndarray | None:
    """Return HxWx3 uint8 RGB array, resized to max_width, or None."""
    path = _image_path(Path(sub_seq_path), cam_name, frame_id)
    if path is None:
        return None
    try:
        if _HAS_PIL:
            img = Image.open(path).convert("RGB")
            w, h = img.size
            if w > max_width:
                scale = max_width / w
                img = img.resize((max_width, int(h * scale)), Image.LANCZOS)
            return np.array(img, dtype=np.uint8)
        else:
            import cv2
            img = cv2.imread(str(path))
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            if w > max_width:
                scale = max_width / w
                img = cv2.resize(img, (max_width, int(h * scale)))
            return img
    except Exception:
        return None
