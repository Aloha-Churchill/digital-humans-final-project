"""
Visualisation of track → Aria matching results.

Renders one JPEG per frame showing:
  - Exo camera image as background
  - Colored bounding boxes per PHALP track  (from pkl tracked_bbox field)
  - Filled circles at projected Aria head positions  (ground truth, from calib)
  - Small circles at projected track pelvis positions
  - Lines connecting each matched track ↔ aria pair
  - Labels: track_N→ariaN  (or ???  for unmatched; fb suffix for fallback)
  - Header: frame index, consistent X/Y count, matching method

Output path:
    <sub_seq_path>/processed_data/match_vis/<method>/<cam>/<frame:05d>.jpg
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np

logger = logging.getLogger(__name__)

# ── Color palette (OpenCV BGR) ────────────────────────────────────────────────
_ARIA_BGR: Dict[str, Tuple[int, int, int]] = {
    "aria01": (0,   140, 255),   # orange
    "aria02": (50,  200,  50),   # green
    "aria03": (200,  50, 200),   # magenta / purple
    "aria04": (200, 200,   0),   # cyan
}
_UNMATCHED = (80,  80,  80)      # dark gray: unmatched tracks
_WHITE     = (255, 255, 255)
_BLACK     = (0,   0,   0)
_YELLOW    = (0,   220, 220)     # header text

_FONT       = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.65
_THICK      = 2


# ── Helpers ───────────────────────────────────────────────────────────────────

def _color_for(person: Optional[str]) -> Tuple[int, int, int]:
    if person is None:
        return _UNMATCHED
    return _ARIA_BGR.get(person, (180, 80, 180))


def _build_K(cam_data: dict) -> Optional[np.ndarray]:
    model  = cam_data.get("model", "")
    params = cam_data.get("params", np.array([]))
    if len(params) < 3:
        return None
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = float(params[0]); cx = float(params[1]); cy = float(params[2])
    elif len(params) >= 4:
        fx = float(params[0]); fy = float(params[1])
        cx = float(params[2]); cy = float(params[3])
    else:
        return None
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def _project(X: np.ndarray, K: np.ndarray,
             R_wc: np.ndarray, t_wc: np.ndarray) -> Optional[Tuple[int, int]]:
    xc = R_wc @ np.array(X, dtype=np.float64) + t_wc
    if xc[2] < 0.1:
        return None
    u = K[0, 0] * xc[0] / xc[2] + K[0, 2]
    v = K[1, 1] * xc[1] / xc[2] + K[1, 2]
    return (int(round(float(u))), int(round(float(v))))


def _in_frame(pt: Optional[Tuple[int, int]], w: int, h: int) -> bool:
    return pt is not None and 0 <= pt[0] < w and 0 <= pt[1] < h


def _text(img, text: str, pt: Tuple[int, int], scale: float,
          color: Tuple[int, int, int], thick: int = 1) -> None:
    """Draw text with a black outline for readability."""
    cv2.putText(img, text, pt, _FONT, scale, _BLACK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, pt, _FONT, scale, color,  thick,     cv2.LINE_AA)


# ── Public API ────────────────────────────────────────────────────────────────

def render_matching_frame(
    sub_seq_path:    Path,
    cam_name:        str,
    frame_id:        int,
    track_to_person: Dict[str, Optional[str]],    # final per-frame mapping
    stable_mapping:  Dict[str, Optional[str]],     # sequence-level (for fallback detection)
    pred_positions:  Dict[str, np.ndarray],         # {track_key: (3,) world pelvis}
    aria_positions:  Dict[str, np.ndarray],         # {aria_name: (3,) world head}
    colmap_data:     dict,
    out_dir:         Path,
    method_name:     str,
    pkl_cache:       dict,                          # pass a persistent {} across calls
) -> None:
    """
    Render matching results for one frame and save as JPEG.

    pkl_cache should be a single dict passed by reference across all calls so
    the track pkl is only loaded once per sub-sequence.
    """
    # ── Background image ─────────────────────────────────────────────────
    img_path = sub_seq_path / "exo" / cam_name / "images" / f"{frame_id:05d}.jpg"
    if not img_path.exists():
        logger.debug(f"[vis_match] Image not found: {img_path}")
        return
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]

    # ── Camera intrinsics / extrinsics ────────────────────────────────────
    cam_imgs = [v for v in colmap_data["images"].values()
                if cam_name in v.get("name", "")]
    if not cam_imgs:
        logger.debug(f"[vis_match] {cam_name} not in COLMAP images.")
        return
    entry = cam_imgs[0]
    K     = _build_K(colmap_data["cameras"][entry["camera_id"]])
    if K is None:
        return
    R_wc = np.array(entry["R"], dtype=np.float64)
    t_wc = np.array(entry["t"], dtype=np.float64)

    # ── Load tracked bboxes from pkl (cached) ────────────────────────────
    cache_key = str(sub_seq_path / cam_name)
    if cache_key not in pkl_cache:
        pkl_path = (sub_seq_path / "tokenhmr_track" / cam_name
                    / "results" / "demo_images.pkl")
        pkl_cache[cache_key] = joblib.load(pkl_path) if pkl_path.exists() else {}

    frame_data = None
    for k, v in pkl_cache[cache_key].items():
        try:
            if int(Path(k).stem) == frame_id:
                frame_data = v
                break
        except ValueError:
            pass

    tracked_ids  = (frame_data or {}).get("tracked_ids", [])
    tracked_bbox = (frame_data or {}).get("tracked_bbox", [])
    # tracked_bbox[i] = [cx, cy, w, h]
    bbox_by_tid: Dict[int, List[float]] = {
        int(tid): list(bb)
        for tid, bb in zip(tracked_ids, tracked_bbox)
    }

    # ── Draw Aria GT head positions (large filled circles) ────────────────
    for aria_name, head_pos in sorted(aria_positions.items()):
        pt = _project(head_pos, K, R_wc, t_wc)
        if not _in_frame(pt, w, h):
            continue
        color = _color_for(aria_name)
        cv2.circle(img, pt, 22, color, -1)
        cv2.circle(img, pt, 22, _WHITE, 2)
        _text(img, aria_name, (pt[0] + 26, pt[1] + 6), 0.60, color)

    # ── Draw per-track bboxes, pelvis circles, and matching lines ─────────
    n_consistent = sum(1 for p in track_to_person.values() if p is not None)
    n_total      = len(track_to_person)

    for tk, person in sorted(track_to_person.items()):
        color       = _color_for(person)
        is_fallback = (stable_mapping.get(tk) != person)

        try:
            tid = int(tk.split("_")[-1])
        except ValueError:
            tid = -1

        label_pt = None

        # Bounding box from pkl
        if tid in bbox_by_tid:
            cx, cy, bw, bh = bbox_by_tid[tid]
            x1 = max(0,     int(cx - bw / 2))
            y1 = max(0,     int(cy - bh / 2))
            x2 = min(w - 1, int(cx + bw / 2))
            y2 = min(h - 1, int(cy + bh / 2))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, _THICK)
            if is_fallback:
                # Inner rect marks fallback assignments
                cv2.rectangle(img, (x1 + 5, y1 + 5),
                              (x2 - 5, y2 - 5), color, 1)
            label_pt = (x1, max(30, y1 - 8))

        # Projected pelvis circle
        pelvis_pt = None
        if tk in pred_positions:
            pelvis_pt = _project(pred_positions[tk], K, R_wc, t_wc)
            if _in_frame(pelvis_pt, w, h):
                cv2.circle(img, pelvis_pt, 9, color, -1)
                cv2.circle(img, pelvis_pt, 9, _WHITE, 1)
                if label_pt is None:
                    label_pt = (pelvis_pt[0] + 12, pelvis_pt[1])

        # Line from pelvis to matched aria head
        if _in_frame(pelvis_pt, w, h) and person in aria_positions:
            aria_pt = _project(aria_positions[person], K, R_wc, t_wc)
            if _in_frame(aria_pt, w, h):
                cv2.line(img, pelvis_pt, aria_pt, color, 1, cv2.LINE_AA)

        # Label
        if label_pt is not None:
            suffix = "(fb)" if is_fallback and person else ""
            _text(img, f"{tk}→{person or '???'}{suffix}",
                  label_pt, _FONT_SCALE, color)

    # ── Header ───────────────────────────────────────────────────────────
    _text(img,
          f"Frame {frame_id:05d}   consistent {n_consistent}/{n_total}"
          f"   [{method_name}]",
          (20, 42), _FONT_SCALE, _YELLOW, _THICK)

    # ── Save ─────────────────────────────────────────────────────────────
    save_dir = out_dir / method_name / cam_name
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{frame_id:05d}.jpg"
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    logger.debug(f"[vis_match] → {out_path}")
