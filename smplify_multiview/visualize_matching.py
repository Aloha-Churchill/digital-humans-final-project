#!/usr/bin/env python3
"""
Visualize track→person matching quality for a sub-sequence.

For each frame, annotates a camera image with:
  - Track bounding boxes (colored by track ID, labeled with match result)
  - GT person pelvis projections (colored by person name)
  - Match lines from GT projection to track bbox center
    (green < 150 px · orange < 400 px · red = far/unmatched)
  - Per-frame match consistency indicator

No SMPL model required. Uses 3d_joints from the track pkl directly.

Usage:
    python -m smplify_multiview.visualize_matching \\
        --sub_seq_path .../001_tagging \\
        --cam cam01 \\
        --out_dir /tmp/match_vis \\
        [--frames 1 100] \\
        [--stable_mapping]   # precompute sequence-level mapping first
        [--fps 10]           # assemble output video at this fps
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "visualization"))
sys.path.insert(0, str(_REPO_ROOT))

from loaders.colmap_loader import load_colmap
from smplify_multiview.match import (
    build_sequence_track_mapping,
    get_gt_pelvis,
    get_track_pelvis_from_pkl_frame,
    load_stable_mapping,
    match_tracks_to_persons,
    save_stable_mapping,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# BGR palettes (OpenCV)
_PERSON_COLORS = [
    (220,  80,  80),   # blue-ish
    ( 80, 160, 220),   # orange-ish
    ( 80, 200,  80),   # green
    (200,  80, 200),   # magenta
    ( 60, 200, 200),   # yellow
    (200, 140,  60),   # teal
    (140,  60, 200),   # purple
    (200,  60, 140),   # pink
]
_TRACK_COLORS = [
    (  0, 215, 255),   # gold
    (  0, 140, 255),   # orange
    (  0, 200,   0),   # green
    (  0,   0, 255),   # red
    (255,   0, 255),   # magenta
    (255, 255,   0),   # cyan
    (128,   0, 255),   # purple
    (255, 128,   0),   # sky blue
]


# ─────────────────────────────────────────────────────────────────────────────
# COLMAP helpers (duplicated from run.py to avoid circular import)
# ─────────────────────────────────────────────────────────────────────────────

def _find_colmap_dir(sub_seq_path: Path) -> Path:
    for c in [sub_seq_path / "colmap" / "workplace", sub_seq_path / "colmap"]:
        if (c / "cameras.txt").exists() or (c / "cameras.bin").exists():
            return c
    raise FileNotFoundError(f"No COLMAP found under {sub_seq_path}/colmap/")


def _build_K(model: str, params: np.ndarray, w: int, h: int) -> np.ndarray:
    p = params
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        fx = fy = float(p[0]); cx = float(p[1]); cy = float(p[2])
    elif model in ("PINHOLE", "OPENCV", "RADIAL", "FULL_OPENCV",
                   "OPENCV_FISHEYE", "THIN_PRISM_FISHEYE"):
        fx = float(p[0]); fy = float(p[1]); cx = float(p[2]); cy = float(p[3])
    else:
        fx = fy = max(w, h); cx = w / 2.0; cy = h / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def _get_cam_extrinsics(
    colmap_data: dict, cam_name: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], float, int]:
    """Return (R_wc, t_wc, K, fx, img_max_dim) for the given camera, or (None,None,None,0,0)."""
    matches = [v for v in colmap_data["images"].values() if cam_name in v.get("name", "")]
    if not matches:
        return None, None, None, 0.0, 0
    entry = matches[0]
    R = np.array(entry["R"], dtype=np.float64)
    t = np.array(entry["t"], dtype=np.float64)
    cam_props = colmap_data["cameras"][entry["camera_id"]]
    K = _build_K(
        cam_props.get("model", "PINHOLE"),
        cam_props["params"],
        cam_props["width"],
        cam_props["height"],
    )
    fx = float(cam_props["params"][0])
    img_max_dim = max(int(cam_props["width"]), int(cam_props["height"]))
    return R, t, K, fx, img_max_dim


def _project(p3d: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> Optional[np.ndarray]:
    """Project 3D world point → (u,v) pixel. Returns None if behind camera."""
    p_cam = R @ p3d + t
    if p_cam[2] <= 0.1:
        return None
    uvw = K @ p_cam
    return (uvw[:2] / uvw[2]).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Image loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_image(sub_seq_path: Path, cam_name: str, frame_id: int) -> Optional[np.ndarray]:
    """Try ego and exo image path conventions. Returns BGR numpy array or None."""
    candidates = [
        sub_seq_path / "exo" / cam_name / "images" / f"{frame_id:05d}.jpg",
        sub_seq_path / "ego" / cam_name / "images" / "rgb" / f"{frame_id:05d}.jpg",
    ]
    for p in candidates:
        if p.exists():
            img = cv2.imread(str(p))
            if img is not None:
                return img
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Track pkl utilities
# ─────────────────────────────────────────────────────────────────────────────

def _load_pkl(sub_seq_path: Path, cam_name: str) -> Optional[dict]:
    path = sub_seq_path / "tokenhmr_track" / cam_name / "results" / "demo_images.pkl"
    if not path.exists():
        logger.error(f"Track pkl not found: {path}")
        return None
    return joblib.load(path)


def _find_frame_data(pkl: dict, frame_id: int) -> Optional[dict]:
    for k, v in pkl.items():
        try:
            if int(Path(k).stem) == frame_id:
                return v
        except ValueError:
            pass
    return None


def _discover_frames(pkl: dict) -> List[int]:
    frames = []
    for k in pkl.keys():
        try:
            frames.append(int(Path(k).stem))
        except ValueError:
            pass
    return sorted(frames)


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame annotation
# ─────────────────────────────────────────────────────────────────────────────

def _person_color(name: str, person_list: List[str]) -> Tuple[int, int, int]:
    try:
        idx = person_list.index(name)
    except ValueError:
        idx = hash(name) % len(_PERSON_COLORS)
    return _PERSON_COLORS[idx % len(_PERSON_COLORS)]


def _track_color(tid: int) -> Tuple[int, int, int]:
    return _TRACK_COLORS[int(tid) % len(_TRACK_COLORS)]


def annotate_frame(
    img: np.ndarray,
    frame_id: int,
    sub_seq_path: Path,
    frame_data: dict,
    R_wc: np.ndarray,
    t_wc: np.ndarray,
    K: np.ndarray,
    stable_mapping: Optional[Dict[str, Optional[str]]],
    per_frame_match: Optional[Dict[str, Optional[str]]],
    person_list: List[str],
    scale: float = 1.0,
) -> np.ndarray:
    """
    Draw GT projections, track bboxes, and match lines onto img.
    scale: resize factor applied BEFORE drawing (for large images).
    """
    if scale != 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        K = K.copy()
        K[0] *= scale
        K[1] *= scale

    H, W = img.shape[:2]

    # ── GT pelvis projections ─────────────────────────────────────────────
    gt_pos = get_gt_pelvis(sub_seq_path, frame_id)
    gt_uv: Dict[str, Optional[np.ndarray]] = {}

    for name in sorted(gt_pos.keys()):
        uv = _project(gt_pos[name], R_wc, t_wc, K)
        gt_uv[name] = uv
        if uv is None:
            continue
        u, v = int(uv[0]), int(uv[1])
        if not (0 <= u < W and 0 <= v < H):
            continue
        color = _person_color(name, person_list)
        cv2.circle(img, (u, v), 14, color, -1)
        cv2.circle(img, (u, v), 16, (255, 255, 255), 2)
        cv2.putText(img, name, (u + 18, v + 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    # ── Track bboxes ──────────────────────────────────────────────────────
    tracked_ids = frame_data.get("tracked_ids", [])
    bboxes      = frame_data.get("bbox", [])   # [x, y, w, h]
    centers     = frame_data.get("center", [])

    track_center_uv: Dict[str, np.ndarray] = {}

    for i, tid in enumerate(tracked_ids):
        track_key = f"track_{tid}"
        color = _track_color(tid)

        matched_person = (stable_mapping or {}).get(track_key)
        per_frame_person = (per_frame_match or {}).get(track_key)

        # Consistency indicator: does per-frame agree with stable?
        if stable_mapping is not None and per_frame_match is not None:
            consistent = (per_frame_person == matched_person)
            border_color = (0, 200, 0) if consistent else (0, 0, 255)
        else:
            border_color = color

        # Draw bbox  [x, y, w, h]
        cx_img, cy_img = None, None
        if i < len(bboxes) and bboxes[i] is not None:
            bb = np.array(bboxes[i], dtype=np.float32).flatten()
            if len(bb) >= 4:
                x1 = int(bb[0] * scale)
                y1 = int(bb[1] * scale)
                x2 = int((bb[0] + bb[2]) * scale)
                y2 = int((bb[1] + bb[3]) * scale)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(img, (x1-1, y1-1), (x2+1, y2+1), border_color, 1)
                cx_img = (x1 + x2) // 2
                cy_img = (y1 + y2) // 2

        # Fallback to center key if bbox missing
        if cx_img is None and i < len(centers) and centers[i] is not None:
            c = np.array(centers[i]).flatten()
            cx_img = int(c[0] * scale)
            cy_img = int(c[1] * scale)

        if cx_img is not None:
            track_center_uv[track_key] = np.array([cx_img, cy_img])

        # Label: "T{id} → person  [stable=person, frame=other]"
        match_label = matched_person if matched_person else "???"
        if (per_frame_match is not None
                and per_frame_person is not None
                and per_frame_person != matched_person):
            match_label += f"[!{per_frame_person}]"

        label = f"T{tid}→{match_label}"
        if cx_img is not None and i < len(bboxes) and bboxes[i] is not None:
            bb = np.array(bboxes[i]).flatten()
            lx, ly = int(bb[0] * scale), max(0, int(bb[1] * scale) - 8)
            cv2.putText(img, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA)

    # ── Match lines: GT → track ───────────────────────────────────────────
    for name in sorted(gt_uv.keys()):
        uv_gt = gt_uv.get(name)
        if uv_gt is None:
            continue
        ug, vg = int(uv_gt[0]), int(uv_gt[1])
        if not (0 <= ug < W and 0 <= vg < H):
            continue

        # Find the track stably assigned to this person
        matched_track_key = None
        if stable_mapping:
            for tk, pname in stable_mapping.items():
                if pname == name:
                    matched_track_key = tk
                    break

        if matched_track_key and matched_track_key in track_center_uv:
            uv_tr = track_center_uv[matched_track_key]
            dist_px = float(np.linalg.norm(uv_gt - uv_tr))

            if dist_px < 150:
                line_color = (0, 200, 0)
            elif dist_px < 400:
                line_color = (0, 165, 255)
            else:
                line_color = (0, 0, 220)

            cv2.line(img, (ug, vg), (int(uv_tr[0]), int(uv_tr[1])), line_color, 2)
            mid = ((ug + int(uv_tr[0])) // 2, (vg + int(uv_tr[1])) // 2)
            cv2.putText(img, f"{dist_px:.0f}px", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, line_color, 1, cv2.LINE_AA)
        else:
            # GT person has no matched track in this frame; draw red X
            cv2.drawMarker(img, (ug, vg), (0, 0, 220), cv2.MARKER_CROSS, 20, 2)

    # ── Frame number + consistency summary ───────────────────────────────
    cv2.putText(img, f"Frame {frame_id:05d}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    if stable_mapping is not None and per_frame_match is not None:
        n_total = len(per_frame_match)
        n_ok = sum(
            1 for tk, pn in per_frame_match.items()
            if pn is not None and pn == stable_mapping.get(tk)
        )
        status_color = (0, 200, 0) if n_ok == n_total else (0, 165, 255)
        cv2.putText(img, f"consistent {n_ok}/{n_total}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)

    return img


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Visualize TokenHMR track → EgoHumans person matching",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--sub_seq_path", required=True,
                    help="EgoHumans sub-sequence root  (e.g. .../001_tagging)")
    ap.add_argument("--cam", default="cam01",
                    help="Primary camera used for TokenHMR track")
    ap.add_argument("--out_dir", default=None,
                    help="Output directory for annotated images. "
                         "Default: <sub_seq_path>/processed_data/match_vis/<cam>")
    ap.add_argument("--frames", nargs=2, type=int, default=None, metavar=("START", "END"),
                    help="Frame range [START, END] inclusive. Default: all frames.")
    ap.add_argument("--stable_matching", action="store_true",
                    help="Compute (or reload) sequence-level stable matching before visualizing.")
    ap.add_argument("--max_dist", type=float, default=2.5,
                    help="Max 3D distance (m) for matching.")
    ap.add_argument("--scale", type=float, default=0.4,
                    help="Image scale factor for output (reduce for large sensors).")
    ap.add_argument("--fps", type=float, default=0,
                    help="If > 0, assemble output frames into an mp4 at this fps.")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    sub_seq_path = Path(args.sub_seq_path)
    out_dir = (
        Path(args.out_dir) if args.out_dir
        else sub_seq_path / "processed_data" / "match_vis" / args.cam
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load COLMAP ───────────────────────────────────────────────────────
    colmap_dir = _find_colmap_dir(sub_seq_path)
    logger.info(f"Loading COLMAP from {colmap_dir} ...")
    colmap_data = load_colmap(colmap_dir)

    R_wc, t_wc, K, fx_colmap, img_max_dim = _get_cam_extrinsics(colmap_data, args.cam)
    if R_wc is None:
        raise RuntimeError(f"Camera '{args.cam}' not found in COLMAP.")

    # ── Load track pkl ────────────────────────────────────────────────────
    pkl = _load_pkl(sub_seq_path, args.cam)
    if pkl is None:
        sys.exit(1)

    all_frames = _discover_frames(pkl)
    if args.frames:
        all_frames = [f for f in all_frames if args.frames[0] <= f <= args.frames[1]]
    logger.info(f"Processing {len(all_frames)} frames.")

    # ── Build / load stable mapping ───────────────────────────────────────
    stable_mapping: Optional[Dict] = None
    per_frame_all: Dict[int, Dict] = {}

    if args.stable_matching:
        saved = load_stable_mapping(sub_seq_path, args.cam)
        if saved is not None:
            logger.info("Loaded saved stable mapping.")
            stable_mapping = saved
        else:
            logger.info("Computing stable mapping from scratch ...")
            stable_mapping, per_frame_all = build_sequence_track_mapping(
                sub_seq_path=sub_seq_path,
                cam_name=args.cam,
                frames=all_frames,
                cam_R_wc=R_wc,
                cam_t_wc=t_wc,
                fx_colmap=fx_colmap,
                img_max_dim=img_max_dim,
                max_dist=args.max_dist,
            )
            save_stable_mapping(stable_mapping, sub_seq_path, args.cam)

    # Collect all person names seen across processed frames (for consistent coloring)
    person_set: set = set()
    for fid in all_frames:
        gtp = get_gt_pelvis(sub_seq_path, fid)
        person_set.update(gtp.keys())
    person_list = sorted(person_set)
    logger.info(f"GT persons seen: {person_list}")

    # ── Frame loop ────────────────────────────────────────────────────────
    out_paths: List[Path] = []
    for frame_id in all_frames:
        frame_data = _find_frame_data(pkl, frame_id)
        if frame_data is None:
            continue

        pred_pos = get_track_pelvis_from_pkl_frame(
            frame_data, R_wc, t_wc, fx_colmap, img_max_dim
        )
        per_frame_match = match_tracks_to_persons(pred_pos, sub_seq_path, frame_id, args.max_dist)
        per_frame_all[frame_id] = per_frame_match

        # Load camera image (optional background)
        img = _load_image(sub_seq_path, args.cam, frame_id)
        if img is None:
            # Blank canvas
            img_h = int(img_max_dim * args.scale * 9 // 16) if img_max_dim else int(2160 * args.scale)
            img_w = int(img_max_dim * args.scale) if img_max_dim else int(3840 * args.scale)
            img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
            args_scale = 1.0
        else:
            args_scale = args.scale

        img = annotate_frame(
            img=img,
            frame_id=frame_id,
            sub_seq_path=sub_seq_path,
            frame_data=frame_data,
            R_wc=R_wc,
            t_wc=t_wc,
            K=K,
            stable_mapping=stable_mapping,
            per_frame_match=per_frame_match,
            person_list=person_list,
            scale=args_scale,
        )

        out_path = out_dir / f"{frame_id:05d}.jpg"
        cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out_paths.append(out_path)

        if frame_id % 50 == 0:
            logger.info(f"  Frame {frame_id:05d} done.")

    logger.info(f"Saved {len(out_paths)} annotated frames to {out_dir}")

    # ── Print consistency summary ─────────────────────────────────────────
    if stable_mapping and per_frame_all:
        _print_consistency_summary(stable_mapping, per_frame_all)

    # ── Optional: assemble video ──────────────────────────────────────────
    if args.fps > 0 and out_paths:
        video_path = out_dir.parent / f"{args.cam}_matching.mp4"
        first = cv2.imread(str(out_paths[0]))
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            args.fps,
            (w, h),
        )
        for p in out_paths:
            frame = cv2.imread(str(p))
            if frame is not None:
                writer.write(frame)
        writer.release()
        logger.info(f"Video saved to {video_path}")


def _print_consistency_summary(
    stable_mapping: Dict[str, Optional[str]],
    per_frame_all: Dict[int, Dict[str, Optional[str]]],
) -> None:
    """Print per-track consistency statistics."""
    print("\n=== Matching Consistency Summary ===")
    print(f"Stable mapping: {stable_mapping}")
    print()

    track_keys = sorted({tk for fd in per_frame_all.values() for tk in fd.keys()})

    for tk in track_keys:
        stable_person = stable_mapping.get(tk)
        frames_seen = [fid for fid, fd in per_frame_all.items() if tk in fd]
        n = len(frames_seen)
        if n == 0:
            continue
        n_matched  = sum(1 for fid in frames_seen if per_frame_all[fid][tk] is not None)
        n_agree    = sum(1 for fid in frames_seen if per_frame_all[fid][tk] == stable_person)
        flip_to    = Counter(
            per_frame_all[fid][tk]
            for fid in frames_seen
            if per_frame_all[fid][tk] != stable_person
        )
        print(
            f"  {tk} → {stable_person or 'UNMATCHED':12s}  |  "
            f"present={n} frames  matched={n_matched}  "
            f"stable_agree={n_agree}/{n} ({100*n_agree//max(n,1)}%)  "
            + (f"flips: {dict(flip_to)}" if flip_to else "")
        )
    print()


if __name__ == "__main__":
    main()
