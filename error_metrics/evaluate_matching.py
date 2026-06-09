"""
Quantitative evaluation of smplify_multiview track-to-person matching.

Computes three metrics over a sub-sequence:
  Precision: fraction of matched tracks whose predicted pelvis is within
               `dist_thr` metres of the assigned GT person's pelvis.
  Recall:    fraction of GT persons (present in poses3d) that are
               correctly tracked (a track is assigned AND within dist_thr).
  ID-Swaps:  number of frame-to-frame changes in the nearest-track
               assignment for each GT person (per-frame greedy matching),
               summed across all GT persons.  Measures tracker instability.

Usage:
    python error_metrics/evaluate_matching.py \\
        --sub_seq_path /path/to/001_tagging \\
        --cam cam01 \\
        --method stable \\
        --dist_thr 1.0

The script reads the cached stable/trajectory mapping JSON written by
smplify_multiview (processed_data/track_mapping/<cam>_mapping_<method>.json),
plus the raw TokenHMR pkl and poses3d npy files. No SMPL model is required.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "visualization"))

from loaders.colmap_loader import load_colmap
from smplify_multiview.match import (
    get_gt_pelvis,
    get_track_pelvis_from_pkl_frame,
    load_stable_mapping,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _find_colmap_dir(sub_seq_path: Path) -> Path:
    for candidate in [sub_seq_path / "colmap" / "workplace", sub_seq_path / "colmap"]:
        if (candidate / "cameras.txt").exists() or (candidate / "cameras.bin").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP model found under {sub_seq_path}/colmap/")


def _discover_frames(sub_seq_path: Path, cam_name: str) -> List[int]:
    """Return sorted list of frame IDs from the TokenHMR track pkl."""
    pkl_path = sub_seq_path / "tokenhmr_track" / cam_name / "results" / "demo_images.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"TokenHMR pkl not found: {pkl_path}")
    pkl = joblib.load(pkl_path)
    frames = []
    for k in pkl.keys():
        try:
            frames.append(int(Path(k).stem))
        except ValueError:
            pass
    return sorted(frames)


def _load_pkl_frame(pkl: dict, frame_id: int) -> Optional[dict]:
    """Look up one frame's data in a loaded track pkl by integer frame ID."""
    for k, v in pkl.items():
        try:
            if int(Path(k).stem) == frame_id:
                return v
        except ValueError:
            pass
    return None


def _get_cam_params(colmap_data: dict, cam_name: str) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Return (R_wc, t_wc, fx, img_max_dim) for a named camera."""
    matches = [v for v in colmap_data["images"].values() if cam_name in v.get("name", "")]
    if not matches:
        raise ValueError(f"Camera '{cam_name}' not found in COLMAP images.")
    entry = matches[0]
    cam = colmap_data["cameras"][entry["camera_id"]]
    params = np.array(cam.get("params", []), dtype=np.float64)
    fx = float(params[0])
    w = int(cam["width"])
    h = int(cam["height"])
    return (
        np.array(entry["R"], dtype=np.float64),
        np.array(entry["t"], dtype=np.float64),
        fx,
        max(w, h),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame greedy matching (for ID-swap counting)
# ─────────────────────────────────────────────────────────────────────────────

def _greedy_match_frame(
    pred_positions: Dict[str, np.ndarray],   # {track_key: (3,) world pelvis}
    gt_positions:   Dict[str, np.ndarray],   # {person_name: (3,) world pelvis}
    dist_thr: float,
) -> Dict[str, Optional[str]]:
    """
    Greedy nearest-neighbour assignment: GT → track.

    Each GT person is assigned to the nearest unassigned track within dist_thr.
    Returns {person_name: track_key | None}.
    """
    if not pred_positions or not gt_positions:
        return {g: None for g in gt_positions}

    gt_names    = list(gt_positions.keys())
    track_keys  = list(pred_positions.keys())
    assignment: Dict[str, Optional[str]] = {g: None for g in gt_names}
    used_tracks: set = set()

    # Build distance matrix
    dists = np.full((len(gt_names), len(track_keys)), np.inf)
    for i, g in enumerate(gt_names):
        for j, t in enumerate(track_keys):
            dists[i, j] = float(np.linalg.norm(gt_positions[g] - pred_positions[t]))

    # Greedy: repeatedly take the smallest distance pair
    while True:
        if np.all(np.isinf(dists)):
            break
        i, j = np.unravel_index(np.argmin(dists), dists.shape)
        d = dists[i, j]
        if d >= dist_thr:
            break
        g = gt_names[i]
        t = track_keys[j]
        assignment[g] = t
        used_tracks.add(t)
        dists[i, :] = np.inf   # GT person assigned; remove from consideration
        dists[:, j] = np.inf   # Track used; remove from consideration

    return assignment


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    sub_seq_path: Path,
    cam_name: str,
    method: str,
    dist_thr: float,
    frames: Optional[List[int]] = None,
) -> Dict:
    """
    Run the full evaluation and return a result dict.

    Returns:
        {
          'precision': float,
          'recall':    float,
          'id_swaps':  int,
          'tp': int, 'fp': int, 'fn': int,
          'n_frames':  int,
          'per_person_id_swaps': {person_name: int},
        }
    """
    # ── Load stable mapping ───────────────────────────────────────────────
    stable_mapping: Optional[Dict[str, Optional[str]]] = load_stable_mapping(
        sub_seq_path, cam_name, method=method,
    )
    if stable_mapping is None:
        raise FileNotFoundError(
            f"No saved {method} mapping found for {cam_name} in "
            f"{sub_seq_path / 'processed_data' / 'track_mapping'}.  "
            f"Run smplify_multiview.run first with --matching_method {method}."
        )
    # Invert to: person_name → track_key (for fast lookup)
    person_to_track: Dict[str, Optional[str]] = {}
    for track_key, person_name in stable_mapping.items():
        if person_name is not None:
            person_to_track[person_name] = track_key

    logger.info(f"Loaded {method} mapping: {stable_mapping}")

    # ── COLMAP camera params ──────────────────────────────────────────────
    colmap_dir  = _find_colmap_dir(sub_seq_path)
    colmap_data = load_colmap(colmap_dir)
    R_wc, t_wc, fx, img_max_dim = _get_cam_params(colmap_data, cam_name)

    # ── Discover frames ───────────────────────────────────────────────────
    all_frames = _discover_frames(sub_seq_path, cam_name)
    if frames is not None:
        all_frames = [f for f in all_frames if f in set(frames)]
    logger.info(f"Evaluating {len(all_frames)} frames.")

    # ── Load pkl once ─────────────────────────────────────────────────────
    pkl_path = sub_seq_path / "tokenhmr_track" / cam_name / "results" / "demo_images.pkl"
    pkl = joblib.load(pkl_path)

    # ── Accumulators ─────────────────────────────────────────────────────
    tp = fp = fn = 0

    # For ID-swap counting: {person_name: track_key from previous frame}
    prev_greedy_assignment: Dict[str, Optional[str]] = {}
    per_person_id_swaps: Dict[str, int] = {}

    for frame_id in all_frames:
        gt_positions   = get_gt_pelvis(sub_seq_path, frame_id)
        if not gt_positions:
            continue

        frame_data = _load_pkl_frame(pkl, frame_id)
        if frame_data is None:
            fn += len(gt_positions)
            continue

        pred_positions = get_track_pelvis_from_pkl_frame(
            frame_data, R_wc, t_wc, fx, img_max_dim,
        )

        # ── Precision / Recall via stable mapping ─────────────────────────
        for gt_person, gt_pelvis in gt_positions.items():
            assigned_track = person_to_track.get(gt_person)

            if assigned_track is None or assigned_track not in pred_positions:
                # No track assigned to this person (or track not active this frame)
                fn += 1
                continue

            pred_pelvis = pred_positions[assigned_track]
            dist = float(np.linalg.norm(pred_pelvis - gt_pelvis))

            if dist < dist_thr:
                tp += 1
            else:
                # Track is active and assigned, but position is wrong
                fp += 1
                fn += 1

        # ── ID-swap counting via per-frame greedy matching ────────────────
        greedy = _greedy_match_frame(pred_positions, gt_positions, dist_thr)

        for gt_person, curr_track in greedy.items():
            prev_track = prev_greedy_assignment.get(gt_person)
            # Only count a swap when both frames have a valid assignment and they differ
            if prev_track is not None and curr_track is not None and prev_track != curr_track:
                per_person_id_swaps[gt_person] = per_person_id_swaps.get(gt_person, 0) + 1

        prev_greedy_assignment = {p: t for p, t in greedy.items() if t is not None}

    total_id_swaps = sum(per_person_id_swaps.values())

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall    = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

    return {
        "precision":            precision,
        "recall":               recall,
        "id_swaps":             total_id_swaps,
        "tp":                   tp,
        "fp":                   fp,
        "fn":                   fn,
        "n_frames":             len(all_frames),
        "per_person_id_swaps":  per_person_id_swaps,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate smplify_multiview tracker matching quality.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--sub_seq_path", required=True,
                   help="EgoHumans sub-sequence root (e.g. .../001_tagging)")
    p.add_argument("--cam", default="cam01",
                   help="Primary exo camera used for TokenHMR inference")
    p.add_argument("--method", default="stable",
                   choices=["stable", "trajectory", "perframe"],
                   help="Matching method whose saved mapping JSON to evaluate")
    p.add_argument("--dist_thr", type=float, default=1.0,
                   help="Pelvis distance threshold in metres for a correct match")
    p.add_argument("--frames", nargs=2, type=int, default=None, metavar=("START", "END"),
                   help="Evaluate only frames in [START, END] inclusive")
    p.add_argument("--out_json", default=None,
                   help="Optional path to write results as JSON")
    return p


def main() -> None:
    args = build_parser().parse_args()
    sub_seq_path = Path(args.sub_seq_path)

    frame_list = None
    if args.frames:
        frame_list = list(range(args.frames[0], args.frames[1] + 1))

    results = evaluate(
        sub_seq_path = sub_seq_path,
        cam_name     = args.cam,
        method       = args.method,
        dist_thr     = args.dist_thr,
        frames       = frame_list,
    )

    print("\n" + "=" * 60)
    print(f"  Matching Evaluation  |  {sub_seq_path.name}  |  {args.cam}  |  {args.method}")
    print("=" * 60)
    print(f"  Frames evaluated : {results['n_frames']}")
    print(f"  Distance threshold: {args.dist_thr:.2f} m")
    print(f"  TP / FP / FN     : {results['tp']} / {results['fp']} / {results['fn']}")
    print(f"  Precision        : {results['precision']:.4f}")
    print(f"  Recall           : {results['recall']:.4f}")
    print(f"  ID-Swaps (total) : {results['id_swaps']}")
    if results["per_person_id_swaps"]:
        print("  ID-Swaps per person:")
        for person, swaps in sorted(results["per_person_id_swaps"].items()):
            print(f"    {person}: {swaps}")
    print("=" * 60 + "\n")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results written to {out_path}")


if __name__ == "__main__":
    main()
