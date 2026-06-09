#!/usr/bin/env python3
"""
error_pve.py
============
Computes Per-Vertex Error (PVE) between EgoHumans GT SMPL meshes and TokenHMR
world-space predictions across all frames of a sub-sequence.

Matching strategy: centroid proximity in world space. For each GT person
(aria01, aria02, …), the TokenHMR prediction whose mesh centroid is closest is
selected, subject to a configurable maximum-distance threshold.  Each prediction
is matched at most once (greedy nearest-neighbour, sorted by GT name).

Usage:
    cd /home/aloha/eth/digital_humans
    python error_metrics/error_pve.py \\
        --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/01_tagging/001_tagging

    # On the cluster:
    python error_metrics/error_pve.py \\
        --sub_seq_path /work/courses/digital_human/team5/data/01_tagging/001_tagging

Optional flags:
    --max_dist 0.5      Max centroid distance (metres) to accept a match (default 0.5)
    --frames 1 50       Only evaluate frame IDs in [START, END] inclusive
    --verbose           Print per-frame match details
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Allow `from loaders...` / `from utils...` whether run from repo root or error_metrics/
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "visualization"))

from loaders.smpl_loader import load_smpl
from loaders.smpl_tokenhmr_loader import load_smpl_tokenhmr
from utils.matching import match_by_centroid


# ──────────────────────────────────────────────────────────────────────────────
# Metric
# ──────────────────────────────────────────────────────────────────────────────

def pve(verts_gt: np.ndarray, verts_pred: np.ndarray) -> float:
    """Mean per-vertex Euclidean error in metres.  Both inputs: (6890, 3)."""
    return float(np.linalg.norm(verts_gt - verts_pred, axis=1).mean())


# ──────────────────────────────────────────────────────────────────────────────
# Frame discovery
# ──────────────────────────────────────────────────────────────────────────────

def discover_frames(sub_seq_path: Path) -> list[int]:
    """Return sorted frame IDs present in both smpl/ and smpl_tokenhmr/."""
    smpl_dir  = sub_seq_path / "processed_data" / "smpl"
    tkhmr_dir = sub_seq_path / "processed_data" / "smpl_tokenhmr"

    if not smpl_dir.exists():
        sys.exit(f"ERROR: GT SMPL directory not found: {smpl_dir}")
    if not tkhmr_dir.exists():
        sys.exit(f"ERROR: TokenHMR directory not found: {tkhmr_dir}\n"
                 f"       Run convert_tokenhmr_to_npy.py first.")

    gt_frames   = {int(p.stem) for p in smpl_dir.glob("*.npy")}
    pred_frames = {int(p.stem) for p in tkhmr_dir.glob("*.npy")}
    common = sorted(gt_frames & pred_frames)

    print(f"  GT SMPL frames:     {len(gt_frames)}")
    print(f"  TokenHMR frames:    {len(pred_frames)}")
    print(f"  Frames in common:   {len(common)}")
    return common


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sub_seq_path", required=True,
        help="Path to EgoHumans sub-sequence root (e.g. .../001_tagging)",
    )
    parser.add_argument(
        "--max_dist", type=float, default=0.5,
        help="Max centroid distance in metres to accept a GT↔pred match (default 0.5)",
    )
    parser.add_argument(
        "--frames", nargs=2, type=int, metavar=("START", "END"),
        help="Only evaluate frame IDs in [START, END] inclusive",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print per-frame matching details",
    )
    args = parser.parse_args()

    sub_seq_path = Path(args.sub_seq_path)
    if not sub_seq_path.exists():
        sys.exit(f"ERROR: sub_seq_path not found: {sub_seq_path}")

    print(f"\nEvaluating: {sub_seq_path}")
    print(f"Match threshold: {args.max_dist} m\n")

    frames = discover_frames(sub_seq_path)

    if args.frames:
        lo, hi = args.frames
        frames = [f for f in frames if lo <= f <= hi]
        print(f"  Filtered to frames {lo}–{hi}: {len(frames)} remaining\n")

    if not frames:
        sys.exit("ERROR: No frames to evaluate.")

    # {gt_person: [pve_metres_per_frame]}
    pve_by_person:  dict[str, list[float]] = defaultdict(list)
    dist_by_person: dict[str, list[float]] = defaultdict(list)
    skipped = 0

    for frame_id in frames:
        gt_data   = load_smpl(sub_seq_path, frame_id)
        pred_data = load_smpl_tokenhmr(sub_seq_path, frame_id)

        if not gt_data or not pred_data:
            skipped += 1
            continue

        pairs = match_by_centroid(gt_data, pred_data, max_dist=args.max_dist)

        if not pairs:
            skipped += 1
            if args.verbose:
                print(f"  frame {frame_id:05d}  no matches within {args.max_dist} m "
                      f"(GT: {sorted(gt_data)}, pred: {sorted(pred_data)})")
            continue

        if args.verbose:
            print(f"  frame {frame_id:05d}  {len(pairs)} match(es):")

        for gt_name, pred_name, centroid_dist in pairs:
            v_gt   = gt_data[gt_name]["vertices"]     # (6890, 3)
            v_pred = pred_data[pred_name]["vertices"]  # (6890, 3)
            err = pve(v_gt, v_pred)
            pve_by_person[gt_name].append(err)
            dist_by_person[gt_name].append(centroid_dist)

            if args.verbose:
                print(f"    {gt_name} ↔ {pred_name:10s}  "
                      f"centroid dist = {centroid_dist*100:5.1f} cm  "
                      f"PVE = {err*1000:.1f} mm")

    # ── Summary table ─────────────────────────────────────────────────────────
    if not pve_by_person:
        print("\nNo matched frames. Nothing to report.")
        return

    print("\n" + "═" * 64)
    print(f"{'Person':<12} {'Matched':>7}  {'PVE mean':>10}  {'PVE std':>9}  {'Match dist':>11}")
    print(f"{'':12} {'frames':>7}  {'(mm)':>10}  {'(mm)':>9}  {'mean (cm)':>11}")
    print("─" * 64)

    all_pve: list[float] = []
    for person in sorted(pve_by_person.keys()):
        vals  = np.array(pve_by_person[person]) * 1000   # m → mm
        dists = np.array(dist_by_person[person]) * 100   # m → cm
        all_pve.extend(pve_by_person[person])
        print(f"{person:<12} {len(vals):>7}  {vals.mean():>10.1f}  {vals.std():>9.1f}  {dists.mean():>10.1f}")

    print("─" * 64)
    a = np.array(all_pve) * 1000
    print(f"{'OVERALL':<12} {len(a):>7}  {a.mean():>10.1f}  {a.std():>9.1f}")
    print(f"\nFrames evaluated: {len(frames)}  |  matched: {len(frames) - skipped}  |  skipped: {skipped}")
    print("═" * 64 + "\n")


if __name__ == "__main__":
    main()
