#!/usr/bin/env python3
"""
error_pve_track.py
==================
Computes Per-Vertex Error (PVE) between EgoHumans GT SMPL meshes and
TokenHMR track.py world-space predictions across all frames of a sub-sequence.

Because track.py (PHALP) assigns *stable* track IDs across frames, matching
is performed only once at an anchor frame (the first frame where both GT and
track data exist, or a caller-supplied frame).  The resulting track→GT mapping
is reused for every subsequent frame without re-matching.

Usage:
    cd /home/aloha/eth/digital_humans
    python error_metrics/error_pve_track.py \\
        --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/01_tagging/001_tagging

Optional flags:
    --max_dist 0.5        Max centroid distance (metres) for anchor-frame match
    --anchor_frame 1      Frame ID to use for matching (default: first available)
    --frames 1 500        Only evaluate frame IDs in [START, END] inclusive
    --verbose             Print per-frame details
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "visualization"))

from loaders.smpl_loader import load_smpl
from loaders.smpl_track_loader import load_smpl_track
from error_metrics.matching import match_track_to_gt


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
    """Return sorted frame IDs present in both smpl/ and smpl_tokenhmr_track/."""
    smpl_dir  = sub_seq_path / "processed_data" / "smpl"
    track_dir = sub_seq_path / "processed_data" / "smpl_tokenhmr_track"

    if not smpl_dir.exists():
        sys.exit(f"ERROR: GT SMPL directory not found: {smpl_dir}")
    if not track_dir.exists():
        sys.exit(
            f"ERROR: Track SMPL directory not found: {track_dir}\n"
            f"       Run convert_track_pkl_to_npy.py first."
        )

    gt_frames    = {int(p.stem) for p in smpl_dir.glob("*.npy")}
    track_frames = {int(p.stem) for p in track_dir.glob("*.npy")}
    common = sorted(gt_frames & track_frames)

    print(f"  GT SMPL frames:       {len(gt_frames)}")
    print(f"  Track SMPL frames:    {len(track_frames)}")
    print(f"  Frames in common:     {len(common)}")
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
        help="Max centroid distance in metres for anchor-frame match (default 0.5)",
    )
    parser.add_argument(
        "--anchor_frame", type=int, default=None,
        help="Frame ID to use for GT↔track matching (default: first available)",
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
    print(f"Match threshold: {args.max_dist} m")
    if args.anchor_frame is not None:
        print(f"Anchor frame: {args.anchor_frame}\n")
    else:
        print("Anchor frame: first available\n")

    frames = discover_frames(sub_seq_path)

    if args.frames:
        lo, hi = args.frames
        frames = [f for f in frames if lo <= f <= hi]
        print(f"  Filtered to frames {lo}–{hi}: {len(frames)} remaining\n")

    if not frames:
        sys.exit("ERROR: No frames to evaluate.")

    # ── One-time matching at anchor frame ─────────────────────────────────────
    track_to_gt = match_track_to_gt(
        sub_seq_path,
        max_dist=args.max_dist,
        anchor_frame=args.anchor_frame,
    )

    if not track_to_gt:
        sys.exit(
            "ERROR: No GT↔track matches found at anchor frame.\n"
            "       Try increasing --max_dist or check that both data dirs exist."
        )

    anchor = args.anchor_frame if args.anchor_frame is not None else frames[0]
    print(f"Anchor frame {anchor:05d}: stable mapping ({len(track_to_gt)} pair(s)):")
    for track_name, gt_name in sorted(track_to_gt.items()):
        print(f"  {track_name:12s} → {gt_name}")
    print()

    # Invert for display convenience: gt_name → track_name
    gt_to_track = {v: k for k, v in track_to_gt.items()}

    # ── Per-frame PVE using the stable mapping ────────────────────────────────
    pve_by_person:  dict[str, list[float]] = defaultdict(list)
    skipped = 0

    for frame_id in frames:
        gt_data    = load_smpl(sub_seq_path, frame_id)
        track_data = load_smpl_track(sub_seq_path, frame_id)

        if not gt_data or not track_data:
            skipped += 1
            continue

        matched_this_frame = 0
        for track_name, gt_name in track_to_gt.items():
            if gt_name not in gt_data or track_name not in track_data:
                continue
            v_gt   = gt_data[gt_name]["vertices"]      # (6890, 3)
            v_pred = track_data[track_name]["vertices"] # (6890, 3)
            err = pve(v_gt, v_pred)
            pve_by_person[gt_name].append(err)
            matched_this_frame += 1

            if args.verbose:
                print(f"  frame {frame_id:05d}  {gt_name} ↔ {track_name:12s}  "
                      f"PVE = {err * 1000:.1f} mm")

        if matched_this_frame == 0:
            skipped += 1
            if args.verbose:
                print(f"  frame {frame_id:05d}  no matched persons present "
                      f"(GT: {sorted(gt_data)}, track: {sorted(track_data)})")

    # ── Summary table ─────────────────────────────────────────────────────────
    if not pve_by_person:
        print("\nNo matched frames. Nothing to report.")
        return

    print("\n" + "═" * 60)
    print(f"{'Person':<12} {'Track':>12}  {'Frames':>7}  {'PVE mean':>10}  {'PVE std':>9}")
    print(f"{'':12} {'':>12}  {'matched':>7}  {'(mm)':>10}  {'(mm)':>9}")
    print("─" * 60)

    all_pve: list[float] = []
    for gt_name in sorted(pve_by_person.keys()):
        vals = np.array(pve_by_person[gt_name]) * 1000   # m → mm
        all_pve.extend(pve_by_person[gt_name])
        track_name = gt_to_track.get(gt_name, "?")
        print(f"{gt_name:<12} {track_name:>12}  {len(vals):>7}  "
              f"{vals.mean():>10.1f}  {vals.std():>9.1f}")

    print("─" * 60)
    a = np.array(all_pve) * 1000
    print(f"{'OVERALL':<12} {'':>12}  {len(a):>7}  {a.mean():>10.1f}  {a.std():>9.1f}")
    print(f"\nFrames evaluated: {len(frames)}  |  "
          f"matched: {len(frames) - skipped}  |  skipped: {skipped}")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
