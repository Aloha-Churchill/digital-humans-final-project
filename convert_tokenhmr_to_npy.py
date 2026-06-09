#!/usr/bin/env python3
"""
convert_tokenhmr_to_npy.py
==========================
Converts TokenHMR .npz outputs → world-space per-frame .npy files for the
EgoHumans viser visualizer.

TokenHMR outputs vertices in body-centred OpenCV camera space (SMPL metres)
and a camera translation cam_t = [tx, ty, tz_virtual] where tx/ty are in real
metric units but tz is scaled by a virtual focal length.  This script:

  1. Scales tz to real metres:  tz_real = tz_virtual × (fx_colmap / f_virtual)
     where f_virtual = 5000 / 256 × max(img_w, img_h)
  2. Computes camera-space vertices: V_cam = verts + cam_t_real
  3. Transforms to EgoHumans world (aria01) frame using COLMAP cam01 extrinsics:
     V_world = (V_cam − t) @ R           [COLMAP: x_cam = R @ x_world + t]

The result matches the format expected by visualization/loaders/smpl_tokenhmr_loader.py:
  {frame_id:05d}.npy  →  { 'person_0': {'vertices': (6890,3)}, ... }

Usage:
    python convert_tokenhmr_to_npy.py \\
        --sub_seq_path /path/to/001_tagging \\
        --cam cam01

    # Override output location (default: <sub_seq_path>/processed_data/smpl_tokenhmr)
    python convert_tokenhmr_to_npy.py \\
        --sub_seq_path /path/to/001_tagging --cam cam01 \\
        --out_dir /custom/output/dir
"""

import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "visualization"))
from loaders.colmap_loader import load_colmap


# ─────────────────────────────────────────────────────────────────────────────
# COLMAP helpers
# ─────────────────────────────────────────────────────────────────────────────

def _find_colmap_dir(sub_seq_path: Path) -> Path:
    """Return the colmap model directory (handles workplace/ subdirectory)."""
    for candidate in [
        sub_seq_path / "colmap" / "workplace",
        sub_seq_path / "colmap",
    ]:
        if (candidate / "cameras.txt").exists() or (candidate / "cameras.bin").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP model found under {sub_seq_path}/colmap/")


def _get_cam_extrinsics(colmap_data: dict, cam_name: str) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """
    Return (R, t, fx, img_w, img_h) for the first COLMAP entry matching cam_name.
    R, t satisfy  x_cam = R @ x_world + t  (COLMAP/OpenCV convention).
    Since exo cameras are static, any frame's entry gives the same pose.
    """
    matches = [
        v for v in colmap_data["images"].values()
        if cam_name in v.get("name", "")
    ]
    if not matches:
        raise ValueError(
            f"Camera '{cam_name}' not found in COLMAP images.  "
            f"Available names: {sorted({v['name'].split('/')[0] for v in colmap_data['images'].values()})}"
        )
    entry = min(matches, key=lambda v: v["name"])  # earliest frame
    cam_id = entry["camera_id"]
    params = colmap_data["cameras"][cam_id]["params"]
    fx = float(params[0])
    w  = int(colmap_data["cameras"][cam_id]["width"])
    h  = int(colmap_data["cameras"][cam_id]["height"])
    return np.array(entry["R"], dtype=np.float64), np.array(entry["t"], dtype=np.float64), fx, w, h


# ─────────────────────────────────────────────────────────────────────────────
# Transformation
# ─────────────────────────────────────────────────────────────────────────────

def tokenhmr_to_world(
    verts: np.ndarray,
    cam_t: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    scale_z: float,
) -> np.ndarray:
    """
    Transform TokenHMR vertices to EgoHumans world (aria01) space.

    Args:
        verts    : (6890, 3) body-centred vertices in camera space [SMPL metres,
                   OpenCV convention: X-right, Y-down, Z-forward].
        cam_t    : (3,) camera translation [tx, ty, tz_virtual].
                   tx/ty are real metric; tz needs scale_z correction.
        R        : (3, 3) COLMAP rotation  x_cam = R @ x_world + t
        t        : (3,)  COLMAP translation
        scale_z  : tz_real = tz_virtual × scale_z  (= fx_colmap / f_virtual)

    Returns:
        (6890, 3) vertices in EgoHumans world (aria01) frame [metres].
    """
    cam_t_real = np.array([cam_t[0], cam_t[1], cam_t[2] * scale_z], dtype=np.float64)
    verts_cam  = verts.astype(np.float64) + cam_t_real          # (6890, 3) camera space
    verts_world = (verts_cam - t[None, :]) @ R                  # (6890, 3) world space
    return verts_world.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Frame indexing
# ─────────────────────────────────────────────────────────────────────────────

def index_npz_dir(npz_dir: Path) -> dict[int, dict[int, Path]]:
    """
    Returns {frame_id: {person_id: path}} from files named NNNNN_P.npz.
    """
    frames: dict[int, dict[int, Path]] = {}
    for p in npz_dir.glob("*.npz"):
        parts = p.stem.rsplit("_", 1)
        if len(parts) != 2:
            continue
        try:
            frame_id  = int(parts[0])
            person_id = int(parts[1])
        except ValueError:
            continue
        frames.setdefault(frame_id, {})[person_id] = p
    return frames


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sub_seq_path", required=True,
                        help="Path to EgoHumans sub-sequence root (e.g. .../001_tagging)")
    parser.add_argument("--cam", default="cam01",
                        help="Exo camera name used for TokenHMR inference (default: cam01)")
    parser.add_argument("--out_dir", default=None,
                        help="Output directory (default: <sub_seq_path>/processed_data/smpl_tokenhmr)")
    args = parser.parse_args()

    sub_seq_path = Path(args.sub_seq_path)
    npz_dir      = sub_seq_path / "tokenhmr_out" / args.cam
    out_dir      = Path(args.out_dir) if args.out_dir else sub_seq_path / "processed_data" / "smpl_tokenhmr"

    if not npz_dir.exists():
        print(f"ERROR: TokenHMR output directory not found: {npz_dir}", file=sys.stderr)
        sys.exit(1)

    # ── Load COLMAP ──────────────────────────────────────────────────────────
    print(f"Loading COLMAP for {sub_seq_path.name}...")
    colmap_dir  = _find_colmap_dir(sub_seq_path)
    colmap_data = load_colmap(colmap_dir)
    R, t, fx, img_w, img_h = _get_cam_extrinsics(colmap_data, args.cam)

    # Virtual focal length used by TokenHMR's cam_crop_to_full
    f_virtual = 5000.0 / 256.0 * max(img_w, img_h)
    scale_z   = fx / f_virtual

    print(f"  Camera:    {args.cam}  ({img_w}×{img_h})")
    print(f"  fx_colmap: {fx:.1f} px")
    print(f"  f_virtual: {f_virtual:.0f} px")
    print(f"  scale_z:   {scale_z:.5f}  (tz_virtual → tz_real)")

    # ── Index npz files ──────────────────────────────────────────────────────
    frames = index_npz_dir(npz_dir)
    if not frames:
        print(f"ERROR: No .npz files found in {npz_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"\nFound {len(frames)} frames in {npz_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    skipped = 0
    saved   = 0

    for frame_id in sorted(frames.keys()):
        person_npzs = frames[frame_id]

        frame_data: dict[str, dict] = {}

        # Sort persons by camera-space X (left→right) for consistent ordering
        persons_cam_x = {}
        for pid, npz_path in person_npzs.items():
            try:
                d = np.load(npz_path)
                persons_cam_x[pid] = (d["verts"], d["cam_t"])
            except Exception as e:
                print(f"  Warning: could not load {npz_path.name}: {e}")

        sorted_pids = sorted(persons_cam_x.keys(),
                             key=lambda pid: float(persons_cam_x[pid][1][0]))  # sort by tx

        for rank, pid in enumerate(sorted_pids):
            verts, cam_t = persons_cam_x[pid]
            try:
                verts_world = tokenhmr_to_world(verts, cam_t, R, t, scale_z)
                frame_data[f"person_{rank}"] = {"vertices": verts_world}
            except Exception as e:
                print(f"  Warning: transform failed for frame {frame_id} person {pid}: {e}")

        if not frame_data:
            skipped += 1
            continue

        out_path = out_dir / f"{frame_id:05d}.npy"
        np.save(str(out_path), frame_data)
        saved += 1

    print(f"\nDone. Saved {saved} frames to {out_dir}")
    if skipped:
        print(f"Skipped {skipped} frames (no valid person data)")


if __name__ == "__main__":
    main()
