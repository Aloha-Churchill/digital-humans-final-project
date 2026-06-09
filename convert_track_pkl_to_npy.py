#!/usr/bin/env python3
"""
convert_track_pkl_to_npy.py
===========================
Converts a PHALP/TokenHMR track.py output pkl → world-space per-frame .npy
files for the EgoHumans viser visualizer.

track.py stores per-track SMPL *parameters* (rotation matrices + betas) plus
a camera translation produced by PHALP's get_3d_parameters, which uses a
*virtual* focal length of 5000 in 256-pixel crop space.  The effective virtual
focal length in original-image pixels is therefore:

    f_virtual = 5000 / 256 * max(img_w, img_h)

This is the same formula as cam_crop_to_full used by demo.py.  This script:

  1. Runs a batched SMPL forward pass to get body-centered vertices (6890,3).
  2. Adds the scaled camera translation to put vertices in real camera space:
       cam_t_real = cam_t_virtual * (fx_colmap / f_virtual)
  3. Applies COLMAP extrinsics to get world-space vertices.

Output format matches smpl_tokenhmr_loader.py:
  processed_data/smpl_tokenhmr/{frame_id:05d}.npy
  → { 'track_<tid>': {'vertices': np.ndarray(6890,3)} }

Usage:
    python convert_track_pkl_to_npy.py \\
        --sub_seq_path /path/to/001_tagging \\
        --cam cam01

    # Custom pkl location or output dir:
    python convert_track_pkl_to_npy.py \\
        --sub_seq_path /path/to/001_tagging --cam cam01 \\
        --pkl /path/to/demo_images.pkl \\
        --out_dir /custom/output/dir
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "visualization"))
from loaders.colmap_loader import load_colmap
from config import SMPL_BODY_MODELS as _DEFAULT_SMPL_BODY_MODELS

SMPL_F_CROP = 5000.0    # focal length PHALP uses in 256-pixel crop space
SMPL_CROP_SIZE = 256.0  # render/crop resolution used by PHALP


# ─────────────────────────────────────────────────────────────────────────────
# COLMAP helpers  (identical to convert_tokenhmr_to_npy.py)
# ─────────────────────────────────────────────────────────────────────────────

def _find_colmap_dir(sub_seq_path: Path) -> Path:
    for candidate in [
        sub_seq_path / "colmap" / "workplace",
        sub_seq_path / "colmap",
    ]:
        if (candidate / "cameras.txt").exists() or (candidate / "cameras.bin").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP model found under {sub_seq_path}/colmap/")


def _get_cam_extrinsics(colmap_data: dict, cam_name: str):
    """Return (R, t, fx, img_w, img_h) for the first COLMAP entry matching cam_name."""
    matches = [v for v in colmap_data["images"].values() if cam_name in v.get("name", "")]
    if not matches:
        avail = sorted({v["name"].split("/")[0] for v in colmap_data["images"].values()})
        raise ValueError(f"Camera '{cam_name}' not found. Available: {avail}")
    entry  = min(matches, key=lambda v: v["name"])
    cam_id = entry["camera_id"]
    cam    = colmap_data["cameras"][cam_id]
    fx     = float(cam["params"][0])
    img_w  = int(cam["width"])
    img_h  = int(cam["height"])
    R      = np.array(entry["R"], dtype=np.float64)
    t      = np.array(entry["t"], dtype=np.float64)
    return R, t, fx, img_w, img_h


# ─────────────────────────────────────────────────────────────────────────────
# SMPL model
# ─────────────────────────────────────────────────────────────────────────────

def _load_smpl(model_path: str):
    """Load a neutral SMPL model via smplx."""
    import smplx
    return smplx.create(
        model_path=model_path,
        model_type="smpl",
        gender="neutral",
        num_betas=10,
        batch_size=1,
    ).eval()


def _smpl_vertices_batch(smpl_model, smpl_params_list: list[dict]) -> np.ndarray:
    """
    Run SMPL forward on a list of per-person param dicts.
    Each dict has global_orient (1,3,3), body_pose (23,3,3), betas (10,).
    Returns (N, 6890, 3) float32 vertices in body-centred space.
    """
    if not smpl_params_list:
        return np.zeros((0, 6890, 3), dtype=np.float32)

    n = len(smpl_params_list)
    global_orient = torch.from_numpy(
        np.stack([p["global_orient"] for p in smpl_params_list])  # (N,1,3,3)
    ).float()
    body_pose = torch.from_numpy(
        np.stack([p["body_pose"] for p in smpl_params_list])       # (N,23,3,3)
    ).float()
    betas = torch.from_numpy(
        np.stack([p["betas"] for p in smpl_params_list])            # (N,10)
    ).float()

    # smplx expects (N,1,3,3) for global_orient and (N,23,3,3) for body_pose
    with torch.no_grad():
        output = smpl_model(
            global_orient=global_orient,
            body_pose=body_pose,
            betas=betas,
            pose2rot=False,
        )
    return output.vertices.numpy().astype(np.float32)   # (N,6890,3)


# ─────────────────────────────────────────────────────────────────────────────
# Transform
# ─────────────────────────────────────────────────────────────────────────────

def _to_world(verts_body: np.ndarray, cam_t_virt: np.ndarray,
              R: np.ndarray, t: np.ndarray, scale: float) -> np.ndarray:
    """
    verts_body : (6890,3) body-centred vertices
    cam_t_virt : (3,)    camera translation in virtual space
                         (PHALP uses f=5000 in 256-px crop space;
                          scale = fx_colmap / (5000/256 * max_dim))
    R, t       : COLMAP extrinsics  x_cam = R @ x_world + t
    scale      : fx_colmap / f_virtual  (all three components scale equally)
    """
    # Only tz needs scaling (PHALP virtual focal → metric depth).
    # tx and ty are already in metric units after PHALP's crop-to-full correction.
    cam_t_real       = cam_t_virt.astype(np.float64).copy()
    cam_t_real[2]   *= scale
    verts_cam   = verts_body.astype(np.float64) + cam_t_real
    verts_world = (verts_cam - t[None, :]) @ R
    return verts_world.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Frame index extraction
# ─────────────────────────────────────────────────────────────────────────────

def _frame_id_from_path(frame_path: str) -> int | None:
    """Extract integer frame index from a path like '.../00042.jpg'."""
    stem = Path(frame_path).stem
    try:
        return int(stem)
    except ValueError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sub_seq_path", required=True,
                        help="EgoHumans sub-sequence root (e.g. .../001_tagging)")
    parser.add_argument("--cam", default="cam01",
                        help="Camera name used for tracking (default: cam01)")
    parser.add_argument("--pkl", default=None,
                        help="Explicit path to the track.py pkl "
                             "(default: <sub_seq_path>/tokenhmr_track/<cam>/results/demo_images.pkl)")
    parser.add_argument("--out_dir", default=None,
                        help="Output dir (default: <sub_seq_path>/processed_data/smpl_tokenhmr)")
    parser.add_argument("--smpl_model_path",
                        default=_DEFAULT_SMPL_BODY_MODELS,
                        help="Directory containing smpl/SMPL_NEUTRAL.pkl")
    args = parser.parse_args()

    sub_seq_path = Path(args.sub_seq_path)
    pkl_path     = Path(args.pkl) if args.pkl else \
                   sub_seq_path / "tokenhmr_track" / args.cam / "results" / "demo_images.pkl"
    out_dir      = Path(args.out_dir) if args.out_dir else \
                   sub_seq_path / "processed_data" / "smpl_tokenhmr_track"

    if not pkl_path.exists():
        print(f"ERROR: pkl not found: {pkl_path}", file=sys.stderr)
        sys.exit(1)

    # ── COLMAP ───────────────────────────────────────────────────────────────
    print(f"Loading COLMAP for {sub_seq_path.name}...")
    colmap_dir           = _find_colmap_dir(sub_seq_path)
    colmap_data          = load_colmap(colmap_dir)
    R, t, fx, img_w, img_h = _get_cam_extrinsics(colmap_data, args.cam)
    # PHALP get_3d_parameters uses focal_length=5000 in 256-px crop space.
    # Effective virtual focal length in original-image pixels:
    f_virtual = SMPL_F_CROP / SMPL_CROP_SIZE * max(img_w, img_h)
    scale     = fx / f_virtual
    print(f"  Camera: {args.cam}  {img_w}x{img_h}  fx={fx:.1f}  "
          f"f_virtual={f_virtual:.0f}  scale={scale:.5f}")

    # ── SMPL model ───────────────────────────────────────────────────────────
    print(f"Loading SMPL from {args.smpl_model_path}...")
    smpl_model = _load_smpl(args.smpl_model_path)
    # Expand batch size dynamically: smplx needs batch_size set at init,
    # so we'll call forward per-frame (small N, fast enough).

    # ── pkl ──────────────────────────────────────────────────────────────────
    print(f"Loading pkl: {pkl_path}")
    import joblib
    pkl = joblib.load(pkl_path)
    print(f"  Frames in pkl: {len(pkl)}")

    out_dir.mkdir(parents=True, exist_ok=True)

    saved = skipped = 0

    for frame_key in sorted(pkl.keys()):
        frame_data = pkl[frame_key]
        frame_id   = _frame_id_from_path(frame_key)
        if frame_id is None:
            skipped += 1
            continue

        tids       = frame_data.get("tid", [])
        smpl_list  = frame_data.get("smpl", [])
        cam_list   = frame_data.get("camera", [])

        if not tids or not smpl_list:
            skipped += 1
            continue

        # Batch SMPL forward pass for all people in this frame
        try:
            # smplx model was created with batch_size=1; run each person separately
            # re-creating per frame is slow; re-use model with dynamic input instead
            all_verts = []
            for smpl_params in smpl_list:
                verts = _smpl_vertices_batch(smpl_model, [smpl_params])  # (1,6890,3)
                all_verts.append(verts[0])                                # (6890,3)
        except Exception as e:
            print(f"  SMPL failed frame {frame_id}: {e}")
            skipped += 1
            continue

        frame_out: dict[str, dict] = {}
        for i, (tid, verts_body, cam_t) in enumerate(zip(tids, all_verts, cam_list)):
            try:
                verts_world = _to_world(verts_body, np.array(cam_t), R, t, scale)
                frame_out[f"track_{tid}"] = {"vertices": verts_world}
            except Exception as e:
                print(f"  Transform failed frame {frame_id} track {tid}: {e}")

        if not frame_out:
            skipped += 1
            continue

        np.save(str(out_dir / f"{frame_id:05d}.npy"), frame_out)
        saved += 1

    print(f"\nDone. Saved {saved} frames to {out_dir}")
    if skipped:
        print(f"Skipped {skipped} frames (no detections or errors)")


if __name__ == "__main__":
    main()
