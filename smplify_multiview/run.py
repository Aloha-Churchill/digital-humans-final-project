"""
End-to-end refinement pipeline entry point.

Usage:
    # Refine TokenHMR track.py predictions for a full sub-sequence
    python -m smplify_multiview.run \\
        --sub_seq_path /media/aloha/.../data/01_tagging/001_tagging \\
        --cam cam01 \\
        --aria_name aria01 \\
        --out_dir /tmp/smplify_refined

    # Use only exo cameras (skip ego/aria)
    python -m smplify_multiview.run \\
        --sub_seq_path ...  --cam cam01 --aria_name aria01 \\
        --view_cams cam01 cam02 cam03

DATA LOADING PLACEHOLDERS:
    Search for the string  «DATA LOADING PLACEHOLDER»  to find every
    section that must be adapted to your specific data format / file layout.
    Most hooks map directly to existing project loaders:
        colmap_loader.load_colmap():          camera K, R, t
        poses2d_loader.load_poses2d():        2D keypoints
        smpl_tokenhmr_loader / track pkl:     SMPL initialisation
"""

from __future__ import annotations

import argparse
import joblib
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# ── Project imports ───────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "visualization"))
sys.path.insert(0, str(_REPO_ROOT))

from loaders.colmap_loader   import load_colmap
from loaders.poses2d_loader  import load_poses2d
from loaders.poses3d_loader  import load_poses3d

from smplify_multiview.camera   import colmap_extrinsics_to_world_pose, axis_angle_to_matrix
from smplify_multiview.snap     import snap_to_aria, cam_params_to_world
from smplify_multiview.optimize import run_smplify, compute_mpjpe, params_to_vertices, OptimConfig
from smplify_multiview.match    import (
    match_tracks_to_persons,
    build_sequence_track_mapping,
    build_trajectory_track_mapping,
    load_stable_mapping,
    save_stable_mapping,
)
from smplify_multiview.vis_match import render_matching_frame

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# «DATA LOADING PLACEHOLDER» §1: SMPL model
# ─────────────────────────────────────────────────────────────────────────────

def load_smpl_model(smpl_model_dir: str):
    """
    Load a neutral SMPL model via smplx.

    smpl_model_dir should contain:
        smpl/SMPL_NEUTRAL.pkl   (or SMPL_FEMALE.pkl / SMPL_MALE.pkl)

    Adjust model_type / gender as needed.
    """
    import smplx
    return smplx.create(
        model_path=smpl_model_dir,
        model_type="smpl",
        gender="neutral",
        num_betas=10,
        batch_size=1,
    ).eval()


# ─────────────────────────────────────────────────────────────────────────────
# «DATA LOADING PLACEHOLDER» §2: Aria trajectory
# ─────────────────────────────────────────────────────────────────────────────

_COLMAP_TRANSFORMS_CACHE: dict = {}
_ARIA_RGB_W = 1408  # Aria RGB image width (and height; square sensor)


def _load_colmap_transforms(sub_seq_path: Path) -> dict:
    """Load colmap_from_aria_transforms.pkl (cached per sub-sequence path)."""
    key = str(sub_seq_path)
    if key not in _COLMAP_TRANSFORMS_CACHE:
        for candidate in [
            sub_seq_path / "colmap" / "workplace" / "colmap_from_aria_transforms.pkl",
            sub_seq_path / "colmap" / "colmap_from_aria_transforms.pkl",
        ]:
            if candidate.exists():
                import pickle
                with open(candidate, "rb") as f:
                    _COLMAP_TRANSFORMS_CACHE[key] = pickle.load(f)
                break
        else:
            _COLMAP_TRANSFORMS_CACHE[key] = {}
    return _COLMAP_TRANSFORMS_CACHE[key]


def _load_aria_calib_for_frame(
    sub_seq_path: Path,
    aria_name: str,
    frame_id: int,
) -> tuple:
    """
    Parse one calib txt file and return both extrinsics and RGB intrinsics.

    Returns:
        R_wc         : (3, 3) float32 world->cam unit rotation; None on failure
        t_wc         : (3,)   float32 world->cam translation; None on failure
        fisheye_params: (15,) float32 radtanthinprsim intrinsics; None on failure
        t_w          : (3,)   float32 camera centre in world; None on failure
    """
    calib_path = sub_seq_path / "ego" / aria_name / "calib" / f"{frame_id:05d}.txt"
    if not calib_path.exists():
        return None, None, None, None

    with open(calib_path) as f:
        lines = f.readlines()

    lines = [l.strip() for l in lines[1:] if l.strip()]
    if len(lines) < 3:
        return None, None, None, None

    # Intrinsics: line index 1 (15 numbers: f, cx, cy, k0..k5, p0, p1, s0..s3)
    intrinsics_raw = np.array([float(x) for x in lines[1].split()], dtype=np.float32)
    if len(intrinsics_raw) != 15:
        return None, None, None, None

    # Extrinsics: line index 2 (12 numbers, column-major (4,3) → transpose to (3,4) [R|t])
    rgb_flat = np.array([float(x) for x in lines[2].split()], dtype=np.float64)
    if len(rgb_flat) != 12:
        return None, None, None, None

    E_raw_34 = rgb_flat.reshape(4, 3).T
    E_raw = np.eye(4, dtype=np.float64)
    E_raw[:3, :] = E_raw_34

    # Convert from ariaN SLAM world → shared aria01 world frame.
    # colmap_from_aria_transforms maps each ariaN SLAM frame to the aria01 SLAM frame,
    # which is also the COLMAP/processed_data world frame for this dataset.
    transforms = _load_colmap_transforms(sub_seq_path)
    A1 = np.array(transforms.get("aria01", np.eye(4)), dtype=np.float64)
    AN = np.array(transforms.get(aria_name, np.eye(4)), dtype=np.float64)
    E = E_raw @ (np.linalg.inv(AN) @ A1)

    S = float(np.linalg.norm(E[:3, 0]))
    R_wc_np  = (E[:3, :3] / S).astype(np.float32)        # world→cam unit rotation
    t_w_np   = np.linalg.inv(E)[:3, 3].astype(np.float32) # camera centre in world
    t_wc_np  = (-R_wc_np @ t_w_np).astype(np.float32)

    # Aria RGB images in EgoHumans are stored rotated 90° CW relative to the
    # physical camera frame.  Rotate the projection axes to match the stored image:
    #   new cam-x = −old cam-y  (image u corresponds to −physical y)
    #   new cam-y = +old cam-x  (image v corresponds to +physical x)
    #   new cam-z = old cam-z   (depth unchanged)
    # This is a 90° CCW rotation of the camera axes (= 90° CW rotation of the image).
    # The camera centre t_w_np is invariant to this transformation.
    R_rot = R_wc_np.copy()
    R_rot[0, :] = -R_wc_np[1, :]
    R_rot[1, :] =  R_wc_np[0, :]
    t_rot = t_wc_np.copy()
    t_rot[0] = -t_wc_np[1]
    t_rot[1] =  t_wc_np[0]

    # Rotate the principal point the same way:
    #   cx_stored = W − cy_phys,  cy_stored = cx_phys   (W = 1408 for aria RGB)
    intr = intrinsics_raw.copy()
    intr[1] = _ARIA_RGB_W - intrinsics_raw[2]   # new cx = W − old cy
    intr[2] = intrinsics_raw[1]                  # new cy = old cx

    return (
        torch.tensor(R_rot),
        torch.tensor(t_rot),
        torch.tensor(intr),
        torch.tensor(t_w_np),
    )


def _load_aria_pose_from_calib(
    sub_seq_path: Path,
    aria_name: str,
    frame_id: int,
) -> tuple:
    """
    Load per-frame Aria camera pose from the dense calib txt files.

    Each aria has a calib/ directory with one .txt per frame containing
    the RGB camera's world→camera extrinsics in that aria's own SLAM world frame.
    We apply the colmap_from_aria transform to convert to the shared aria01 world frame.

    Returns:
        R_cw : (3, 3) float32 camera->world; None if not available
        t_w  : (3,)   float32 camera centre in aria01 world; None if not available
    """
    calib_path = sub_seq_path / "ego" / aria_name / "calib" / f"{frame_id:05d}.txt"
    if not calib_path.exists():
        return None, None

    with open(calib_path) as f:
        lines = f.readlines()

    # Drop header line; lines are groups of 7: person_id, rgb_intrinsics,
    # rgb_extrinsics, left_intrinsics, left_extrinsics, right_intrinsics,
    # right_extrinsics.  We only need rgb_extrinsics (index 2).
    lines = [l.strip() for l in lines[1:] if l.strip()]
    if len(lines) < 3:
        return None, None

    # Parse 12-number rgb extrinsics stored column-major as (4,3), then transposed
    # to give [R | t] (3×4) with R a unit rotation and t in ariaN's SLAM world frame.
    rgb_flat = np.array([float(x) for x in lines[2].split()], dtype=np.float64)
    if len(rgb_flat) != 12:
        logger.warning(f"[calib] {aria_name} frame {frame_id}: expected 12 extrinsic values, got {len(rgb_flat)}.")
        return None, None

    E_raw_34 = rgb_flat.reshape(4, 3).T        # (3, 4): [R | t] in ariaN world
    E_raw = np.eye(4, dtype=np.float64)
    E_raw[:3, :] = E_raw_34

    # Convert from ariaN SLAM world → shared aria01 world frame (= COLMAP world).
    transforms = _load_colmap_transforms(sub_seq_path)
    A1 = np.array(transforms.get("aria01", np.eye(4)), dtype=np.float64)
    AN = np.array(transforms.get(aria_name, np.eye(4)), dtype=np.float64)
    coord_transform = np.linalg.inv(AN) @ A1

    E = E_raw @ coord_transform                    # (4, 4) aria01-world → cam

    # Normalise the tiny residual scale (≤ 0.3% in practice).
    S = float(np.linalg.norm(E[:3, 0]))
    R_wc = (E[:3, :3] / S).astype(np.float32)      # unit world→cam rotation
    pos_world = np.linalg.inv(E)[:3, 3].astype(np.float32)  # camera centre in aria01 world

    # colmap_extrinsics_to_world_pose convention: R_cw = R_wc.T, t_w = pos_world
    R_cw = torch.tensor(R_wc.T, dtype=torch.float32)
    t_w  = torch.tensor(pos_world, dtype=torch.float32)
    return R_cw, t_w


def _slerp_rotation(R1: torch.Tensor, R2: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    SLERP between two rotation matrices R1 and R2 at interpolation factor alpha ∈ [0, 1].

    Uses the matrix logarithm of the relative rotation R_rel = R1.T @ R2,
    then scales the log by alpha and maps back via matrix exponential.
    Falls back to R1 when the angle is negligibly small.
    """
    R_rel = R1.T @ R2
    trace = (R_rel[0, 0] + R_rel[1, 1] + R_rel[2, 2]).clamp(-1.0 + 1e-7, 3.0 - 1e-7)
    cos_angle = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    angle = torch.acos(cos_angle)
    if angle.abs().item() < 1e-6:
        return R1.clone()
    sin_angle = torch.sin(angle)
    log_R_rel = (angle / (2.0 * sin_angle)) * (R_rel - R_rel.T)
    return R1 @ torch.matrix_exp(alpha * log_R_rel)


def load_aria_pose_for_frame(
    sub_seq_path: Path,
    aria_name: str,        # e.g. "aria01"
    frame_id: int,
    colmap_data: dict,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Load Aria camera pose (camera-to-world rotation + optical centre in world).

    Returns:
        R_cw : (3, 3)  camera->world rotation; None if not available
        t_w  : (3,)    Aria centre in world; None if not available

    ┌── PLACEHOLDER: choose ONE of the three options below ──────────────────┐
    │                                                                        │
    │ Option A: COLMAP images.bin (Aria included in reconstruction):         │
    │   The aria RGB images are usually registered in COLMAP.                │
    │   Search for an image whose name matches  f"{aria_name}_rgb_{frame_id:05d}.jpg" │
    │   or the pattern used in your COLMAP images.bin.                       │
    │                                                                        │
    │ Option B: Aria MPS trajectory CSV:                                     │
    │   Path: sub_seq_path / "ego" / aria_name / "mps_slam_trajectory.csv"  │
    │   Columns: tracking_timestamp_us, tx_world_device, ty_world_device,   │
    │            tz_world_device, qx_world_device, qy_world_device,          │
    │            qz_world_device, qw_world_device, ...                       │
    │   Convert quaternion → rotation matrix, then align to COLMAP world     │
    │   frame using the aria-to-colmap transform from colmap_loader.py.      │
    │                                                                        │
    │ Option C: EgoHumans AriaCamera class:                                  │
    │   from egohumans.lib.datasets.aria_camera import AriaCamera            │
    │   cam = AriaCamera(sub_seq_path / "ego" / aria_name)                   │
    │   R_cw, t_w = cam.get_camera_extrinsics(frame_id)                      │
    └────────────────────────────────────────────────────────────────────────┘

    Implemented below: Option B first (dense per-frame calib files), with
    Option A (COLMAP SLERP) as fallback for aria cameras whose calib directory
    is absent.
    """
    # ── Option B: dense calib trajectory (601 frames, one per frame) ─────────
    R_cw, t_w = _load_aria_pose_from_calib(sub_seq_path, aria_name, frame_id)
    if R_cw is not None:
        logger.debug(f"[aria] {aria_name} frame {frame_id}: loaded from calib file.")
        return R_cw, t_w

    # ── Option A fallback: COLMAP registered frames + SLERP ──────────────────
    logger.debug(f"[aria] {aria_name} frame {frame_id}: calib not found, falling back to COLMAP SLERP.")
    images = colmap_data["images"]
    pattern = f"{aria_name}"

    def _stem_int(v: dict) -> int:
        try:
            return int(v["name"].replace("\\", "/").split("/")[-1].rsplit(".", 1)[0])
        except (ValueError, IndexError, KeyError):
            return -1

    # Collect and sort all COLMAP entries for this aria camera by frame number
    raw = [(v, _stem_int(v)) for v in images.values()
           if pattern in v.get("name", "") and _stem_int(v) >= 0]
    if not raw:
        logger.warning(f"[aria] No COLMAP entry found for {aria_name}.")
        return None, None
    raw.sort(key=lambda x: x[1])
    entries, frame_nums = zip(*raw)   # sorted lists

    # Find the two bracketing frames and interpolate
    if frame_id <= frame_nums[0]:
        R_wc = torch.tensor(entries[0]["R"], dtype=torch.float32)
        t_wc = torch.tensor(entries[0]["t"], dtype=torch.float32)
        logger.debug(f"[aria] {aria_name} frame {frame_id}: clamped to first COLMAP frame {frame_nums[0]}.")
    elif frame_id >= frame_nums[-1]:
        R_wc = torch.tensor(entries[-1]["R"], dtype=torch.float32)
        t_wc = torch.tensor(entries[-1]["t"], dtype=torch.float32)
        logger.debug(f"[aria] {aria_name} frame {frame_id}: clamped to last COLMAP frame {frame_nums[-1]}.")
    else:
        # Binary search for the first registered frame ≥ frame_id
        import bisect
        idx = bisect.bisect_left(frame_nums, frame_id)
        if frame_nums[idx] == frame_id:
            # Exact match; no interpolation needed
            R_wc = torch.tensor(entries[idx]["R"], dtype=torch.float32)
            t_wc = torch.tensor(entries[idx]["t"], dtype=torch.float32)
        else:
            # Interpolate between entries[idx-1] and entries[idx]
            f1, f2 = frame_nums[idx - 1], frame_nums[idx]
            e1, e2 = entries[idx - 1], entries[idx]
            alpha = (frame_id - f1) / (f2 - f1)   # ∈ (0, 1)
            R1 = torch.tensor(e1["R"], dtype=torch.float32)
            t1 = torch.tensor(e1["t"], dtype=torch.float32)
            R2 = torch.tensor(e2["R"], dtype=torch.float32)
            t2 = torch.tensor(e2["t"], dtype=torch.float32)
            t_wc = t1 + alpha * (t2 - t1)           # LERP translation
            R_wc = _slerp_rotation(R1, R2, alpha)   # SLERP rotation
            logger.debug(
                f"[aria] {aria_name} frame {frame_id}: "
                f"SLERP between COLMAP frames {f1} and {f2} (α={alpha:.3f})."
            )

    R_cw, t_w = colmap_extrinsics_to_world_pose(R_wc, t_wc)
    return R_cw, t_w


# ─────────────────────────────────────────────────────────────────────────────
# «DATA LOADING PLACEHOLDER» §3: TokenHMR track.py SMPL parameters
# ─────────────────────────────────────────────────────────────────────────────

def load_tokenhmr_smpl_params(
    sub_seq_path: Path,
    cam_name: str,
    frame_id: int,
    colmap_data: dict,
    smpl_model,
    device: torch.device,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    Load TokenHMR SMPL parameters from the PHALP track.py pkl and convert
    them to world-space axis-angle form.

    Returns:
        { 'track_0': {'global_orient':(3,), 'body_pose':(69,), 'betas':(10,), 'transl':(3,)},
          'track_1': {...}, ... }
        Empty dict if no file or no detections.

    ┌── PLACEHOLDER: adapt path and key names to your pkl schema ─────────────┐
    │                                                                          │
    │ PHALP pkl schema (from track.py output):                                │
    │   pkl = {frame_path: {track_id: {                                        │
    │       'pose_smpl': {'global_orient': (1,3,3), 'body_pose': (23,3,3)},   │
    │       'pred_cam':  (3,)  virtual camera translation                      │
    │       'betas':     (1,10) or (10,)                                       │
    │   }}}                                                                     │
    │                                                                          │
    │ The pkl is located at:                                                   │
    │   sub_seq_path / "tokenhmr_track" / cam_name / "results" /              │
    │   "demo_images.pkl"                                                      │
    └──────────────────────────────────────────────────────────────────────────┘
    """
    pkl_path = sub_seq_path / "tokenhmr_track" / cam_name / "results" / "demo_images.pkl"
    if not pkl_path.exists():
        logger.warning(f"[tokenhmr] Track pkl not found: {pkl_path}")
        return {}

    track_pkl = joblib.load(pkl_path)

    # Keys are full image paths; find the one whose stem matches frame_id
    frame_key = None
    for k in track_pkl.keys():
        try:
            if int(Path(k).stem) == frame_id:
                frame_key = k
                break
        except ValueError:
            continue

    if frame_key is None or not track_pkl[frame_key]:
        return {}

    # ── Camera extrinsics for this camera ──────────────────────────────────
    # «DATA LOADING PLACEHOLDER»: adjust the image name pattern to match
    # what is stored in your COLMAP images.bin
    cam_images = [v for v in colmap_data["images"].values() if cam_name in v.get("name", "")]
    if not cam_images:
        logger.warning(f"[tokenhmr] Camera '{cam_name}' not found in COLMAP.")
        return {}

    cam_entry  = cam_images[0]
    R_wc = torch.tensor(cam_entry["R"], dtype=torch.float32)   # world→cam
    t_wc = torch.tensor(cam_entry["t"], dtype=torch.float32)

    cam_data   = colmap_data["cameras"][cam_entry["camera_id"]]
    fx_colmap  = float(cam_data["params"][0])
    img_w      = int(cam_data["width"])
    img_h      = int(cam_data["height"])
    img_max_dim = max(img_w, img_h)

    from smplify_multiview.camera import matrix_to_axis_angle, rotation_matrices_to_axis_angles

    result = {}
    frame_data = track_pkl[frame_key]

    # Actual schema: frame_data is a flat dict with parallel lists per person.
    # frame_data['smpl'][i]        = {'global_orient':(1,3,3), 'body_pose':(23,3,3), 'betas':(10,)}
    # frame_data['camera'][i]      = (3,) virtual camera translation [tx, ty, tz_virt]
    # frame_data['tracked_ids'][i] = int track ID
    smpl_list   = frame_data.get("smpl", [])
    camera_list = frame_data.get("camera", [])
    tid_list    = frame_data.get("tracked_ids", list(range(len(smpl_list))))

    for i, (pose_smpl, cam_t_arr, tid) in enumerate(zip(smpl_list, camera_list, tid_list)):
        # global_orient: (1,3,3) rotation matrix → (3,) axis-angle
        go_mat = torch.tensor(
            np.array(pose_smpl["global_orient"]), dtype=torch.float32,
        ).reshape(3, 3)

        # body_pose: (23,3,3) → (69,) axis-angle
        bp_mat = torch.tensor(
            np.array(pose_smpl["body_pose"]), dtype=torch.float32,
        ).reshape(23, 3, 3)

        go_aa = matrix_to_axis_angle(go_mat)              # (3,)
        bp_aa = rotation_matrices_to_axis_angles(bp_mat).reshape(69)  # (69,)

        betas = torch.tensor(
            np.array(pose_smpl["betas"]), dtype=torch.float32,
        ).reshape(10)

        cam_t_virt = torch.tensor(
            np.array(cam_t_arr), dtype=torch.float32,
        ).reshape(3)

        world_params = cam_params_to_world(
            global_orient_cam     = go_aa,
            body_pose             = bp_aa,
            betas                 = betas,
            cam_t_virt            = cam_t_virt,
            R_wc                  = R_wc,
            t_wc                  = t_wc,
            fx_colmap             = fx_colmap,
            img_max_dim           = img_max_dim,
            smpl_model            = smpl_model,
            device                = device,
            global_orient_mat_cam = go_mat,  # bypass near-π axis-angle roundtrip
        )
        result[f"track_{tid}"] = world_params

    return result


# ─────────────────────────────────────────────────────────────────────────────
# «DATA LOADING PLACEHOLDER» §4: Per-view cameras + 2D keypoints
# ─────────────────────────────────────────────────────────────────────────────

def _colmap_camera_to_K(cam_data: dict) -> Optional[torch.Tensor]:
    """
    Build a (3,3) pinhole K matrix from a COLMAP camera dict.

    Supports SIMPLE_PINHOLE (f,cx,cy), PINHOLE (fx,fy,cx,cy),
    SIMPLE_RADIAL (f,cx,cy,k), RADIAL (f,cx,cy,k1,k2),
    OPENCV / FULL_OPENCV (fx,fy,cx,cy,...).
    Distortion coefficients are ignored; valid for body keypoints away from edges.
    """
    model  = cam_data.get("model", "")
    params = cam_data.get("params", np.array([]))

    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        if len(params) < 3:
            return None
        fx = fy = float(params[0])
        cx = float(params[1])
        cy = float(params[2])
    elif model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
        if len(params) < 4:
            return None
        fx = float(params[0])
        fy = float(params[1])
        cx = float(params[2])
        cy = float(params[3])
    else:
        logger.warning(f"[cameras] Unknown COLMAP camera model '{model}'. Skipping.")
        return None

    K = torch.tensor([[fx, 0., cx],
                       [0., fy, cy],
                       [0.,  0., 1.]], dtype=torch.float32)
    return K


def load_cameras_and_keypoints(
    sub_seq_path: Path,
    aria_cam_names: List[str],    # ego cameras to use for fisheye 2D loss
    exo_cam_name: str,            # primary exo cam (pinhole, where TokenHMR ran)
    frame_id: int,
    target_person: str,           # e.g. "aria01": the person being optimised
    colmap_data: dict,            # needed for exo cam intrinsics + extrinsics
    camera_mode: str = "all",     # 'all' | 'exo_only' | 'ego_only'
) -> List[Dict]:
    """
    Load camera intrinsics, extrinsics, and 2D keypoints for all available views.

    Returns one dict per camera that has the target_person visible:
        For the exo cam  (camera_type='pinhole'):
            K            : (3, 3) float32  intrinsic matrix (from COLMAP)
            R            : (3, 3) float32  world→cam rotation (from COLMAP)
            t            : (3,)   float32  world→cam translation (from COLMAP)
            kp2d         : (17, 2) float32  COCO-17 keypoints; NaN if invisible
            kp_conf      : (17,)   float32  confidence ∈ [0, 1]
            camera_type  : 'pinhole'
            name         : str
        For each aria cam (camera_type='fisheye'):
            fisheye_params : (15,) float32  radtanthinprsim intrinsics
            R, t, kp2d, kp_conf, camera_type='fisheye', name
    """
    cam_list = []

    # ── Exo camera (pinhole) ───────────────────────────────────────────────
    if camera_mode == "ego_only":
        logger.debug(f"[cameras] camera_mode=ego_only. Skipping exo cam {exo_cam_name}.")
        exo_images = []
    else:
        exo_images = [v for v in colmap_data["images"].values()
                      if exo_cam_name in v.get("name", "")]
    if exo_images:
        entry     = exo_images[0]
        cam_props = colmap_data["cameras"][entry["camera_id"]]
        K = _colmap_camera_to_K(cam_props)

        if K is not None:
            people = load_poses2d(sub_seq_path, exo_cam_name, frame_id)
            matched = next((p for p in people if p.get("human_name") == target_person), None)

            if matched is not None:
                kp = np.array(matched["keypoints"], dtype=np.float32)   # (133, 3)
                kp2d_np    = kp[:17, :2].copy()
                kp_conf_np = kp[:17,  2].copy()
                kp2d_np[kp_conf_np <= 0.0] = np.nan

                cam_list.append({
                    "camera_type": "pinhole",
                    "K":           K,
                    "R":           torch.tensor(np.array(entry["R"]), dtype=torch.float32),
                    "t":           torch.tensor(np.array(entry["t"]), dtype=torch.float32),
                    "kp2d":        torch.tensor(kp2d_np),
                    "kp_conf":     torch.tensor(kp_conf_np),
                    "name":        exo_cam_name,
                    "width":       int(cam_props["width"]),
                    "height":      int(cam_props["height"]),
                })
                logger.debug(
                    f"[cameras] {exo_cam_name} frame {frame_id}: exo cam added "
                    f"({(kp_conf_np > 0).sum()} visible kps for '{target_person}')."
                )
            else:
                logger.debug(
                    f"[cameras] {exo_cam_name} frame {frame_id}: "
                    f"'{target_person}' not detected in exo cam. Skipping."
                )
    else:
        logger.debug(f"[cameras] {exo_cam_name}: not found in COLMAP images.")

    # ── Aria cameras (fisheye) ─────────────────────────────────────────────
    if camera_mode == "exo_only":
        logger.debug("[cameras] camera_mode=exo_only. Skipping all aria cameras.")
        return cam_list

    for cam_name in aria_cam_names:
        if cam_name == target_person:
            logger.debug(f"[cameras] Skipping {cam_name} (same as target_person).")
            continue

        R_wc, t_wc, fisheye_params, _t_w = _load_aria_calib_for_frame(
            sub_seq_path, cam_name, frame_id,
        )
        if R_wc is None:
            logger.debug(f"[cameras] {cam_name} frame {frame_id}: no calib. Skipping.")
            continue

        people = load_poses2d(sub_seq_path, cam_name, frame_id)
        matched = next((p for p in people if p.get("human_name") == target_person), None)

        if matched is None:
            logger.debug(
                f"[cameras] {cam_name} frame {frame_id}: "
                f"'{target_person}' not detected. Skipping."
            )
            continue

        kp = np.array(matched["keypoints"], dtype=np.float32)   # (133, 3)
        kp2d_np    = kp[:17, :2].copy()
        kp_conf_np = kp[:17,  2].copy()
        kp2d_np[kp_conf_np <= 0.0] = np.nan

        logger.debug(
            f"[cameras] {cam_name} frame {frame_id}: "
            f"matched '{target_person}' with {(kp_conf_np > 0).sum()} visible kps."
        )

        cam_list.append({
            "camera_type":   "fisheye",
            "fisheye_params": fisheye_params,
            "R":              R_wc,
            "t":              t_wc,
            "kp2d":           torch.tensor(kp2d_np),
            "kp_conf":        torch.tensor(kp_conf_np),
            "name":           cam_name,
            "width":          _ARIA_RGB_W,
            "height":         _ARIA_RGB_W,
        })

    return cam_list


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame pipeline
# ─────────────────────────────────────────────────────────────────────────────

def refine_frame(
    sub_seq_path: Path,
    frame_id: int,
    cam_name: str,
    aria_name: str,
    view_cams: List[str],
    colmap_data: dict,
    smpl_model,
    config: OptimConfig,
    device: torch.device,
    stable_mapping: Optional[Dict[str, Optional[str]]] = None,
    method_name: str = "perframe",
    correct_orientation: bool = False,
    enforce_upright: bool = True,
    no_snap: bool = False,
    optimize_from_scratch: bool = False,
    camera_mode: str = "all",
) -> Tuple[Dict[str, Dict], Dict[str, Dict], Dict]:
    """
    Run the full two-step refinement for every tracked person in one frame.

    stable_mapping: pre-built sequence-level {track_key → person_name} from
        build_sequence_track_mapping() or build_trajectory_track_mapping().
        When provided, overrides per-frame greedy matching to keep assignments
        consistent across the entire sub-sequence.

    Returns:
        snapped_results: params after head-rig snap only (pre-optimizer)
        refined_results: params after snap + multi-view SMPLify
        matching_info:   {track_to_person, pred_positions, aria_positions}
                           for visualisation; empty dict if no detections
    """
    logger.info(f"[frame {frame_id:05d}] Loading TokenHMR SMPL params ...")

    init_params_all = load_tokenhmr_smpl_params(
        sub_seq_path, cam_name, frame_id, colmap_data, smpl_model, device,
    )
    if not init_params_all:
        logger.warning(f"[frame {frame_id:05d}] No TokenHMR detections. Skipping.")
        return {}, {}, {}

    # ── Log all track pelvis positions for this frame ─────────────────────
    logger.info(
        f"[frame {frame_id:05d}] Tracks detected: {list(init_params_all.keys())}"
    )
    for tk, params in init_params_all.items():
        p = params["transl"].detach().cpu().numpy()
        logger.info(
            f"[frame {frame_id:05d}] [diag] {tk} pelvis: "
            f"[{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]"
        )

    # ── Log GT pelvis positions for cross-reference ───────────────────────
    from smplify_multiview.match import get_gt_pelvis as _get_gt_pelvis
    _gt_pos = _get_gt_pelvis(sub_seq_path, frame_id)
    for pname, gp in sorted(_gt_pos.items()):
        logger.info(
            f"[frame {frame_id:05d}] [diag] GT {pname}: "
            f"[{gp[0]:.3f}, {gp[1]:.3f}, {gp[2]:.3f}]"
        )

    _MAX_STABLE_DIST = 2.0  # metres: stable-mapping assignment invalidated if pelvis farther than this

    if stable_mapping is not None:
        # Start with stable mapping, then validate each assignment against current
        # per-frame GT positions.  This handles mid-sequence track-ID swaps and
        # frozen (dead) tracklets; both cause the pelvis to drift far from the
        # GT person the stable mapping claims it should be.
        track_to_person = {k: stable_mapping.get(k) for k in init_params_all}
        logger.info(f"[frame {frame_id:05d}] Stable mapping (raw): {track_to_person}")

        _gt_for_validation = _gt_pos  # already loaded above
        _invalidated: set = set()
        _already_assigned: set = set()

        for tk in sorted(track_to_person.keys()):
            assigned = track_to_person[tk]
            if assigned is None or assigned not in _gt_for_validation:
                _invalidated.add(tk)
                continue
            track_pelvis = init_params_all[tk]["transl"].detach().cpu().numpy()
            gt_pelvis    = _gt_for_validation[assigned]
            dist = float(np.linalg.norm(track_pelvis - gt_pelvis))
            if dist > _MAX_STABLE_DIST:
                logger.warning(
                    f"[frame {frame_id:05d}] Stable mapping {tk}→{assigned} "
                    f"invalidated: pelvis dist={dist:.2f}m > {_MAX_STABLE_DIST}m "
                    "(ID swap or frozen track; falling back to per-frame matching)."
                )
                track_to_person[tk] = None
                _invalidated.add(tk)
            else:
                _already_assigned.add(assigned)

        # Re-match any invalidated tracks via per-frame greedy matching,
        # excluding persons already claimed by validated stable assignments.
        if _invalidated:
            fallback_positions = {
                k: init_params_all[k]["transl"].detach().cpu().numpy()
                for k in _invalidated
            }
            fallback_map = match_tracks_to_persons(
                fallback_positions, sub_seq_path, frame_id,
                excluded_persons=_already_assigned,
            )
            for tk, person in fallback_map.items():
                track_to_person[tk] = person
                if person is not None:
                    logger.info(
                        f"[frame {frame_id:05d}] Fallback match: {tk} → {person}"
                    )
    else:
        # Fall back to per-frame greedy matching (may flip between frames).
        pred_positions = {
            k: v["transl"].detach().cpu().numpy()
            for k, v in init_params_all.items()
        }
        track_to_person = match_tracks_to_persons(pred_positions, sub_seq_path, frame_id)
        logger.info(f"[frame {frame_id:05d}] Per-frame mapping: {track_to_person}")

    # ── Enforce strict one-to-one: no two tracks may share the same Aria ──
    # This guards against stale stable-mappings, per-frame tie-breaking edge
    # cases, or duplicate tracks introduced by PHALP (see Issue #2/#3).
    # Process tracks in sorted order so the lexicographically smallest (most
    # stable) ID wins when a collision occurs.
    _aria_used: set = set()
    for tk in sorted(track_to_person.keys()):
        p = track_to_person[tk]
        if p is not None:
            if p in _aria_used:
                logger.warning(
                    f"[frame {frame_id:05d}] One-to-one violation: {tk} → {p} "
                    "already assigned to another track. Clearing this assignment."
                )
                track_to_person[tk] = None
            else:
                _aria_used.add(p)

    logger.info(
        f"[frame {frame_id:05d}] Final mapping (post one-to-one): {track_to_person}"
    )

    snapped_results   = {}
    refined_results   = {}
    pre_snap_results  = {}   # raw TokenHMR params keyed by person name (before snap)

    for person_key, smpl_params in init_params_all.items():
        matched_person = track_to_person.get(person_key)
        logger.info(
            f"[frame {frame_id:05d}] Processing {person_key} "
            f"(matched to {matched_person}) ..."
        )

        # ── Objective 1: Head-rig snapping ─────────────────────────────────
        if no_snap:
            logger.info(
                f"[frame {frame_id:05d}] {person_key}: --no_snap set; "
                "skipping head-rig snap."
            )
        else:
            # Snap to the Aria camera of THIS person, not a shared aria_name.
            if matched_person is not None:
                aria_R_cw, aria_t_world = load_aria_pose_for_frame(
                    sub_seq_path, matched_person, frame_id, colmap_data,
                )
            else:
                aria_R_cw, aria_t_world = None, None

            if aria_R_cw is not None and aria_t_world is not None:
                logger.info(
                    f"[frame {frame_id:05d}] {person_key} → snapping to "
                    f"{matched_person}, aria_t={[round(x,3) for x in aria_t_world.tolist()]}"
                )
                smpl_params = snap_to_aria(
                    smpl_params         = smpl_params,
                    aria_R_cw           = aria_R_cw,
                    aria_t_world        = aria_t_world,
                    smpl_model          = smpl_model,
                    head_to_aria_offset = torch.zeros(3),
                    correct_orientation = correct_orientation,
                    enforce_upright     = enforce_upright,
                    device              = device,
                )
                logger.info(
                    f"[frame {frame_id:05d}] {person_key}: snapped to "
                    f"{matched_person} aria pose."
                )
            else:
                logger.info(
                    f"[frame {frame_id:05d}] {person_key}: Aria pose unavailable; "
                    "skipping snap."
                )

        # ── From-scratch baseline: reset body pose to T-pose ───────────────
        # w_tokenhmr is already forced to 0.0 in main() when this flag is set.
        if optimize_from_scratch:
            smpl_params = {**smpl_params, "body_pose": torch.zeros(69)}
            logger.info(
                f"[frame {frame_id:05d}] {person_key}: --optimize_from_scratch; "
                "body_pose reset to T-pose."
            )

        # Key output by the matched aria person name so the saved files use
        # stable identities (aria01, aria02, …) rather than track IDs (track_4)
        # which can swap mid-sequence. Falls back to person_key if unmatched.
        output_key = matched_person if matched_person is not None else person_key

        # ── Load poses3d for MPJPE evaluation (not used as optimisation target) ──
        gt_data = load_poses3d(sub_seq_path, frame_id)
        kp3d_np = gt_data.get(output_key) if gt_data else None
        has_gt  = kp3d_np is not None

        if has_gt:
            kp3d_gt   = torch.from_numpy(kp3d_np[:, :3].astype(np.float32))  # (17, 3)
            kp3d_conf = torch.from_numpy(kp3d_np[:, 3].astype(np.float32))   # (17,)

        # ── MPJPE: raw TokenHMR ────────────────────────────────────────────
        if has_gt:
            mpjpe_init = compute_mpjpe(
                init_params_all[person_key], kp3d_gt, kp3d_conf, smpl_model, device,
            )

        snapped_results[output_key]  = smpl_params
        pre_snap_results[output_key] = init_params_all[person_key]

        # ── MPJPE: after snap ──────────────────────────────────────────────
        if has_gt:
            mpjpe_snap = compute_mpjpe(smpl_params, kp3d_gt, kp3d_conf, smpl_model, device)
            logger.info(
                f"[frame {frame_id:05d}] {output_key} MPJPE "
                f"raw={mpjpe_init:.1f}mm  snap={mpjpe_snap:.1f}mm"
            )

        # ── Load cameras: one exo (pinhole) + available aria (fisheye) ────
        cameras = load_cameras_and_keypoints(
            sub_seq_path  = sub_seq_path,
            aria_cam_names = view_cams,
            exo_cam_name  = cam_name,
            frame_id      = frame_id,
            target_person = output_key,
            colmap_data   = colmap_data,
            camera_mode   = camera_mode,
        )
        logger.info(
            f"[frame {frame_id:05d}] {output_key}: "
            f"{len(cameras)} camera(s) available for optimisation "
            f"({', '.join(c['name'] for c in cameras)})."
        )
        if not cameras:
            logger.warning(
                f"[frame {frame_id:05d}] {output_key}: No camera data. Skipping optimisation."
            )
            continue

        # ── Objective 2: multi-view 2D SMPLify ────────────────────────────
        refined = run_smplify(
            smpl_params_init = smpl_params,
            cameras          = cameras,
            smpl_model       = smpl_model,
            config           = config,
            device           = device,
        )

        # ── MPJPE: after optimization ──────────────────────────────────────
        if has_gt:
            mpjpe_opt = compute_mpjpe(refined, kp3d_gt, kp3d_conf, smpl_model, device)
            logger.info(
                f"[frame {frame_id:05d}] {output_key} MPJPE "
                f"raw={mpjpe_init:.1f}mm  snap={mpjpe_snap:.1f}mm  opt={mpjpe_opt:.1f}mm"
            )

        refined_results[output_key] = refined

        for stage_name, losses in refined["loss_history"].items():
            if stage_name.endswith("_components"):
                continue
            if losses:
                logger.info(
                    f"[frame {frame_id:05d}] {person_key} | "
                    f"{stage_name}: {losses[0]:.5f} → {losses[-1]:.5f}"
                )

    # ── Build matching info for visualisation ─────────────────────────────
    pred_positions_vis: Dict[str, np.ndarray] = {
        tk: v["transl"].detach().cpu().numpy()
        for tk, v in init_params_all.items()
    }
    aria_positions_vis: Dict[str, np.ndarray] = {}
    for person in set(track_to_person.values()):
        if person is None:
            continue
        _, t_w_vis = _load_aria_pose_from_calib(sub_seq_path, person, frame_id)
        if t_w_vis is not None:
            aria_positions_vis[person] = t_w_vis.numpy()

    matching_info: Dict = {
        "track_to_person": track_to_person,
        "pred_positions":  pred_positions_vis,
        "aria_positions":  aria_positions_vis,
    }

    return snapped_results, refined_results, pre_snap_results, matching_info


# ─────────────────────────────────────────────────────────────────────────────
# Save output in project .npy format  (matches smpl_tokenhmr_loader.py)
# ─────────────────────────────────────────────────────────────────────────────

def _save_vertices_npy(
    results: Dict[str, Dict],
    out_dir: Path,
    frame_id: int,
    smpl_model,
    device: torch.device,
    save_params: bool = False,
) -> None:
    """
    Save vertices to <out_dir>/{frame_id:05d}.npy.
    Format: { person_key: {'vertices': (6890,3) float32} }
    Optionally also saves full SMPL params to <out_dir>/params/{frame_id:05d}.npy.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    vertices_dict = {}
    params_dict   = {}

    for person_key, params in results.items():
        verts = params_to_vertices(params, smpl_model, device).numpy()
        vertices_dict[person_key] = {"vertices": verts}
        if save_params:
            params_dict[person_key] = {
                k: v.numpy() if isinstance(v, torch.Tensor) else v
                for k, v in params.items()
            }

    np.save(out_dir / f"{frame_id:05d}.npy", np.array(vertices_dict, dtype=object))

    if save_params and params_dict:
        (out_dir / "params").mkdir(exist_ok=True)
        np.save(out_dir / "params" / f"{frame_id:05d}.npy",
                np.array(params_dict, dtype=object))

    logger.info(f"[save] Frame {frame_id:05d}: {list(results.keys())} → {out_dir / f'{frame_id:05d}.npy'}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-view SMPLify refinement pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--sub_seq_path", required=True,
                   help="EgoHumans sub-sequence root  (e.g. .../001_tagging)")
    p.add_argument("--cam", default="cam01",
                   help="Primary camera used for TokenHMR inference")
    p.add_argument("--aria_name", default="aria01",
                   help="Aria wearer to refine  (e.g. aria01)")
    p.add_argument("--view_cams", nargs="+",
                   default=["aria01", "aria02", "aria03", "aria04"],
                   help="Ego (aria) camera views to use for multi-view loss")
    p.add_argument("--frames", nargs=2, type=int, default=None, metavar=("START", "END"),
                   help="Frame range [START, END] inclusive; default: all frames")
    p.add_argument("--smpl_dir",
                   help="SMPL model directory (contains smpl/SMPL_NEUTRAL.pkl). "
                        "Default: auto-detect via visualization/config.py")
    p.add_argument("--out_dir", default=None,
                   help="Output directory. Default: <sub_seq_path>/processed_data/smpl_refined")
    p.add_argument("--prior_type", choices=["l2", "gmm"], default="l2",
                   help="Pose prior type")
    p.add_argument("--prior_path", default=None,
                   help="Path to gmm_08.pkl (only needed for --prior_type gmm)")
    p.add_argument("--w_kp",      type=float, default=1.0,   help="2-D keypoint reprojection loss weight")
    p.add_argument("--w_tokenhmr",type=float, default=10.0,  help="TokenHMR prior weight")
    p.add_argument("--n_iters", type=int, default=None,
                   help="Override per-stage iteration cap for all stages (default: 30/30/50/30). "
                        "Useful for quick tests (e.g. --n_iters 10) or thorough runs (--n_iters 100).")
    p.add_argument("--tolerance", type=float, default=1e-4,
                   help="Early-stop tolerance: exit a stage when relative loss change < this value.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--matching_method",
                   choices=["perframe", "stable", "trajectory"],
                   default="stable",
                   help="Track→person matching strategy: "
                        "'perframe' = greedy nearest-neighbour each frame (may flip); "
                        "'stable'   = majority-vote across all frames (sequence-consistent); "
                        "'trajectory' = velocity-correlation with Aria head trajectories "
                        "(handles ID swaps, only uses arias with calib files). "
                        "Mapping is cached in processed_data/track_mapping/ and reloaded "
                        "on subsequent runs. Delete the JSON to force recomputation.")
    p.add_argument("--vis_matching", action="store_true",
                   help="Save per-frame matching visualisation JPEGs to "
                        "processed_data/match_vis/<method>/<cam>/<frame>.jpg")
    p.add_argument("--max_match_dist", type=float, default=2.5,
                   help="Max 3D pelvis distance (m) for track→person matching.")
    p.add_argument("--correct_orientation", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Rotate global_orient so spine-up aligns with world Z (default: off)")
    p.add_argument("--enforce_upright", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Centroid-preserving 180° flip if mesh is upside-down (default: on)")
    p.add_argument("--verbose", action="store_true", help="DEBUG level logging")

    # ── Academic Ablation & Hyperparameter Tuning ─────────────────────────
    abl = p.add_argument_group("Academic Ablation & Hyperparameter Tuning")

    # Initialization & prior baselines
    abl.add_argument("--no_snap", action="store_true",
                     help="Skip the head-rig snap (Step 1). Pass raw cam-to-world "
                          "TokenHMR params directly to the optimizer.")
    abl.add_argument("--optimize_from_scratch", action="store_true",
                     help="After snapping, zero body_pose to a mean T-pose. "
                          "Forces --w_tokenhmr to 0.0.")

    # Camera configuration ablations
    abl.add_argument("--camera_mode", type=str, default="all",
                     choices=["all", "exo_only", "ego_only"],
                     help="Filter which cameras contribute to the 2D keypoint loss. "
                          "'exo_only' keeps only the pinhole exo camera; "
                          "'ego_only' keeps only the fisheye Aria cameras.")

    # Loss / robust kernel ablations
    abl.add_argument("--loss_kernel", type=str, default="geman_mcclure",
                     choices=["geman_mcclure", "l2"],
                     help="Kernel applied to 2D reprojection residuals.")
    abl.add_argument("--w_angle", type=float, default=1.0,
                     help="Weight for hinge joint angle limits.")

    # L-BFGS hyperparameters
    abl.add_argument("--lbfgs_line_search", type=str, default="strong_wolfe",
                     choices=["strong_wolfe", "None"],
                     help="L-BFGS line search function. 'None' disables it.")
    abl.add_argument("--tolerance_grad", type=float, default=1e-7,
                     help="L-BFGS termination tolerance on gradient norm.")
    abl.add_argument("--tolerance_change", type=float, default=1e-9,
                     help="L-BFGS termination tolerance on function/parameter change.")

    # ── Gradient stability / anti-divergence ──────────────────────────────
    stab = p.add_argument_group("Gradient stability")
    stab.add_argument("--grad_clip_norm", type=float, default=1.0,
                      help="Clip gradient L2 norm to this value. 0 = disabled.")
    stab.add_argument("--grad_clip_value", type=float, default=None,
                      help="Per-element gradient clamp ±v. None = disabled.")
    stab.add_argument("--w_transl_anchor", type=float, default=0.1,
                      help="Weight of soft anchor loss on translation "
                           "(prevents body floating far from scene). 0 = off.")
    stab.add_argument("--no_restore_best", action="store_true",
                      help="Disable best-params restoration at end of each stage.")
    stab.add_argument("--log_grad_norm", action="store_true",
                      help="Log gradient norm after each backward (debug).")
    stab.add_argument("--n_stages", type=int, default=None,
                      help="Only run the first N optimizer stages "
                           "(1=translate only, 2=+rigid, 3=+body_pose, 4=full). "
                           "None = run all 4 stages.")

    # ── Frame selection ───────────────────────────────────────────────────
    p.add_argument("--frame_list", nargs="+", type=int, default=None,
                   metavar="FRAME_ID",
                   help="Explicit list of frame IDs to process (overrides --frames).")

    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    sub_seq_path = Path(args.sub_seq_path)
    out_dir = Path(args.out_dir) if args.out_dir else \
              sub_seq_path / "processed_data" / "smpl_refined"
    device  = torch.device(args.device)

    # ── Auto-detect SMPL model dir ────────────────────────────────────────
    if args.smpl_dir:
        smpl_dir = args.smpl_dir
    else:
        # Use config.py detection (works on both local machine and cluster)
        sys.path.insert(0, str(_REPO_ROOT / "visualization"))
        from config import SMPL_BODY_MODELS
        smpl_dir = SMPL_BODY_MODELS

    logger.info(f"SMPL model dir: {smpl_dir}")

    # ── Load SMPL model ───────────────────────────────────────────────────
    smpl_model = load_smpl_model(smpl_dir)

    # ── Load COLMAP once (shared across all frames) ───────────────────────
    colmap_dir = _find_colmap_dir(sub_seq_path)
    logger.info(f"Loading COLMAP from {colmap_dir} ...")
    colmap_data = load_colmap(colmap_dir)
    n_cams = len(colmap_data["cameras"])
    n_imgs = len(colmap_data["images"])
    logger.info(f"COLMAP: {n_cams} cameras, {n_imgs} images registered.")

    # ── Discover available frames ─────────────────────────────────────────
    all_frames = _discover_frames(sub_seq_path, args.cam)
    if getattr(args, "frame_list", None):
        # Explicit list overrides range filter
        frame_set  = set(args.frame_list)
        all_frames = [f for f in all_frames if f in frame_set]
    elif args.frames:
        all_frames = [f for f in all_frames if args.frames[0] <= f <= args.frames[1]]
    logger.info(f"Processing {len(all_frames)} frames: {all_frames[:5]}{'...' if len(all_frames) > 5 else ''}")

    # ── Discover aria cameras with calib files (needed for trajectory method) ──
    aria_names_with_calib = _discover_aria_names(sub_seq_path)
    logger.info(f"[match] Aria cameras with calib files: {aria_names_with_calib}")

    # ── Build / load sequence-level matching ─────────────────────────────
    method_name = args.matching_method
    stable_mapping: Optional[Dict[str, Optional[str]]] = None

    if method_name in ("stable", "trajectory"):
        saved = load_stable_mapping(sub_seq_path, args.cam, method=method_name)
        if saved is not None:
            logger.info(f"[match] Loaded saved {method_name} mapping from disk.")
            stable_mapping = saved
        else:
            logger.info(f"[match] Computing {method_name} mapping over all frames ...")
            cam_images = [
                v for v in colmap_data["images"].values()
                if args.cam in v.get("name", "")
            ]
            if cam_images:
                entry      = cam_images[0]
                R_wc_m     = np.array(entry["R"], dtype=np.float64)
                t_wc_m     = np.array(entry["t"], dtype=np.float64)
                cam_props  = colmap_data["cameras"][entry["camera_id"]]
                fx_colmap  = float(cam_props["params"][0])
                img_max_dim = max(int(cam_props["width"]), int(cam_props["height"]))

                if method_name == "stable":
                    stable_mapping, _ = build_sequence_track_mapping(
                        sub_seq_path = sub_seq_path,
                        cam_name     = args.cam,
                        frames       = all_frames,
                        cam_R_wc     = R_wc_m,
                        cam_t_wc     = t_wc_m,
                        fx_colmap    = fx_colmap,
                        img_max_dim  = img_max_dim,
                        max_dist     = args.max_match_dist,
                    )
                else:  # trajectory
                    aria_trajs = _load_aria_trajectories(
                        sub_seq_path, aria_names_with_calib, all_frames,
                    )
                    stable_mapping, _ = build_trajectory_track_mapping(
                        sub_seq_path      = sub_seq_path,
                        cam_name          = args.cam,
                        frames            = all_frames,
                        cam_R_wc          = R_wc_m,
                        cam_t_wc          = t_wc_m,
                        fx_colmap         = fx_colmap,
                        img_max_dim       = img_max_dim,
                        aria_trajectories = aria_trajs,
                        max_mean_dist     = args.max_match_dist,
                    )

                save_stable_mapping(stable_mapping, sub_seq_path, args.cam, method=method_name)
                logger.info(f"[match] Saved {method_name} mapping.")
            else:
                logger.warning(
                    f"[match] Camera '{args.cam}' not in COLMAP; "
                    f"skipping {method_name} matching."
                )

    # ── Build optimisation config ─────────────────────────────────────────
    w_tokenhmr = args.w_tokenhmr
    if args.optimize_from_scratch:
        w_tokenhmr = 0.0
        logger.info("[config] --optimize_from_scratch: forcing w_tokenhmr=0.0")

    lbfgs_line_search = None if args.lbfgs_line_search == "None" else args.lbfgs_line_search

    grad_clip_norm = (
        None if (not getattr(args, "grad_clip_norm", 1.0) or args.grad_clip_norm == 0)
        else args.grad_clip_norm
    )

    config = OptimConfig(
        w_kp2d            = args.w_kp,
        w_tokenhmr        = w_tokenhmr,
        w_angle_limit     = args.w_angle,
        prior_type        = args.prior_type,
        prior_path        = args.prior_path,
        tolerance         = args.tolerance,
        loss_kernel       = args.loss_kernel,
        lbfgs_line_search = lbfgs_line_search,
        tolerance_grad    = args.tolerance_grad,
        tolerance_change  = args.tolerance_change,
        grad_clip_norm    = grad_clip_norm,
        grad_clip_value   = getattr(args, "grad_clip_value", None),
        w_transl_anchor   = getattr(args, "w_transl_anchor", 0.1),
        restore_best      = not getattr(args, "no_restore_best", False),
        log_grad_norm     = getattr(args, "log_grad_norm", False),
    )
    if args.n_iters is not None:
        for stage in config.stages:
            stage.n_iters = args.n_iters
        logger.info(f"[config] All stages capped at {args.n_iters} iterations.")
    if getattr(args, "n_stages", None) is not None:
        config.stages = config.stages[:args.n_stages]
        logger.info(f"[config] Running only {args.n_stages} stage(s): {[s.name for s in config.stages]}")

    snap_dir       = sub_seq_path / "processed_data" / "smpl_snapped"
    pre_snap_dir   = sub_seq_path / "processed_data" / "smpl_tokenhmr_matched"
    refined_dir    = out_dir
    vis_out_dir = sub_seq_path / "processed_data" / "match_vis"
    pkl_cache_vis: dict = {}   # shared across frames; loaded once per sub-sequence

    # ── Frame loop ────────────────────────────────────────────────────────
    for frame_id in all_frames:
        try:
            snapped, refined, pre_snap, matching_info = refine_frame(
                sub_seq_path        = sub_seq_path,
                frame_id            = frame_id,
                cam_name            = args.cam,
                aria_name           = args.aria_name,
                view_cams           = args.view_cams,
                colmap_data         = colmap_data,
                smpl_model          = smpl_model,
                config              = config,
                device              = device,
                stable_mapping      = stable_mapping,
                method_name         = method_name,
                correct_orientation = args.correct_orientation,
                enforce_upright     = args.enforce_upright,
                no_snap             = args.no_snap,
                optimize_from_scratch = args.optimize_from_scratch,
                camera_mode         = args.camera_mode,
            )
            if pre_snap:
                _save_vertices_npy(pre_snap, pre_snap_dir, frame_id, smpl_model, device)
            if snapped:
                _save_vertices_npy(snapped, snap_dir, frame_id, smpl_model, device)
            if refined:
                _save_vertices_npy(refined, refined_dir, frame_id, smpl_model, device,
                                   save_params=True)
            if args.vis_matching and matching_info:
                render_matching_frame(
                    sub_seq_path    = sub_seq_path,
                    cam_name        = args.cam,
                    frame_id        = frame_id,
                    track_to_person = matching_info["track_to_person"],
                    stable_mapping  = stable_mapping or {},
                    pred_positions  = matching_info["pred_positions"],
                    aria_positions  = matching_info["aria_positions"],
                    colmap_data     = colmap_data,
                    out_dir         = vis_out_dir,
                    method_name     = method_name,
                    pkl_cache       = pkl_cache_vis,
                )
        except Exception as exc:
            logger.exception(f"[frame {frame_id:05d}] Failed: {exc}")
            continue

    logger.info(
        f"Done. Snapped → {snap_dir}  |  Refined → {refined_dir}"
        + (f"  |  Vis → {vis_out_dir}/{method_name}/{args.cam}/" if args.vis_matching else "")
    )


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _find_colmap_dir(sub_seq_path: Path) -> Path:
    for candidate in [sub_seq_path / "colmap" / "workplace", sub_seq_path / "colmap"]:
        if (candidate / "cameras.txt").exists() or (candidate / "cameras.bin").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP model found under {sub_seq_path}/colmap/")


def _discover_aria_names(sub_seq_path: Path) -> List[str]:
    """Return sorted list of aria names that have at least one calib .txt file."""
    ego_dir = sub_seq_path / "ego"
    if not ego_dir.exists():
        return []
    result = []
    for p in sorted(ego_dir.iterdir()):
        if p.is_dir() and p.name.startswith("aria"):
            calib_dir = p / "calib"
            if calib_dir.exists() and any(calib_dir.glob("*.txt")):
                result.append(p.name)
    return result


def _load_aria_trajectories(
    sub_seq_path: Path,
    aria_names: List[str],
    frames: List[int],
) -> Dict[str, Dict[int, np.ndarray]]:
    """
    Load per-frame Aria optical-centre world positions from calib files.

    Returns {aria_name: {frame_id: (3,) world position}}.
    Only includes arias that actually have calib data for at least one frame.
    """
    trajectories: Dict[str, Dict[int, np.ndarray]] = {}
    for aria_name in aria_names:
        traj: Dict[int, np.ndarray] = {}
        for frame_id in frames:
            _, t_w = _load_aria_pose_from_calib(sub_seq_path, aria_name, frame_id)
            if t_w is not None:
                traj[frame_id] = t_w.numpy().astype(np.float64)
        if traj:
            trajectories[aria_name] = traj
            logger.info(f"[aria-traj] {aria_name}: {len(traj)} frames loaded.")
        else:
            logger.warning(f"[aria-traj] {aria_name}: no calib frames found. Skipping.")
    return trajectories


def _discover_frames(sub_seq_path: Path, cam_name: str) -> List[int]:
    """Enumerate available frame IDs from the TokenHMR track pkl output."""
    pkl_path = sub_seq_path / "tokenhmr_track" / cam_name / "results" / "demo_images.pkl"
    if not pkl_path.exists():
        # Fallback: scan processed_data/smpl_tokenhmr/ npy files
        npy_dir = sub_seq_path / "processed_data" / "smpl_tokenhmr"
        frames  = sorted(int(p.stem) for p in npy_dir.glob("*.npy") if p.stem.isdigit())
        return frames

    pkl = joblib.load(pkl_path)
    frames = []
    for k in pkl.keys():
        stem = Path(k).stem
        try:
            frames.append(int(stem))
        except ValueError:
            pass
    return sorted(frames)


if __name__ == "__main__":
    main()
