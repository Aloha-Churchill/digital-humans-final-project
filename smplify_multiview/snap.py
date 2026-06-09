"""
Objective 1: Head-Rig Mesh Snapping.

The Aria glasses are rigidly mounted on the subject's head.  Given the Aria
camera pose from the EgoHumans global trajectory (Aria-world frame), this
module corrects the TokenHMR mesh so that:

    (a) The SMPL head joint aligns with the known Aria camera position
        (translation correction: primary correction, always applied).
    (b) The SMPL global root orientation is updated to match the Aria head
        orientation (optional; useful for large initial rotation errors).

Physical model:
    p_aria = J_head_world + R_head_world @ d_offset

where d_offset is the fixed physical offset from SMPL head joint to the Aria
optical centre, expressed in head-joint-local frame (needs calibration per device).

Key assumption:
    All poses (SMPL transl/global_orient AND aria R/t) are in the same world
    coordinate frame. The EgoHumans/Aria world frame is produced by the COLMAP
    reconstruction with the aria-to-colmap alignment transform applied
    (via _apply_aria_transform in colmap_loader.py).
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import torch

from .camera import axis_angle_to_matrix, matrix_to_axis_angle

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# SMPL skeleton joint indices
_HEAD_JOINT  = 15   # head top
_NECK_JOINT  = 12   # neck base

# Default physical offset from SMPL head joint → Aria optical centre
# expressed in the SMPL head joint local frame:
#   +X = right ear direction
#   +Y = top-of-head direction (up)
#   +Z = nose direction (forward)
# Approximate values for Project Aria on a typical adult.  Calibrate per device.
DEFAULT_HEAD_TO_ARIA_OFFSET = torch.tensor(
    [0.00, 0.10, 0.12], dtype=torch.float32
)  # metres: 10 cm upward, 12 cm forward from SMPL head joint


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def snap_to_aria(
    smpl_params: dict,
    aria_R_cw: torch.Tensor,
    aria_t_world: torch.Tensor,
    smpl_model,
    head_to_aria_offset: Optional[torch.Tensor] = None,
    correct_orientation: bool = False,
    enforce_upright: bool = True,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Snap the SMPL mesh so that its head joint aligns with the Aria camera pose.

    This corrects the dominant error mode of TokenHMR in multi-person scenes:
    global translation drift.  After snapping, the mesh is correctly positioned
    in the world frame and the SMPLify refinement loop starts from a much
    better initialisation.

    Args:
        smpl_params:
            Dict with keys 'global_orient' (3,), 'body_pose' (69,),
            'betas' (10,), 'transl' (3,).  All are axis-angle tensors.

        aria_R_cw:
            (3, 3) camera→world rotation.  Column i = i-th camera axis in world.
            Obtain via camera.colmap_extrinsics_to_world_pose().

        aria_t_world:
            (3,) Aria optical centre in world coordinates (metres).

        smpl_model:
            smplx.SMPL instance (already created, on any device; will be moved).

        head_to_aria_offset:
            (3,) offset from SMPL head joint to Aria optical centre in
            head-joint-local frame.  None → use DEFAULT_HEAD_TO_ARIA_OFFSET.
            Set to torch.zeros(3) to snap head joint directly to aria_t_world.

        correct_orientation:
            If True, also update global_orient to roughly align the head's
            forward direction with the Aria camera's viewing direction.
            This is an approximate heuristic; the optimisation loop refines it.

        enforce_upright:
            If True (default), check whether the SMPL person is 180° inverted
            relative to world-up.  The EgoHumans world frame is Z-up, so
            world-up = (0,0,1).  The SMPL spine direction in world space is
            R_root[:,1] (the pelvis Y-axis).  If its Z-component is < -0.5
            (spine pointing more than 120° below horizontal; clearly inverted,
            not just bent over) a 180° flip around the world X-axis is applied
            to global_orient before the translation correction, preventing the
            snap from cementing an upside-down TokenHMR prediction.

        device:
            Computation device.

    Returns:
        Updated smpl_params dict (same keys; 'transl' always updated;
        'global_orient' possibly updated if enforce_upright or
        correct_orientation are True).
    """
    if head_to_aria_offset is None:
        head_to_aria_offset = DEFAULT_HEAD_TO_ARIA_OFFSET

    # ── Move everything to device ─────────────────────────────────────────
    go     = smpl_params["global_orient"].to(device).reshape(3)
    bp     = smpl_params["body_pose"].to(device).reshape(69)
    betas  = smpl_params["betas"].to(device).reshape(10)
    transl = smpl_params["transl"].to(device).reshape(3)
    aria_t = aria_t_world.to(device).float()
    aria_R = aria_R_cw.to(device).float()
    offset = head_to_aria_offset.to(device).float()
    smpl_model = smpl_model.to(device)

    # ── SMPL forward pass: current world-space joint positions ───────────
    with torch.no_grad():
        out = smpl_model(
            global_orient=go.unsqueeze(0),
            body_pose=bp.unsqueeze(0),
            betas=betas.unsqueeze(0),
            transl=transl.unsqueeze(0),
            return_verts=False,
        )
        joints_world = out.joints[0]   # (J, 3): already in world space

    J_head = joints_world[_HEAD_JOINT]   # (3,)

    # ── Rotations needed for position snap and orientation correction ────────
    # R_root: pelvis rotation only; for orientation correction (spine-up heuristic)
    # R_head: full kinematic chain pelvis-to-head; for accurate position snap
    R_root = axis_angle_to_matrix(go)             # (3, 3) pelvis only
    R_head = _compose_head_rotation(go, bp)        # (3, 3) full chain to head

    # ── Compute target head position ──────────────────────────────────────
    # Physical model:  p_aria = J_head + R_head @ offset
    # → target J_head = p_aria − R_head @ offset
    target_head = aria_t - R_head @ offset   # (3,)

    # ── Translation correction ────────────────────────────────────────────
    delta_t       = target_head - J_head     # (3,)
    new_transl    = transl + delta_t

    logger.info(
        "[snap] "
        f"head_was={[round(x,3) for x in J_head.tolist()]} | "
        f"aria_t={[round(x,3) for x in aria_t.tolist()]} | "
        f"|Δt|={delta_t.norm().item():.4f} m"
    )

    result = {k: v.clone() for k, v in smpl_params.items()}
    result["global_orient"] = go.clone()
    result["transl"] = new_transl

    # ── Optional: upright enforcement ────────────────────────────────────
    # EgoHumans world frame is Z-up, so world-up = (0, 0, 1).
    # The SMPL spine direction in world space is R_root[:, 1] (pelvis Y-axis).
    # Its Z-component tells us whether the person is upright or inverted:
    #   R_root[2, 1] ≈ +1  → upright
    #   R_root[2, 1] ≈  0  -> bent over (not inverted; do NOT flip)
    #   R_root[2, 1] ≈ -1  → truly upside-down
    # Only correct when the spine Z-component is strongly negative (< -0.5),
    # i.e. the spine points more than 120° away from world-up.  This avoids
    # flipping people who are simply bending forward.
    if enforce_upright:
        spine_z = R_root[2, 1].item()   # Z-component of pelvis Y-axis (spine-up)
        if spine_z < -0.5:
            logger.info(
                f"[snap] Upside-down mesh detected (spine_z={spine_z:.3f}) "
                "Applying centroid-preserving 180° flip."
            )
            # Get the current (post-snap) joint positions so we can preserve
            # the joint centroid.  Rotating all joints around their centroid
            # produces centered_new = R_flip @ centered_old, which Procrustes
            # undoes exactly; PA-MPJPE is preserved.
            with torch.no_grad():
                out_cur = smpl_model(
                    global_orient=go.unsqueeze(0),
                    body_pose=bp.unsqueeze(0),
                    betas=betas.unsqueeze(0),
                    transl=result["transl"].unsqueeze(0),
                    return_verts=False,
                )
                J_cur = out_cur.joints[0]   # (45, 3)

            J_centroid   = J_cur.mean(dim=0)   # (3,) centroid of all joints
            J_pelvis_cur = J_cur[0]             # pelvis before flip

            # Flip 180° around world X-axis through the centroid.
            R_flip = axis_angle_to_matrix(
                torch.tensor([math.pi, 0.0, 0.0], device=device, dtype=torch.float32)
            )
            R_go_flipped = R_flip @ R_root
            result["global_orient"] = matrix_to_axis_angle(R_go_flipped)

            # Where the pelvis lands after centroid-preserving flip.
            J_pelvis_target = R_flip @ (J_pelvis_cur - J_centroid) + J_centroid

            # Run SMPL with flipped go and transl=0 to get the body-frame
            # pelvis offset, then set transl so pelvis hits the target.
            with torch.no_grad():
                out_zero = smpl_model(
                    global_orient=result["global_orient"].unsqueeze(0),
                    body_pose=bp.unsqueeze(0),
                    betas=betas.unsqueeze(0),
                    transl=torch.zeros(1, 3, device=device),
                    return_verts=False,
                )
                J_pelvis_body = out_zero.joints[0, 0]   # pelvis at transl=0

            result["transl"] = J_pelvis_target - J_pelvis_body
            logger.info(
                "[snap] Centroid-preserving flip done. "
                f"centroid={[round(x,3) for x in J_centroid.tolist()]}"
            )

    # ── Optional: orientation correction ─────────────────────────────────
    # Align the pelvis spine-up direction with world Z-up.
    # After rotating global_orient, J_head shifts in world space, so we must
    # re-run the SMPL forward pass and re-snap the translation.
    if correct_orientation:
        R_current = axis_angle_to_matrix(result["global_orient"])
        new_go = _correct_global_orient(R_current, aria_R)
        result["global_orient"] = new_go

        # Re-anchor: orientation change shifts J_head; snap head back to aria_t.
        with torch.no_grad():
            out2 = smpl_model(
                global_orient=new_go.unsqueeze(0),
                body_pose=bp.unsqueeze(0),
                betas=betas.unsqueeze(0),
                transl=result["transl"].unsqueeze(0),
                return_verts=False,
            )
            J_head_new = out2.joints[0, _HEAD_JOINT]   # (3,)

        R_head_new      = _compose_head_rotation(new_go, bp)
        target_head_new = aria_t - R_head_new @ offset
        delta_t_new     = target_head_new - J_head_new
        result["transl"] = result["transl"] + delta_t_new
        logger.info(
            "[snap] Orientation corrected. "
            f"re-snap |Δt|={delta_t_new.norm().item():.4f} m"
        )

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

# SMPL joint indices along the spine-to-head kinematic chain (excluding pelvis).
# pelvis(0) → spine1(3) → spine2(6) → spine3(9) → neck(12) → head(15)
_SPINE_TO_HEAD_JOINTS = [3, 6, 9, 12, 15]


def _compose_head_rotation(
    global_orient: torch.Tensor,  # (3,) pelvis axis-angle
    body_pose: torch.Tensor,       # (69,) body axis-angles, joint j → bp[(j-1)*3:j*3]
) -> torch.Tensor:                 # (3, 3) head-joint→world rotation matrix
    """
    Compose rotations from pelvis to head along the SMPL kinematic chain.

    body_pose is (69,): joint index j maps to body_pose[(j-1)*3 : j*3].
    """
    R = axis_angle_to_matrix(global_orient)   # pelvis→world  (3,3)
    for j in _SPINE_TO_HEAD_JOINTS:
        aa = body_pose[(j - 1) * 3: j * 3]   # (3,)
        R = R @ axis_angle_to_matrix(aa)
    return R                                  # head→world


def _correct_global_orient(
    R_root:   torch.Tensor,   # (3,3) current pelvis rotation (world)
    aria_R_cw: torch.Tensor,  # (3,3) Aria cam→world rotation (unused; kept for API compat)
) -> torch.Tensor:
    """
    Heuristic: rotate the pelvis so its spine-up direction (+Y of root frame)
    aligns with world-up.

    EgoHumans uses a Z-up world frame (COLMAP reconstruction).  World-up is
    always (0, 0, 1); independent of camera orientation.

    This is an approximate correction; the optimisation loop refines it.
    Returns updated global_orient as (3,) axis-angle.
    """
    # EgoHumans world frame is Z-up.
    world_up       = torch.tensor([0., 0., 1.], device=R_root.device, dtype=R_root.dtype)
    spine_up_world = R_root[:, 1]      # (3,) pelvis y-axis in world (spine-up)

    R_correction = _rotation_between_vectors(spine_up_world, world_up)
    R_new        = R_correction @ R_root

    return matrix_to_axis_angle(R_new)


def _rotation_between_vectors(
    v1: torch.Tensor,   # (3,) source unit vector
    v2: torch.Tensor,   # (3,) target unit vector
) -> torch.Tensor:      # (3,3) rotation matrix
    """
    Rodrigues rotation that maps v1 to v2 via the shortest arc.
    Both inputs are normalised internally.

    Special case: when v1 ≈ -v2 (anti-parallel / 180° flip) the cross-product
    is zero and the standard formula is numerically undefined.  We handle this
    by rotating exactly 180° around a vector that is orthogonal to v1. The
    X-axis when v1 is not nearly parallel to X, otherwise the Y-axis.  This
    gives a deterministic, well-defined result for the upside-down person case.
    """
    eps = 1e-7
    v1  = v1 / v1.norm().clamp(min=eps)
    v2  = v2 / v2.norm().clamp(min=eps)
    dot = (v1 * v2).sum().clamp(-1.0 + eps, 1.0 - eps)

    I = torch.eye(3, device=v1.device, dtype=v1.dtype)

    # Anti-parallel case: dot ≈ -1 → 180° flip around an orthogonal axis.
    if dot.item() < -1.0 + 1e-4:
        # Pick an axis orthogonal to v1
        if abs(v1[0].item()) < 0.9:
            ortho = torch.tensor([1., 0., 0.], device=v1.device, dtype=v1.dtype)
        else:
            ortho = torch.tensor([0., 1., 0.], device=v1.device, dtype=v1.dtype)
        axis = torch.cross(v1, ortho, dim=0)
        axis = axis / axis.norm().clamp(min=eps)
        K = _skew_symmetric(axis)
        # R = I + 2 K² (Rodrigues at angle=π: sin(π)=0, 1-cos(π)=2)
        return I + 2.0 * (K @ K)

    cross     = torch.cross(v1, v2, dim=0)    # (3,)
    cross_mag = cross.norm().clamp(min=eps)
    angle     = torch.acos(dot)

    # Skew-symmetric cross-product matrix
    K = _skew_symmetric(cross / cross_mag)
    R = I + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)
    return R


def _skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    """(3,) → (3,3) skew-symmetric matrix."""
    return torch.tensor([
        [0,      -v[2],   v[1]],
        [v[2],    0,     -v[0]],
        [-v[1],   v[0],   0],
    ], device=v.device, dtype=v.dtype)


# ─────────────────────────────────────────────────────────────────────────────
# Utility: camera-space SMPL params → world-space params
# ─────────────────────────────────────────────────────────────────────────────

def cam_params_to_world(
    global_orient_cam: torch.Tensor,  # (3,) axis-angle in camera space
    body_pose:         torch.Tensor,  # (69,) axis-angle (camera-independent)
    betas:             torch.Tensor,  # (10,)
    cam_t_virt:        torch.Tensor,  # (3,)  PHALP virtual cam translation
    R_wc:              torch.Tensor,  # (3,3) world→cam rotation   (COLMAP R)
    t_wc:              torch.Tensor,  # (3,)  world→cam translation (COLMAP t)
    fx_colmap:         float,
    img_max_dim:       int,
    smpl_model,
    device: torch.device = torch.device("cpu"),
    global_orient_mat_cam: Optional[torch.Tensor] = None,  # (3,3) rotation matrix (preferred)
) -> dict:
    """
    Convert SMPL parameters stored in camera space (from TokenHMR / PHALP)
    to world (Aria) frame.

    This mirrors the logic in convert_track_pkl_to_npy.py but works on
    individual tensors and also returns the world-space axis-angle parameters
    (not just vertices) so they can be fed into the optimisation loop.

    PHALP virtual-to-real scale factor:
        scale = fx_colmap / (5000 / 256 * img_max_dim)

    Steps:
        1. Scale virtual cam_t → real cam_t.
        2. Compute pelvis position in camera space.
        3. Apply COLMAP extrinsics (inverse) to get world-space transl.
        4. Rotate global_orient from camera frame to world frame.

    Returns:
        dict with 'global_orient', 'body_pose', 'betas', 'transl'
        All in world space, all as (N,) float32 tensors on device.
    """
    f_virtual = (5000.0 / 256.0) * img_max_dim
    scale     = fx_colmap / f_virtual

    R  = R_wc.to(device).float()
    t  = t_wc.to(device).float()
    go = global_orient_cam.to(device).float()
    bp = body_pose.to(device).float()
    bt = betas.to(device).float()
    ct = cam_t_virt.to(device).float()

    smpl_model = smpl_model.to(device)

    # ── Real camera translation ───────────────────────────────────────────
    cam_t_real = torch.tensor(
        [ct[0].item(), ct[1].item(), ct[2].item() * scale],
        device=device, dtype=torch.float32,
    )

    # ── Pelvis in camera space ────────────────────────────────────────────
    # The SMPL transl=0 forward pass gives pelvis at (approximately) origin.
    # Run with transl=0 to get J_pelvis_body-centred.
    with torch.no_grad():
        out = smpl_model(
            global_orient=go.unsqueeze(0),
            body_pose=bp.unsqueeze(0),
            betas=bt.unsqueeze(0),
            transl=torch.zeros(1, 3, device=device),
            return_verts=False,
        )
        J_pelvis_body = out.joints[0, 0]   # (3,) pelvis in body-centred cam space

    J_pelvis_cam = J_pelvis_body + cam_t_real   # (3,)

    # ── World-space translation ───────────────────────────────────────────
    # x_world = R.T @ (x_cam − t)  (COLMAP: x_cam = R @ x_world + t)
    transl_world = R.T @ (J_pelvis_cam - t)     # (3,)

    # ── World-space global orientation ───────────────────────────────────
    # R_global_world = R_cam_world @ R_global_cam
    # R_cam_world = R_wc.T
    #
    # Prefer the raw rotation matrix when available: matrix_to_axis_angle has a
    # singularity near θ=π (sin→0, skew→0), so the go_aa→R_go_cam round-trip
    # can silently collapse to identity for near-180° camera-space rotations,
    # producing an upside-down body.  Using go_mat directly avoids this entirely.
    if global_orient_mat_cam is not None:
        R_go_cam = global_orient_mat_cam.to(device).float()
    else:
        R_go_cam = axis_angle_to_matrix(go)     # (3,3)
    R_go_world = R.T @ R_go_cam               # (3,3)
    go_world   = matrix_to_axis_angle(R_go_world)  # (3,)

    return {
        "global_orient": go_world,
        "body_pose":     bp,
        "betas":         bt,
        "transl":        transl_world,
    }
