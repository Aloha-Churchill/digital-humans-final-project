"""
Multi-view SMPLify: fit SMPL parameters to 2D keypoints from one exo camera
(pinhole) and multiple ego Aria cameras (fisheye).

Loss:
    L = w_kp2d    · L_kp2d      (2D reprojection across all available views)
      + w_tokenhmr · L_tokenhmr  (MSE regularisation to TokenHMR prediction)
      + w_prior    · L_pose_prior
      + w_shape    · L_shape
      + w_angle    · L_angle_limit

Each camera dict in the `cameras` list must contain:
    camera_type  : 'pinhole' or 'fisheye'
    R            : (3,3) float32  world→cam rotation
    t            : (3,)  float32  world→cam translation
    kp2d         : (17, 2) float32  COCO-17 pixel coordinates; NaN for missing
    kp_conf      : (17,)   float32  confidence ∈ [0, 1]
    --- for 'pinhole' cameras ---
    K            : (3,3) float32  intrinsic matrix
    --- for 'fisheye' cameras ---
    fisheye_params : (15,) float32  radtanthinprsim intrinsics

Staged optimisation (following the original SMPLify paper):
    Stage 1: global translation only
    Stage 2: global rotation + translation
    Stage 3: all body joints + translation + rotation
    Stage 4: all parameters including shape
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

# Alias math.isfinite for use inside nested closure (avoids closure-capture ambiguity)
import_math_isfinite = math.isfinite

from .camera  import project_joints_multiview, aria_fisheye_project_multiview
from .losses  import keypoint_loss_multiview, tokenhmr_prior_loss, shape_prior, angle_limit_prior
from .prior   import build_prior

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# COCO-17 → SMPL joint index mapping
# ─────────────────────────────────────────────────────────────────────────────

COCO17_TO_SMPL = torch.tensor([
    15,  #  0: nose       → head
    15,  #  1: left_eye   → head
    15,  #  2: right_eye  → head
    15,  #  3: left_ear   → head
    15,  #  4: right_ear  → head
    16,  #  5: left_shoulder
    17,  #  6: right_shoulder
    18,  #  7: left_elbow
    19,  #  8: right_elbow
    20,  #  9: left_wrist
    21,  # 10: right_wrist
     1,  # 11: left_hip
     2,  # 12: right_hip
     4,  # 13: left_knee
     5,  # 14: right_knee
     7,  # 15: left_ankle
     8,  # 16: right_ankle
], dtype=torch.long)

# Face joints (0-4) are unreliable; zero their contribution.
COCO17_WEIGHT_MASK = torch.tensor([
    0., 0., 0., 0., 0.,        # 0-4:  face (skip)
    1., 1., 1., 1., 1., 1.,    # 5-10: upper body
    1., 1., 1., 1., 1., 1.,    # 11-16: lower body
], dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StageConfig:
    name:                    str
    n_iters:                 int
    lr:                      float
    optimize_transl:         bool = True
    optimize_global_orient:  bool = False
    optimize_body_pose:      bool = False
    optimize_betas:          bool = False

    def active_params(self, transl, global_orient, body_pose, betas):
        ps = []
        if self.optimize_transl:        ps.append(transl)
        if self.optimize_global_orient: ps.append(global_orient)
        if self.optimize_body_pose:     ps.append(body_pose)
        if self.optimize_betas:         ps.append(betas)
        return ps


@dataclass
class OptimConfig:
    stages: List[StageConfig] = field(default_factory=lambda: [
        StageConfig("translate",  n_iters=30, lr=2e-2,
                    optimize_transl=True),
        StageConfig("rigid",      n_iters=30, lr=5e-3,
                    optimize_transl=True, optimize_global_orient=True),
        StageConfig("body_pose",  n_iters=50, lr=2e-3,
                    optimize_transl=True, optimize_global_orient=True,
                    optimize_body_pose=True),
        StageConfig("full",       n_iters=30, lr=5e-4,
                    optimize_transl=True, optimize_global_orient=True,
                    optimize_body_pose=True, optimize_betas=True),
    ])

    w_kp2d:        float = 1.0    # 2D keypoint reprojection loss
    w_tokenhmr:    float = 10.0   # TokenHMR prior; prevents over-fitting
    w_pose_prior:  float = 1.0
    w_shape_prior: float = 1.0
    w_angle_limit: float = 0.5

    gm_sigma:     float = 0.05   # Geman-McClure bandwidth as fraction of image size (unitless)

    prior_type:   str           = "l2"
    prior_path:   Optional[str] = None

    optimizer:      str = "lbfgs"
    lbfgs_max_iter: int = 20
    tolerance:      float = 1e-4  # relative loss change below which a stage exits early
    log_every:      int = 10

    # Ablation / hyperparameter knobs
    loss_kernel:        str            = "geman_mcclure"  # 'geman_mcclure' | 'l2'
    lbfgs_line_search:  Optional[str]  = "strong_wolfe"   # None disables line search
    tolerance_grad:     float          = 1e-7
    tolerance_change:   float          = 1e-9

    # ── Gradient explosion / NaN prevention ──────────────────────────────────
    # grad_clip_norm:  clip the L2 norm of all active-param gradients to this
    #                  value after each backward pass.  None = disabled.
    #                  Recommended: 1.0–5.0.  Prevents single bad L-BFGS step
    #                  from producing NaN parameters.
    grad_clip_norm:  Optional[float] = 1.0

    # grad_clip_value: per-element gradient clamp [-v, +v].  Secondary guard.
    #                  None = disabled.  Set to e.g. 10.0 if norm-clipping alone
    #                  is insufficient.
    grad_clip_value: Optional[float] = None

    # w_transl_anchor: soft L2 penalty pulling translation back toward its
    #                  initial value (metres²).  Prevents body from floating
    #                  hundreds of metres from the scene.  0.0 = disabled.
    #                  Recommended: 0.1–1.0.
    w_transl_anchor: float = 0.1

    # restore_best:    after each stage, restore the parameter state that
    #                  produced the lowest finite loss seen during that stage.
    #                  Prevents a bad late iteration from overwriting a good
    #                  earlier solution.
    restore_best:    bool = True

    # log_grad_norm:   log the gradient L2 norm after each backward pass.
    #                  Useful for diagnosing explosion; disabled by default
    #                  to avoid log spam.
    log_grad_norm:   bool = False

    coco17_to_smpl:    torch.Tensor = field(default_factory=lambda: COCO17_TO_SMPL.clone())
    coco17_weight_mask: torch.Tensor = field(default_factory=lambda: COCO17_WEIGHT_MASK.clone())


# ─────────────────────────────────────────────────────────────────────────────
# Main optimisation entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_smplify(
    smpl_params_init: Dict[str, torch.Tensor],
    cameras: List[Dict],           # list of camera dicts (see module docstring)
    smpl_model: Any,
    config: OptimConfig = None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, torch.Tensor]:
    """
    Multi-view SMPLify: fit SMPL to 2D keypoints from exo (pinhole) and
    aria (fisheye) cameras.

    Args:
        smpl_params_init:
            Dict with 'global_orient' (3,), 'body_pose' (69,),
            'betas' (10,), 'transl' (3,): float32 tensors.
        cameras:
            List of camera dicts; see module docstring for required keys.
            Typically: one exo cam (camera_type='pinhole') + N aria cams
            (camera_type='fisheye').
        smpl_model:
            smplx.SMPL instance.
        config:
            OptimConfig hyperparameters.
        device:
            torch.device.

    Returns:
        Dict with refined params plus 'loss_history'.
    """
    if config is None:
        config = OptimConfig()

    if not cameras:
        logger.warning("[smplify] No cameras provided. Returning init params unchanged.")
        return {**smpl_params_init, "loss_history": {}}

    smpl_model = smpl_model.to(device).eval()

    j2s          = config.coco17_to_smpl.to(device)    # (17,) SMPL joint indices
    weight_mask  = config.coco17_weight_mask.to(device) # (17,)

    # ── Move camera data to device ────────────────────────────────────────────
    cams_device = []
    for cam in cameras:
        c = {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in cam.items()}
        # Apply face-joint mask to confidence
        c["kp_conf"] = c["kp_conf"] * weight_mask
        cams_device.append(c)

    # ── Reference params (fixed; TokenHMR prior) ────────────────────────────
    ref_body_pose = smpl_params_init["body_pose"].detach().to(device).reshape(69)
    ref_betas     = smpl_params_init["betas"].detach().to(device).reshape(10)

    # ── Optimisable params ────────────────────────────────────────────────────
    global_orient = nn.Parameter(
        smpl_params_init["global_orient"].clone().to(device).reshape(3).float())
    transl    = nn.Parameter(
        smpl_params_init["transl"].clone().to(device).reshape(3).float())
    body_pose = nn.Parameter(
        smpl_params_init["body_pose"].clone().to(device).reshape(69).float())
    betas     = nn.Parameter(
        smpl_params_init["betas"].clone().to(device).reshape(10).float())

    pose_prior = build_prior(config.prior_type, config.prior_path).to(device)

    # Fixed translation anchor (world-space pelvis at initialisation).
    # The anchor loss penalises large displacements from this starting point,
    # preventing the optimizer from floating the body hundreds of metres away
    # while still satisfying the 2D reprojection loss.
    transl_init = transl.detach().clone()

    loss_history: Dict[str, List[float]] = {}

    for stage in config.stages:
        params = stage.active_params(transl, global_orient, body_pose, betas)
        if not params:
            logger.warning(f"[smplify] Stage '{stage.name}' has no parameters. Skipping.")
            continue

        if config.optimizer == "lbfgs":
            opt = torch.optim.LBFGS(
                params, lr=stage.lr, max_iter=config.lbfgs_max_iter,
                line_search_fn=config.lbfgs_line_search,
                tolerance_grad=config.tolerance_grad,
                tolerance_change=config.tolerance_change,
            )
        else:
            opt = torch.optim.Adam(params, lr=stage.lr)

        stage_losses: List[float] = []
        stage_iter = [0]
        _last_components: List[Dict] = [{}]

        logger.info(
            f"[smplify] ── Stage: {stage.name:12s} | {stage.n_iters} iters | "
            f"lr={stage.lr:.2e} | opt={config.optimizer} | cameras={len(cams_device)}"
        )

        def closure() -> torch.Tensor:
            opt.zero_grad()

            out = smpl_model(
                global_orient=global_orient.unsqueeze(0),
                body_pose=body_pose.unsqueeze(0),
                betas=betas.unsqueeze(0),
                transl=transl.unsqueeze(0),
                return_verts=False,
            )
            joints_world = out.joints[0]           # (J, 3)
            joints_coco  = joints_world[j2s]       # (17, 3)

            loss_kp2d = _reprojection_loss(
                joints_coco, cams_device, config.gm_sigma, device, config.loss_kernel,
            )

            loss_tkhmr = tokenhmr_prior_loss(body_pose, betas, ref_body_pose, ref_betas)
            loss_prior = pose_prior(body_pose)
            loss_shape = shape_prior(betas)
            loss_angle = angle_limit_prior(body_pose)

            total = (
                config.w_kp2d        * loss_kp2d
              + config.w_tokenhmr    * loss_tkhmr
              + config.w_pose_prior  * loss_prior
              + config.w_shape_prior * loss_shape
              + config.w_angle_limit * loss_angle
            )

            # Translation anchor: soft L2 pull toward initial pelvis position.
            # Normalised by squared metres so the weight is scene-scale independent.
            if config.w_transl_anchor > 0.0:
                loss_anchor = (transl - transl_init).pow(2).mean()
                total = total + config.w_transl_anchor * loss_anchor

            it = stage_iter[0]

            # ── NaN guard: if any loss term exploded, skip backward ────────
            # Return a large finite sentinel so L-BFGS backtracks rather than
            # accepting the bad point.
            if not total.isfinite():
                logger.warning(
                    f"[smplify] Stage '{stage.name}' iter {it}: "
                    f"non-finite loss={total.item():.3g}. Skipping backward."
                )
                stage_losses.append(1e6)
                stage_iter[0] += 1
                return torch.tensor(1e6, dtype=total.dtype, device=device)

            total.backward()

            # ── Gradient NaN zeroing ───────────────────────────────────────
            has_nan_grad = False
            for p in params:
                if p.grad is not None and not p.grad.isfinite().all():
                    p.grad.data.zero_()
                    has_nan_grad = True
            if has_nan_grad:
                logger.warning(
                    f"[smplify] Stage '{stage.name}' iter {it}: NaN gradient zeroed"
                )

            # ── Gradient clipping ──────────────────────────────────────────
            if config.grad_clip_norm is not None:
                gnorm = torch.nn.utils.clip_grad_norm_(params, config.grad_clip_norm)
                if config.log_grad_norm:
                    logger.debug(
                        f"[smplify]   iter {it:4d} | grad_norm={gnorm:.4f}"
                        f" (clip={config.grad_clip_norm})"
                    )
            if config.grad_clip_value is not None:
                for p in params:
                    if p.grad is not None:
                        p.grad.data.clamp_(-config.grad_clip_value, config.grad_clip_value)

            stage_losses.append(total.item())
            _last_components[0] = {
                "kp2d":     (config.w_kp2d        * loss_kp2d).item(),
                "tokenhmr": (config.w_tokenhmr     * loss_tkhmr).item(),
                "prior":    (config.w_pose_prior   * loss_prior).item(),
                "shape":    (config.w_shape_prior  * loss_shape).item(),
                "angle":    (config.w_angle_limit  * loss_angle).item(),
            }
            if it % config.log_every == 0:
                logger.debug(
                    f"[smplify]   iter {it:4d} | total={total.item():.5f} | "
                    f"kp2d={loss_kp2d.item():.5f} | tkhmr={loss_tkhmr.item():.5f}"
                )
            stage_iter[0] += 1
            return total

        # ── Outer iteration loop with best-params tracking ─────────────────
        prev_loss = float("inf")
        best_loss_stage = float("inf")
        # Snapshot of params that produced the best finite loss in this stage
        best_snap: Dict[str, torch.Tensor] = {}

        def _snap_params() -> Dict[str, torch.Tensor]:
            return {
                "global_orient": global_orient.detach().clone(),
                "transl":        transl.detach().clone(),
                "body_pose":     body_pose.detach().clone(),
                "betas":         betas.detach().clone(),
            }

        _nan_abort = False
        for outer_it in range(stage.n_iters):
            # Save a pre-step snapshot so we can roll back if params go NaN
            pre_snap = _snap_params()

            if config.optimizer == "lbfgs":
                opt.step(closure)
            else:
                closure()
                opt.step()

            # ── Post-step NaN detection and rollback ───────────────────────
            if not all(p.isfinite().all() for p in [global_orient, transl, body_pose, betas]):
                logger.warning(
                    f"[smplify] Stage '{stage.name}' iter {outer_it}: "
                    f"params became NaN/Inf. Rolling back to pre-step state."
                )
                global_orient.data.copy_(pre_snap["global_orient"])
                transl.data.copy_(pre_snap["transl"])
                body_pose.data.copy_(pre_snap["body_pose"])
                betas.data.copy_(pre_snap["betas"])
                _nan_abort = True
                break

            cur_loss = stage_losses[-1] if stage_losses else float("inf")

            # Track the best finite state seen during this stage
            if import_math_isfinite(cur_loss) and cur_loss < best_loss_stage:
                best_loss_stage = cur_loss
                best_snap = _snap_params()

            rel_change = abs(prev_loss - cur_loss) / max(abs(prev_loss), 1e-8)
            if rel_change < config.tolerance:
                logger.info(
                    f"[smplify] Stage '{stage.name}' converged at iter {outer_it + 1} "
                    f"(Δloss={rel_change:.2e} < tol={config.tolerance:.2e})"
                )
                break
            prev_loss = cur_loss

        # ── Restore best params for this stage ────────────────────────────
        if config.restore_best and best_snap:
            # Only restore if the best snapshot is meaningfully better than
            # the current state (avoids no-op restore on clean convergence)
            final_params_ok = all(
                p.isfinite().all() for p in [global_orient, transl, body_pose, betas]
            )
            cur_final = stage_losses[-1] if stage_losses else float("inf")
            if not final_params_ok or (import_math_isfinite(cur_final) and
                                       best_loss_stage < cur_final - 1e-6):
                global_orient.data.copy_(best_snap["global_orient"])
                transl.data.copy_(best_snap["transl"])
                body_pose.data.copy_(best_snap["body_pose"])
                betas.data.copy_(best_snap["betas"])
                logger.info(
                    f"[smplify] Stage '{stage.name}': restored best params "
                    f"(best_loss={best_loss_stage:.5f})"
                )

        loss_history[stage.name] = stage_losses
        if _last_components[0]:
            loss_history[f"{stage.name}_components"] = _last_components[0]

        if stage_losses:
            logger.info(
                f"[smplify] Stage '{stage.name}' done ({len(stage_losses)} iters). "
                f"loss {stage_losses[0]:.5f} → {stage_losses[-1]:.5f}"
                + (" [NaN abort]" if _nan_abort else "")
            )
        else:
            logger.warning(f"[smplify] Stage '{stage.name}': no iterations completed.")

    return {
        "global_orient": global_orient.detach().cpu(),
        "transl":        transl.detach().cpu(),
        "body_pose":     body_pose.detach().cpu(),
        "betas":         betas.detach().cpu(),
        "loss_history":  loss_history,
    }


def _reprojection_loss(
    joints_coco: torch.Tensor,    # (17, 3) world-space joints at COCO indices
    cameras: List[Dict],
    gm_sigma: float,
    device: torch.device,
    loss_kernel: str = "geman_mcclure",
) -> torch.Tensor:
    """
    Compute Geman-McClure 2D reprojection loss across all cameras.
    Handles 'pinhole' and 'fisheye' camera types.

    gm_sigma is a fraction of the image dimensions (e.g. 0.05 = 5%).
    Each camera dict must contain 'width' and 'height' so that pixel
    residuals are normalised before the kernel is applied, making the
    bandwidth resolution-independent.
    """
    total = torch.tensor(0.0, device=device)
    count = 0

    for cam in cameras:
        R  = cam["R"].to(device)       # (3,3)
        t  = cam["t"].to(device)       # (3,)
        gt = cam["kp2d"].to(device)    # (17,2): NaN for missing
        cf = cam["kp_conf"].to(device) # (17,): already masked by COCO17_WEIGHT_MASK

        if cam.get("camera_type", "fisheye") == "pinhole":
            K = cam["K"].to(device)    # (3,3)
            uv, valid = project_joints_multiview(
                joints_coco, K.unsqueeze(0), R.unsqueeze(0), t.unsqueeze(0),
            )
        else:
            fp = cam["fisheye_params"].to(device)  # (15,)
            uv, valid = aria_fisheye_project_multiview(
                joints_coco, fp.unsqueeze(0), R.unsqueeze(0), t.unsqueeze(0),
            )

        # Build (1, 2) image-size tensor for resolution-independent normalisation.
        # Falls back to no normalisation if width/height are absent (backwards compat).
        img_size = None
        if "width" in cam and "height" in cam:
            img_size = torch.tensor(
                [[cam["width"], cam["height"]]], dtype=torch.float32, device=device,
            )  # (1, 2)

        # uv: (1,17,2)  valid: (1,17)
        loss = keypoint_loss_multiview(
            uv_pred    = uv,
            valid_proj = valid,
            kp2d_gt    = gt.unsqueeze(0),   # (1,17,2)
            kp_conf    = cf.unsqueeze(0),   # (1,17)
            sigma      = gm_sigma,
            img_size   = img_size,
            kernel     = loss_kernel,
        )
        total = total + loss
        count += 1

    return total / max(count, 1)


# ─────────────────────────────────────────────────────────────────────────────
# MPJPE helpers  (evaluation only; uses poses3d GT as reference)
# ─────────────────────────────────────────────────────────────────────────────

def compute_mpjpe(
    smpl_params: Dict[str, torch.Tensor],
    kp3d_gt:    torch.Tensor,   # (17, 3) world-space COCO-17 GT
    kp3d_conf:  torch.Tensor,   # (17,)   confidence
    smpl_model: Any,
    device:     torch.device,
    conf_thr:   float = 0.1,
    j2s:        torch.Tensor = None,
) -> float:
    """
    Mean per-joint position error (mm) on confident body joints (COCO 5-16).
    Used for logging/evaluation only. poses3d is NOT the optimization target.
    Returns float('nan') if no valid joints.
    """
    if j2s is None:
        j2s = COCO17_TO_SMPL.to(device)

    smpl_model = smpl_model.to(device).eval()
    with torch.no_grad():
        out = smpl_model(
            global_orient=smpl_params["global_orient"].to(device).reshape(1, 3),
            body_pose=smpl_params["body_pose"].to(device).reshape(1, 69),
            betas=smpl_params["betas"].to(device).reshape(1, 10),
            transl=smpl_params["transl"].to(device).reshape(1, 3),
            return_verts=False,
        )
    joints_world = out.joints[0]
    joints_coco  = joints_world[j2s.to(device)]

    gt   = kp3d_gt.to(device, dtype=torch.float32)
    conf = kp3d_conf.to(device, dtype=torch.float32)

    body_mask = COCO17_WEIGHT_MASK.to(device) > 0
    valid     = body_mask & (conf > conf_thr)

    if valid.sum() == 0:
        return float("nan")

    dist_mm = torch.norm(joints_coco[valid] - gt[valid], dim=-1) * 1000.0
    return dist_mm.mean().item()


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: extract final mesh vertices
# ─────────────────────────────────────────────────────────────────────────────

def params_to_vertices(
    smpl_params: Dict[str, torch.Tensor],
    smpl_model:  Any,
    device:      torch.device = torch.device("cpu"),
) -> torch.Tensor:
    smpl_model = smpl_model.to(device).eval()
    with torch.no_grad():
        out = smpl_model(
            global_orient=smpl_params["global_orient"].to(device).reshape(1, 3),
            body_pose=smpl_params["body_pose"].to(device).reshape(1, 69),
            betas=smpl_params["betas"].to(device).reshape(1, 10),
            transl=smpl_params["transl"].to(device).reshape(1, 3),
            return_verts=True,
        )
    return out.vertices[0].cpu()
