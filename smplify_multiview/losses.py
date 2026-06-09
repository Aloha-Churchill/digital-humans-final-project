"""
Loss functions for multi-view SMPLify.

Three terms:
    1. keypoint_loss_multiview:  robust 2D reprojection across all views
    2. tokenhmr_prior_loss:      MSE regularisation to TokenHMR prediction
    3. pose_l2_prior:            lightweight Gaussian pose prior (fallback)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Robust error kernels
# ─────────────────────────────────────────────────────────────────────────────

def geman_mcclure(r: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Geman-McClure robust error kernel.

        ρ(r; σ) = r² / (σ² + r²)    ∈ [0, 1)

    Unlike squared-error, large residuals contribute at most 1.0 regardless
    of their magnitude (outlier robustness).  σ controls the transition
    between the quadratic and near-constant regimes; typically set to ≈ 100 px.
    """
    r2 = r.pow(2)
    return r2 / (sigma ** 2 + r2)


def pseudo_huber(r: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """
    Pseudo-Huber (smooth L1) loss.  Quadratic near zero, linear in the tails.

        ρ(r; δ) = δ² (√(1 + (r/δ)²) − 1)
    """
    return delta ** 2 * (torch.sqrt(1.0 + (r / delta) ** 2) - 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  2D Keypoint reprojection loss  (multi-view)
# ─────────────────────────────────────────────────────────────────────────────

def keypoint_loss_multiview(
    uv_pred:    torch.Tensor,   # (C, J, 2)  projected SMPL joints
    valid_proj: torch.Tensor,   # (C, J)     True where projection depth > 0
    kp2d_gt:    torch.Tensor,   # (C, J, 2)  GT 2D keypoints aligned to J
    kp_conf:    torch.Tensor,   # (C, J)     keypoint confidence ∈ [0, 1]
    sigma:      float = 100.0,  # Geman-McClure bandwidth (pixels)
    conf_thr:   float = 0.0,    # ignore keypoints below this confidence
    img_size:   Optional[torch.Tensor] = None,  # (C, 2) [W, H] for normalisation
    kernel:     str = "geman_mcclure",  # 'geman_mcclure' | 'l2'
) -> torch.Tensor:
    """
    Confidence-weighted 2D keypoint reprojection loss across all views.

    For each camera c and joint j the loss is:

        w_cj · ρ(‖uv_pred_cj − kp2d_gt_cj‖₂ ; σ)

    where w_cj = kp_conf_cj and ρ is either the Geman-McClure robust kernel
    or plain squared-L2 (controlled by the `kernel` argument).

    Args:
        uv_pred    : (C, J, 2), projected SMPL joints (differentiable)
        valid_proj : (C, J),   True where the joint is in front of the camera
        kp2d_gt    : (C, J, 2), 2D ground-truth keypoints; NaN for missing
        kp_conf    : (C, J),   confidence per keypoint; 0 means invisible
        sigma      : Geman-McClure bandwidth. Pixels when img_size is None;
                     fraction of image dimensions when img_size is provided.
                     Ignored when kernel='l2'.
        conf_thr   : minimum confidence threshold to include a keypoint
        img_size   : (C, 2) tensor [W, H] per camera. When provided, pixel
                     residuals are normalised by [W, H] before the kernel,
                     making sigma resolution-independent across cameras.
        kernel     : 'geman_mcclure' (robust, outlier-resistant) or 'l2'
                     (plain squared residual, sensitive to outliers).

    Returns:
        Scalar loss (mean over valid joint × camera pairs, weighted by confidence).
    """
    # Optionally normalise coordinates to [0, 1] range
    if img_size is not None:
        scale = img_size.to(uv_pred.dtype)   # (C, 2)
        uv_pred  = uv_pred  / scale.unsqueeze(1)
        kp2d_gt  = kp2d_gt  / scale.unsqueeze(1)

    # Per-joint pixel residual (L2 distance)
    diff = uv_pred - kp2d_gt                  # (C, J, 2): NaN propagates from gt
    r    = diff.norm(dim=-1)                   # (C, J)

    # Robust or plain loss
    if kernel == "geman_mcclure":
        rho = geman_mcclure(r, sigma)          # (C, J) ∈ [0, 1)
    else:  # l2
        rho = r.pow(2)                         # (C, J): plain squared residual

    # Validity: joint is in front of camera + GT keypoint exists + confidence ok
    gt_valid = ~torch.isnan(kp2d_gt[..., 0]) & (kp_conf > conf_thr)
    mask = valid_proj & gt_valid               # (C, J)

    # Replace NaN residuals (from missing GT) with 0 before weighting
    rho  = torch.where(mask, rho, torch.zeros_like(rho))
    conf = kp_conf.clamp(min=0.0)

    weighted_sum = (rho  * conf * mask.float()).sum()
    weight_sum   = (conf * mask.float()).sum().clamp(min=1e-6)

    return weighted_sum / weight_sum


# ─────────────────────────────────────────────────────────────────────────────
# 2.  TokenHMR regularisation prior
# ─────────────────────────────────────────────────────────────────────────────

def tokenhmr_prior_loss(
    body_pose:     torch.Tensor,  # (69,) current axis-angle
    betas:         torch.Tensor,  # (10,) current shape
    body_pose_ref: torch.Tensor,  # (69,) TokenHMR reference (detached)
    betas_ref:     torch.Tensor,  # (10,) TokenHMR reference (detached)
    w_pose:        float = 1.0,
    w_shape:       float = 0.1,
) -> torch.Tensor:
    """
    MSE penalty for drifting away from the TokenHMR temporal prediction.

    Keeps the optimised parameters in the vicinity of the (accurate short-term)
    TokenHMR prediction while allowing the optimiser to correct global
    misalignment.  Shape (betas) is penalised more gently because it changes
    slowly across a sequence and the 2D loss provides better supervision.

    Args:
        body_pose/betas     : current optimisation variables
        body_pose_ref/betas_ref : fixed TokenHMR values (call .detach() before passing)
        w_pose/w_shape      : relative weights (tune to balance with keypoint loss)

    Returns:
        Scalar regularisation loss.
    """
    pose_loss  = F.mse_loss(body_pose.reshape(-1), body_pose_ref.reshape(-1))
    shape_loss = F.mse_loss(betas.reshape(-1),     betas_ref.reshape(-1))
    return w_pose * pose_loss + w_shape * shape_loss


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Simple L2 pose prior  (used when GMM prior is not loaded)
# ─────────────────────────────────────────────────────────────────────────────

def pose_l2_prior(
    body_pose:  torch.Tensor,            # (69,) axis-angle
    mean_pose:  Optional[torch.Tensor] = None,  # (69,) target mean; None → zero
    weight:     float = 4.78,            # SMPLify default coefficient
) -> torch.Tensor:
    """
    Zero-mean isotropic Gaussian pose prior.

        E(θ) = weight · ‖θ − μ‖²

    Encourages joints to stay near their rest position.  This serves as a
    numerically stable fallback for the full GMM prior.
    """
    if mean_pose is None:
        mean_pose = torch.zeros_like(body_pose)
    return weight * F.mse_loss(body_pose.reshape(-1), mean_pose.reshape(-1))


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Shape prior
# ─────────────────────────────────────────────────────────────────────────────

def shape_prior(
    betas:  torch.Tensor,  # (10,)
    weight: float = 1.0,
) -> torch.Tensor:
    """Penalise extreme body shapes: E(β) = weight · mean(β²).

    Uses mean (not sum) so the loss magnitude is independent of the number
    of shape coefficients and comparable to the pose prior and kp2d terms.
    """
    return weight * betas.reshape(-1).pow(2).mean()


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Joint angle limit (simple elbow/knee heuristic)
# ─────────────────────────────────────────────────────────────────────────────

# Indices into the 23-joint body pose for elbow/knee joints
# SMPL body pose ordering (23 joints × 3 axis-angle params):
# 0=L_hip,1=R_hip,2=spine1,3=L_knee,4=R_knee,5=spine2,
# 6=L_ankle,7=R_ankle,8=spine3,9=L_foot,10=R_foot,11=neck,
# 12=L_collar,13=R_collar,14=L_shoulder,15=R_shoulder,
# 16=L_elbow,17=R_elbow,18=L_wrist,19=R_wrist,
# 20=L_hand,21=R_hand,22=jaw
_HINGE_JOINT_INDICES = [3, 4, 16, 17]   # L_knee, R_knee, L_elbow, R_elbow


def angle_limit_prior(
    body_pose: torch.Tensor,   # (69,) axis-angle
    weight:    float = 1.0,
) -> torch.Tensor:
    """
    Soft joint-angle limit for hinge joints.

    Elbow and knee joints should primarily rotate around one axis.
    Penalise the off-axis components of their axis-angle vectors.
    This is a heuristic. The full GMM prior handles this more accurately.
    """
    total = torch.tensor(0.0, dtype=body_pose.dtype, device=body_pose.device)
    for j in _HINGE_JOINT_INDICES:
        aa = body_pose[j * 3: j * 3 + 3]   # (3,) axis-angle for this joint
        # For a hinge, the twist around X should dominate; penalise Y and Z
        total = total + aa[1].pow(2) + aa[2].pow(2)
    return weight * total
