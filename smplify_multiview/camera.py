"""
Differentiable, vectorised camera projection.

Coordinate conventions (matching EgoHumans / COLMAP):
  World space  : right-handed, arbitrary orientation (set by COLMAP/Aria)
  Camera space : x → right, y → down, z → forward (OpenCV convention)
  Extrinsics   : x_cam = R @ x_world + t   (world→camera, column vectors)
  Intrinsics   : K = [[fx, 0, cx],
                       [ 0,fy, cy],
                       [ 0, 0,  1]]
"""

from __future__ import annotations

import torch
from typing import Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Core transforms
# ─────────────────────────────────────────────────────────────────────────────

def world_to_cam(
    pts_world: torch.Tensor,  # (..., N, 3)
    R: torch.Tensor,           # (..., 3, 3)  world→cam rotation
    t: torch.Tensor,           # (..., 3)     world→cam translation
) -> torch.Tensor:             # (..., N, 3)
    """Apply rigid extrinsic transform: x_cam = R @ x_world + t."""
    # einsum equivalent to (pts_world @ R.T) + t, generalised over batch dims
    return torch.einsum("...ij,...nj->...ni", R, pts_world) + t.unsqueeze(-2)


def perspective_project(
    pts_cam: torch.Tensor,   # (..., N, 3)
    K: torch.Tensor,          # (..., 3, 3)
    min_depth: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pinhole perspective projection.

    Returns:
        uv    : (..., N, 2)  pixel coordinates  [x_right, y_down]
        valid : (..., N)     mask; True where depth > min_depth
    """
    z = pts_cam[..., 2].clamp(min=min_depth)          # (..., N)
    x_n = pts_cam[..., 0] / z                          # (..., N)
    y_n = pts_cam[..., 1] / z                          # (..., N)

    # Intrinsics are (..., 3, 3); broadcast over N via unsqueeze
    fx = K[..., 0, 0].unsqueeze(-1)    # (..., 1)
    fy = K[..., 1, 1].unsqueeze(-1)    # (..., 1)
    cx = K[..., 0, 2].unsqueeze(-1)    # (..., 1)
    cy = K[..., 1, 2].unsqueeze(-1)    # (..., 1)

    u = x_n * fx + cx                  # (..., N)
    v = y_n * fy + cy                  # (..., N)

    uv    = torch.stack([u, v], dim=-1)        # (..., N, 2)
    valid = pts_cam[..., 2] > min_depth        # (..., N)
    return uv, valid


# ─────────────────────────────────────────────────────────────────────────────
# Multi-view batch projection  (the hot path inside the optimisation loop)
# ─────────────────────────────────────────────────────────────────────────────

def project_joints_multiview(
    joints_world: torch.Tensor,  # (J, 3)
    K: torch.Tensor,             # (C, 3, 3)
    R: torch.Tensor,             # (C, 3, 3)  world→cam
    t: torch.Tensor,             # (C, 3)     world→cam
    min_depth: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Project J 3D joints into C cameras simultaneously.

    This is fully differentiable with respect to joints_world; used inside
    the autograd backward pass of the optimisation loop.

    Returns:
        uv    : (C, J, 2)  projected pixel coordinates
        valid : (C, J)     True where z > min_depth
    """
    C = K.shape[0]

    # Broadcast joints across all cameras: (C, J, 3)
    pts = joints_world.unsqueeze(0).expand(C, -1, -1)

    # x_cam = R @ x_world + t  →  batched as pts @ R.T + t
    pts_cam = torch.bmm(pts, R.transpose(1, 2)) + t.unsqueeze(1)  # (C, J, 3)

    z = pts_cam[..., 2].clamp(min=min_depth)   # (C, J)
    x_n = pts_cam[..., 0] / z                  # (C, J)
    y_n = pts_cam[..., 1] / z                  # (C, J)

    # K[:, 0, 0] etc. are (C,); unsqueeze to (C,1) for broadcast over J
    u = K[:, 0, 0:1] * x_n + K[:, 0, 2:3]    # (C, J)
    v = K[:, 1, 1:2] * y_n + K[:, 1, 2:3]    # (C, J)

    uv    = torch.stack([u, v], dim=-1)        # (C, J, 2)
    valid = pts_cam[..., 2] > min_depth        # (C, J)
    return uv, valid


def aria_fisheye_project_multiview(
    joints_world: torch.Tensor,  # (J, 3)
    intrinsics:   torch.Tensor,  # (C, 15)  radtanthinprsim params
    R: torch.Tensor,             # (C, 3, 3)  world→cam
    t: torch.Tensor,             # (C, 3)     world→cam
    min_depth: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Project J joints into C Aria fisheye cameras using the radtanthinprsim model.

    Intrinsic layout (15 params, from calib/*.txt line 2):
        [f, cx, cy, k0..k5, p0, p1, s0..s3]
    where f is the single focal length (fx == fy for Aria RGB).

    Ported from aria_camera.py::vec_image_from_cam; fully differentiable.

    Returns:
        uv    : (C, J, 2)
        valid : (C, J)  True where z > min_depth
    """
    C, J = R.shape[0], joints_world.shape[0]

    # Camera-space coordinates  (C, J, 3)
    pts = joints_world.unsqueeze(0).expand(C, -1, -1)
    pts_cam = torch.bmm(pts, R.transpose(1, 2)) + t.unsqueeze(1)

    valid = pts_cam[..., 2] > min_depth   # (C, J)

    z  = pts_cam[..., 2].clamp(min=min_depth)
    ab = pts_cam[..., :2] / z.unsqueeze(-1)   # (C, J, 2): normalised coords

    r    = ab.norm(dim=-1)           # (C, J)
    th   = torch.atan(r)             # (C, J)
    th_sq = th ** 2                  # (C, J)

    # Radial polynomial  th_radial = 1 + k0*th² + k1*th⁴ + … + k5*th¹²
    th_radial = torch.ones_like(r)
    th_power  = th_sq.clone()
    for i in range(6):               # params[3:9] = k0..k5
        k = intrinsics[:, 3 + i].unsqueeze(-1)   # (C, 1)
        th_radial = th_radial + k * th_power
        th_power  = th_power * th_sq

    th_divr = torch.where(r > 1e-9, th / r, torch.ones_like(r))   # (C, J)

    xr_yr      = ab * (th_radial * th_divr).unsqueeze(-1)          # (C, J, 2)
    xr_yr_sq_n = xr_yr.pow(2).sum(dim=-1)                          # (C, J)

    # Tangential distortion (params[9:11] = p0, p1)
    p = intrinsics[:, 9:11].unsqueeze(1)                           # (C, 1, 2)
    uv = xr_yr + 2.0 * xr_yr * p * xr_yr + xr_yr_sq_n.unsqueeze(-1) * p  # (C, J, 2)

    # Thin-prism distortion (params[11:15] = s0..s3)
    r2 = xr_yr_sq_n
    r4 = r2 ** 2
    s01 = intrinsics[:, 11:13].unsqueeze(1)   # (C, 1, 2): [s0, s1]
    s23 = intrinsics[:, 13:15].unsqueeze(1)   # (C, 1, 2): [s2, s3]
    rad_powers = torch.stack([r2, r4], dim=-1) # (C, J, 2)

    uv_x = uv[..., 0] + (s01 * rad_powers).sum(-1)   # (C, J)
    uv_y = uv[..., 1] + (s23 * rad_powers).sum(-1)   # (C, J)

    # Apply focal length and principal point
    f  = intrinsics[:, 0].unsqueeze(-1)    # (C, 1)
    cx = intrinsics[:, 1].unsqueeze(-1)    # (C, 1)
    cy = intrinsics[:, 2].unsqueeze(-1)    # (C, 1)

    u_px = f * uv_x + cx   # (C, J)
    v_px = f * uv_y + cy   # (C, J)

    uv_pixel = torch.stack([u_px, v_px], dim=-1)   # (C, J, 2)
    return uv_pixel, valid


# ─────────────────────────────────────────────────────────────────────────────
# Rotation utilities (no external deps required)
# ─────────────────────────────────────────────────────────────────────────────

def axis_angle_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    """
    Rodrigues formula: (*, 3) → (*, 3, 3).
    Works for any leading batch dimensions, including unbatched (3,) input.
    """
    unbatched = rotvec.dim() == 1
    if unbatched:
        rotvec = rotvec.unsqueeze(0)

    *batch, _ = rotvec.shape
    angle = rotvec.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # (*,1)
    axis  = rotvec / angle                                       # (*,3)

    zero = torch.zeros(*batch, device=rotvec.device, dtype=rotvec.dtype)
    Kmat = torch.stack([
        zero,         -axis[..., 2],  axis[..., 1],
        axis[..., 2],  zero,         -axis[..., 0],
       -axis[..., 1],  axis[..., 0],  zero,
    ], dim=-1).reshape(*batch, 3, 3)

    I = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand(*batch, 3, 3)
    s = torch.sin(angle).unsqueeze(-1)         # (*,1,1)
    c = (1 - torch.cos(angle)).unsqueeze(-1)

    result = I + s * Kmat + c * (Kmat @ Kmat)
    return result.squeeze(0) if unbatched else result


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """
    Rotation matrix log map: (*, 3, 3) → (*, 3).
    Uses the acos formula; safe for small angles.
    """
    *batch, _, _ = R.shape
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]   # (*,)
    cos   = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    angle = torch.acos(cos)                                 # (*,)

    # Skew-symmetric part gives axis direction
    rx = R[..., 2, 1] - R[..., 1, 2]
    ry = R[..., 0, 2] - R[..., 2, 0]
    rz = R[..., 1, 0] - R[..., 0, 1]
    axis_unnorm = torch.stack([rx, ry, rz], dim=-1)         # (*,3)
    sin_angle   = torch.sin(angle).unsqueeze(-1).clamp(min=1e-8)

    axis = axis_unnorm / (2.0 * sin_angle)
    return axis * angle.unsqueeze(-1)


def rotation_matrices_to_axis_angles(R: torch.Tensor) -> torch.Tensor:
    """
    Convenience wrapper for a stack of rotation matrices.
    Input:  (N, 3, 3)
    Output: (N, 3)  axis-angle
    """
    return matrix_to_axis_angle(R)


def colmap_extrinsics_to_world_pose(
    R_wc: torch.Tensor,  # (3,3) world→cam rotation
    t_wc: torch.Tensor,  # (3,)  world→cam translation
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Invert COLMAP extrinsics to get camera centre in world space.

    COLMAP stores x_cam = R_wc @ x_world + t_wc.
    Camera origin in world = R_wc.T @ (-t_wc).
    Camera-to-world rotation = R_wc.T.

    Returns:
        R_cw : (3,3)  camera→world rotation  (columns = cam axes in world)
        p_w  : (3,)   camera optical centre in world coordinates
    """
    R_cw = R_wc.T
    p_w  = -R_wc.T @ t_wc
    return R_cw, p_w
