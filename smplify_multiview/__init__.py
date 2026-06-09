"""
smplify_multiview
=================
Multi-view SMPLify refinement using Aria head-rig snapping and
egocentric/exocentric 2D keypoint reprojection.

Pipeline:
    1. snap.snap_to_aria():  correct global position from Aria trajectory
    2. optimize.run_smplify(): refine body pose / shape with multi-view loss

Quick start::

    from smplify_multiview.snap import snap_to_aria
    from smplify_multiview.optimize import run_smplify, OptimConfig

    smpl_params = snap_to_aria(smpl_params, aria_R_cw, aria_t_world, smpl_model)
    refined     = run_smplify(smpl_params, cameras, smpl_model, OptimConfig())
"""

from .snap import snap_to_aria
from .optimize import run_smplify, OptimConfig, StageConfig
from .prior import build_prior

__all__ = ["snap_to_aria", "run_smplify", "OptimConfig", "StageConfig", "build_prior"]
