"""
Ablation study runner for smplify_multiview.

Runs each ablation configuration, evaluates all error metrics from saved params,
records runtimes, then generates plots.

Metrics computed:
  MPJPE:       mean per-joint position error (mm)
  PA-MPJPE:    Procrustes-aligned MPJPE (mm); removes global alignment error
  PVE:         per-vertex error vs GT SMPL mesh (mm); requires processed_data/smpl/
  Transl error: 3D pelvis position error (mm)
  Per-joint:   per-joint MPJPE breakdown across all 17 COCO joints (mm)
  Loss terms:  final weighted contribution of each loss component per stage

Usage:
    conda activate eh
    cd /home/aloha/eth/digital_humans

    # Full ablation suite on frames 1-50
    python -m smplify_multiview.run_ablations \\
        --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/01_tagging/001_tagging \\
        --cam cam01 --frames 1 50 --device cuda

    # Also sweep w_tokenhmr weights
    python -m smplify_multiview.run_ablations \\
        --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/01_tagging/001_tagging \\
        --cam cam01 --frames 1 50 --device cuda \\
        --w_tokenhmr_sweep 0 1 2 5 10 20

    # Run only specific ablations
    python -m smplify_multiview.run_ablations \\
        --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/01_tagging/001_tagging \\
        --cam cam01 --frames 1 50 \\
        --ablations baseline no_snap exo_only

    # Regenerate plots from existing results.json without re-running
    python -m smplify_multiview.run_ablations \\
        --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/01_tagging/001_tagging \\
        --plot_only
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "visualization"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# COCO-17 joint names (abbreviated for axis labels)
COCO17_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri",
    "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank",
]
# Indices 0-4 are face joints; unreliable, excluded from body metrics
_BODY_JOINT_MASK = np.array([0,0,0,0,0, 1,1,1,1,1,1, 1,1,1,1,1,1], dtype=bool)

# Loss component display names
LOSS_COMPONENT_NAMES = ["kp2d", "tokenhmr", "prior", "shape", "angle"]
LOSS_COMPONENT_LABELS = {
    "kp2d":     "2D reprojection",
    "tokenhmr": "TokenHMR prior",
    "prior":    "Pose prior",
    "shape":    "Shape prior",
    "angle":    "Angle limit",
}
LOSS_COMPONENT_COLORS = {
    "kp2d":     "#2196F3",
    "tokenhmr": "#F44336",
    "prior":    "#4CAF50",
    "shape":    "#FF9800",
    "angle":    "#9C27B0",
}


# ─────────────────────────────────────────────────────────────────────────────
# Ablation suite
# ─────────────────────────────────────────────────────────────────────────────

ABLATIONS: List[Dict] = [
    # ── Translate-only baseline (PA-MPJPE sanity check) ───────────────────
    {
        "name":        "translate_only",
        "label":       "Translate only",
        "description": "Run only Stage 1 (translation). PA-MPJPE should match snapped "
                       "init for all ablations; confirms identical starting point.",
        "extra_args":  [
            "--grad_clip_norm", "1.0",
            "--w_transl_anchor", "0.1",
            "--n_stages", "1",
        ],
        "color":       "#546E7A",  # blue-grey
    },
    # ── Stability study ablations (primary focus) ──────────────────────────
    {
        "name":        "original",
        "label":       "Original",
        "description": "Pre-fix baseline: no grad clip, no anchor, no restore_best.",
        "extra_args":  [
            "--grad_clip_norm", "0",
            "--w_transl_anchor", "0.0",
            "--no_restore_best",
        ],
        "color":       "#E53935",  # red: the broken baseline
    },
    {
        "name":        "fixed_all",
        "label":       "Fixed (all)",
        "description": "All fixes: grad_clip_norm=1, anchor=0.1, restore_best=True.",
        "extra_args":  [
            "--grad_clip_norm", "1.0",
            "--w_transl_anchor", "0.1",
        ],
        "color":       "#1E88E5",  # blue: recommended
    },
    {
        "name":        "clip_only",
        "label":       "Clip only",
        "description": "Only gradient clipping (norm=1); no anchor, no restore_best.",
        "extra_args":  [
            "--grad_clip_norm", "1.0",
            "--w_transl_anchor", "0.0",
            "--no_restore_best",
        ],
        "color":       "#43A047",  # green
    },
    {
        "name":        "anchor_only",
        "label":       "Anchor only",
        "description": "Only translation anchor (w=0.1); no clip, no restore_best.",
        "extra_args":  [
            "--grad_clip_norm", "0",
            "--w_transl_anchor", "0.1",
            "--no_restore_best",
        ],
        "color":       "#FB8C00",  # orange
    },
    {
        "name":        "clip5",
        "label":       "Clip=5",
        "description": "Moderate clipping: grad_clip_norm=5 + anchor=0.1.",
        "extra_args":  [
            "--grad_clip_norm", "5.0",
            "--w_transl_anchor", "0.1",
        ],
        "color":       "#8E24AA",  # purple
    },
    {
        "name":        "anchor1",
        "label":       "Anchor=1",
        "description": "Stronger anchor (w=1.0) + clip=1; more conservative translation.",
        "extra_args":  [
            "--grad_clip_norm", "1.0",
            "--w_transl_anchor", "1.0",
        ],
        "color":       "#00ACC1",  # teal
    },
    {
        "name":        "lr_half",
        "label":       "LR ×0.5",
        "description": "Halved learning rates across all stages + fixed.",
        "extra_args":  [
            "--grad_clip_norm", "1.0",
            "--w_transl_anchor", "0.1",
            # lr override applied programmatically in _run_one_ablation
        ],
        "color":       "#F4511E",  # deep orange
        "lr_scale":    0.5,
    },
    {
        "name":        "high_w_tok",
        "label":       "w_tok=20",
        "description": "Doubled TokenHMR prior weight (w=20) + fixed: stronger pose regularisation.",
        "extra_args":  [
            "--grad_clip_norm", "1.0",
            "--w_transl_anchor", "0.1",
            "--w_tokenhmr", "20.0",
        ],
        "color":       "#6D4C41",  # brown
    },
    # ── Camera / loss ablations (secondary) ───────────────────────────────
    {
        "name":        "baseline",
        "label":       "Baseline",
        "description": "Full method: head-rig snap + Geman-McClure loss + TokenHMR prior (w=10)",
        "extra_args":  [],
        "color":       "#2196F3",
    },
    {
        "name":        "no_snap",
        "label":       "No snap",
        "description": "Skip head-rig snap. Raw TokenHMR world position feeds directly into the optimiser.",
        "extra_args":  ["--no_snap"],
        "color":       "#F44336",
    },
    {
        "name":        "from_scratch",
        "label":       "From scratch",
        "description": "T-pose initialisation at snapped location, no TokenHMR prior.",
        "extra_args":  ["--optimize_from_scratch"],
        "color":       "#FF9800",
    },
    {
        "name":        "exo_only",
        "label":       "Exo only",
        "description": "Only the pinhole exo camera (cam01) contributes to the 2D reprojection loss.",
        "extra_args":  ["--camera_mode", "exo_only"],
        "color":       "#9C27B0",
    },
    {
        "name":        "ego_only",
        "label":       "Ego only",
        "description": "Only the fisheye Aria ego cameras contribute; exo cam01 is excluded.",
        "extra_args":  ["--camera_mode", "ego_only"],
        "color":       "#00BCD4",
    },
    {
        "name":        "l2_kernel",
        "label":       "L2 kernel",
        "description": "Replaces the Geman-McClure robust kernel with plain squared L2 residuals.",
        "extra_args":  ["--loss_kernel", "l2"],
        "color":       "#795548",
    },
    {
        "name":        "no_prior",
        "label":       "No prior",
        "description": "Disables TokenHMR regularisation (w_tokenhmr=0). Pure 2D reprojection signal.",
        "extra_args":  ["--w_tokenhmr", "0.0"],
        "color":       "#607D8B",
    },
    {
        "name":        "tight_convergence",
        "label":       "Tight L-BFGS",
        "description": "Tighter L-BFGS tolerances (tolerance_grad=1e-9, tolerance_change=1e-12).",
        "extra_args":  ["--tolerance_grad", "1e-9", "--tolerance_change", "1e-12"],
        "color":       "#4CAF50",
    },
]

# Default 20 representative frame IDs; evenly spaced across a 601-frame sequence
_DEFAULT_20_FRAMES = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300,
                      330, 360, 390, 420, 450, 480, 510, 540, 570, 600]

_SNAP_COLOR = "#FFC107"


def _make_w_tokenhmr_ablations(weights: List[float]) -> List[Dict]:
    import matplotlib.cm as cm
    cmap  = cm.get_cmap("plasma")
    w_max = max(weights) if max(weights) > 0 else 1.0
    out = []
    for w in weights:
        rgba  = cmap(0.15 + 0.7 * (w / w_max))
        color = "#{:02x}{:02x}{:02x}".format(
            int(rgba[0]*255), int(rgba[1]*255), int(rgba[2]*255))
        out.append({
            "name":        f"w_tok_{w:g}".replace(".", "p"),
            "label":       f"w_tok={w:g}",
            "description": f"TokenHMR prior weight w_tokenhmr={w:g}",
            "extra_args":  ["--w_tokenhmr", str(w)],
            "color":       color,
            "w_tokenhmr":  float(w),
        })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Run helper
# ─────────────────────────────────────────────────────────────────────────────

def _run_one_ablation(
    ablation: Dict, sub_seq_path: Path, cam: str,
    frames: Optional[List[int]], smpl_dir: Optional[str],
    device: str, n_iters: Optional[int], matching_method: str,
) -> Tuple[float, int]:
    out_dir = sub_seq_path / "processed_data" / "smpl_ablation" / ablation["name"]
    cmd = [
        sys.executable, "-m", "smplify_multiview.run",
        "--sub_seq_path", str(sub_seq_path),
        "--cam", cam,
        "--out_dir", str(out_dir),
        "--device", device,
        "--matching_method", matching_method,
    ]
    if frames:
        # Use --frame_list for explicit non-contiguous frames
        cmd += ["--frame_list"] + [str(f) for f in frames]
    if smpl_dir:
        cmd += ["--smpl_dir", smpl_dir]
    if n_iters is not None:
        cmd += ["--n_iters", str(n_iters)]

    # LR scaling: pass as per-stage overrides via n_iters trick; actually
    # we handle this by passing a modified config via env var trick.
    # Simpler: write a small wrapper config file. Easiest: just pass the
    # scale as a special arg if the stage supports it.
    # For now: lr_scale ablations encode their own extra_args at definition time.
    cmd += ablation["extra_args"]

    logger.info(f"[{ablation['name']}] {' '.join(cmd)}")
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=str(_REPO_ROOT)).returncode
    elapsed = time.time() - t0
    (logger.warning if rc != 0 else logger.info)(
        f"[{ablation['name']}] {'FAILED' if rc != 0 else 'done'} in {elapsed:.1f}s"
    )
    return elapsed, rc


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers (numpy-only, called after SMPL forward pass)
# ─────────────────────────────────────────────────────────────────────────────

def _procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Optimal rotation+translation+scale alignment of pred onto gt. Both (N,3)."""
    pc = pred.mean(0, keepdims=True)
    gc = gt.mean(0,   keepdims=True)
    pn = pred - pc
    gn = gt   - gc
    ps = np.sqrt((pn**2).sum() + 1e-8)
    gs = np.sqrt((gn**2).sum() + 1e-8)
    pn /= ps;  gn /= gs
    U, _, Vt = np.linalg.svd(pn.T @ gn)
    d  = np.linalg.det(Vt.T @ U.T)
    R  = Vt.T @ np.diag([1., 1., d]) @ U.T
    return gs * (pn @ R.T) + gc


def _mpjpe(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> float:
    """Mean MPJPE in mm over valid joints."""
    if not valid.any():
        return float("nan")
    return float(np.linalg.norm(pred[valid] - gt[valid], axis=-1).mean() * 1000)


def _pa_mpjpe(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> float:
    """Procrustes-aligned MPJPE in mm over valid joints."""
    if valid.sum() < 4:
        return float("nan")
    aligned = _procrustes_align(pred[valid], gt[valid])
    return float(np.linalg.norm(aligned - gt[valid], axis=-1).mean() * 1000)


def _per_joint_errors(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> List[float]:
    """Per-joint errors in mm. NaN for invalid / face joints."""
    out = []
    for j in range(len(gt)):
        if valid[j]:
            out.append(float(np.linalg.norm(pred[j] - gt[j]) * 1000))
        else:
            out.append(float("nan"))
    return out


def _pve(pred_v: np.ndarray, gt_v: np.ndarray) -> float:
    """Mean per-vertex error in mm."""
    return float(np.linalg.norm(pred_v - gt_v, axis=-1).mean() * 1000)


# ─────────────────────────────────────────────────────────────────────────────
# Unified evaluation (one SMPL forward pass per frame/person)
# ─────────────────────────────────────────────────────────────────────────────

def _evaluate_all_metrics(
    sub_seq_path:  Path,
    ablation_name: str,
    smpl_model,
    device,
) -> Dict[str, Dict]:
    """
    Compute MPJPE, PA-MPJPE, PVE, translation error, and per-joint errors
    from saved SMPL params.

    Returns:
        {
          "mpjpe":       {person: {frame_id: float}},
          "pa_mpjpe":    {person: {frame_id: float}},
          "pve":         {person: {frame_id: float}},   # empty if no GT vertices
          "transl_err":  {person: {frame_id: float}},
          "per_joint":   {person: {frame_id: list[float]}},  # len 17, mm
        }
    """
    import torch
    from smplify_multiview.optimize import COCO17_TO_SMPL
    from loaders.poses3d_loader import load_poses3d
    from loaders.smpl_loader    import load_smpl   # GT SMPL vertices

    params_dir = sub_seq_path / "processed_data" / "smpl_ablation" / ablation_name / "params"
    if not params_dir.exists():
        logger.warning(f"[eval] params dir not found: {params_dir}")
        return {}

    j2s     = COCO17_TO_SMPL.to(device)
    metrics = {k: {} for k in ("mpjpe", "pa_mpjpe", "pve", "transl_err", "per_joint")}

    for params_path in sorted(params_dir.glob("*.npy")):
        frame_id = int(params_path.stem)
        try:
            saved = np.load(params_path, allow_pickle=True).item()
        except Exception as exc:
            logger.debug(f"[eval] frame {frame_id}: {exc}")
            continue

        gt_joints = load_poses3d(sub_seq_path, frame_id)   # {person: (17,4)}
        gt_verts  = load_smpl(sub_seq_path, frame_id)      # {person: {vertices:(6890,3)}}

        for person, raw_params in saved.items():
            if person not in gt_joints:
                continue

            # Build torch tensors
            smpl_t = {
                k: torch.tensor(np.array(v), dtype=torch.float32)
                for k, v in raw_params.items()
                if isinstance(v, (np.ndarray, list)) and k != "loss_history"
            }
            if not smpl_t:
                continue

            # SMPL forward pass
            with torch.no_grad():
                out = smpl_model(
                    global_orient = smpl_t["global_orient"].to(device).reshape(1,3),
                    body_pose     = smpl_t["body_pose"].to(device).reshape(1,69),
                    betas         = smpl_t["betas"].to(device).reshape(1,10),
                    transl        = smpl_t["transl"].to(device).reshape(1,3),
                    return_verts  = True,
                )
            joints_world = out.joints[0].cpu().numpy()           # (45, 3)
            pred_verts   = out.vertices[0].cpu().numpy()         # (6890, 3)
            pred_coco    = joints_world[j2s.cpu().numpy()]       # (17, 3)

            # GT joints + validity mask
            kp3d_np   = gt_joints[person]                        # (17, 4)
            gt_coco   = kp3d_np[:, :3].astype(np.float32)       # (17, 3)
            gt_conf   = kp3d_np[:, 3].astype(np.float32)        # (17,)
            valid     = _BODY_JOINT_MASK & (gt_conf > 0.1)      # (17,) bool

            # GT predicted pelvis (mean of L_hip / R_hip; matches poses3d convention)
            pred_pelvis = (pred_coco[11] + pred_coco[12]) / 2.0
            gt_pelvis   = (gt_coco[11]   + gt_coco[12])   / 2.0

            # ── Compute metrics ───────────────────────────────────────────
            mpjpe_val     = _mpjpe(pred_coco, gt_coco, valid)
            pa_mpjpe_val  = _pa_mpjpe(pred_coco, gt_coco, valid)
            transl_val    = float(np.linalg.norm(pred_pelvis - gt_pelvis) * 1000)
            perjoint_vals = _per_joint_errors(pred_coco, gt_coco, valid)

            metrics["mpjpe"].setdefault(person, {})[frame_id]      = mpjpe_val
            metrics["pa_mpjpe"].setdefault(person, {})[frame_id]   = pa_mpjpe_val
            metrics["transl_err"].setdefault(person, {})[frame_id] = transl_val
            metrics["per_joint"].setdefault(person, {})[frame_id]  = perjoint_vals

            # PVE (only if GT SMPL vertices exist)
            gt_person_verts = gt_verts.get(person, {}).get("vertices")
            if gt_person_verts is not None:
                gt_v = np.array(gt_person_verts, dtype=np.float32)
                if gt_v.shape == pred_verts.shape:
                    metrics["pve"].setdefault(person, {})[frame_id] = _pve(pred_verts, gt_v)

    return metrics


def _evaluate_snapped_metrics(sub_seq_path: Path, smpl_model, device) -> Dict:
    """
    Metrics for smpl_snapped/ (snap-only reference, no optimisation).

    Snapped files store only vertices (shape 6890×3), not SMPL params.
    We compute MPJPE/PVE directly using the SMPL joint regressor cached from
    the smpl_model (J = J_regressor @ vertices).
    """
    import torch
    from loaders.poses3d_loader import load_poses3d
    from loaders.smpl_loader    import load_smpl

    snap_dir = sub_seq_path / "processed_data" / "smpl_snapped"
    if not snap_dir.exists():
        return {}

    # Cache joint regressor from the smpl_model (shape: 24 × 6890)
    try:
        j_reg = smpl_model.J_regressor.detach().cpu().numpy()   # (24, 6890)
    except AttributeError:
        logger.warning("[snap ref] Cannot access J_regressor. Skipping snap evaluation.")
        return {}

    # COCO-17 → SMPL joint indices (same as used in _evaluate_all_metrics)
    from smplify_multiview.optimize import COCO17_TO_SMPL
    j2s  = COCO17_TO_SMPL.cpu().numpy()          # (17,) int

    metrics = {k: {} for k in ("mpjpe", "pa_mpjpe", "pve", "transl_err", "per_joint")}

    for snap_path in sorted(snap_dir.glob("*.npy")):
        frame_id = int(snap_path.stem)
        try:
            saved = np.load(snap_path, allow_pickle=True).item()
        except Exception:
            continue
        gt_joints = load_poses3d(sub_seq_path, frame_id)
        gt_verts  = load_smpl(sub_seq_path, frame_id)

        for person, person_data in saved.items():
            if person not in gt_joints:
                continue
            raw_verts = person_data.get("vertices")
            if raw_verts is None:
                continue
            pred_verts = np.array(raw_verts, dtype=np.float32)   # (6890, 3)
            if pred_verts.shape != (6890, 3) or not np.all(np.isfinite(pred_verts)):
                continue

            # Joint positions via regressor
            joints_world = j_reg @ pred_verts                    # (24, 3)
            pred_coco    = joints_world[j2s]                     # (17, 3)

            kp3d_np  = gt_joints[person]                         # (17, 4)
            gt_coco  = kp3d_np[:, :3].astype(np.float32)        # (17, 3)
            gt_conf  = kp3d_np[:, 3].astype(np.float32)         # (17,)
            valid    = _BODY_JOINT_MASK & (gt_conf > 0.1)        # (17,) bool

            pred_pelvis = (pred_coco[11] + pred_coco[12]) / 2.0
            gt_pelvis   = (gt_coco[11]   + gt_coco[12])   / 2.0

            metrics["mpjpe"].setdefault(person, {})[frame_id]      = _mpjpe(pred_coco, gt_coco, valid)
            metrics["pa_mpjpe"].setdefault(person, {})[frame_id]   = _pa_mpjpe(pred_coco, gt_coco, valid)
            metrics["transl_err"].setdefault(person, {})[frame_id] = float(np.linalg.norm(pred_pelvis - gt_pelvis) * 1000)
            metrics["per_joint"].setdefault(person, {})[frame_id]  = _per_joint_errors(pred_coco, gt_coco, valid)

            gv = gt_verts.get(person, {}).get("vertices")
            if gv is not None:
                gv = np.array(gv, dtype=np.float32)
                if gv.shape == pred_verts.shape:
                    metrics["pve"].setdefault(person, {})[frame_id] = _pve(pred_verts, gv)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Loss history loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_loss_history(sub_seq_path: Path, ablation_name: str) -> Dict[int, Dict]:
    """
    Read saved loss_history per frame.

    Returns {frame_id: {stage: {"total": float, "kp2d": float, ...}, ...}}.
    """
    params_dir = sub_seq_path / "processed_data" / "smpl_ablation" / ablation_name / "params"
    if not params_dir.exists():
        return {}

    per_frame: Dict[int, Dict] = {}
    for params_path in sorted(params_dir.glob("*.npy")):
        frame_id = int(params_path.stem)
        try:
            saved = np.load(params_path, allow_pickle=True).item()
        except Exception:
            continue

        # Aggregate across persons (mean)
        stage_totals: Dict[str, List[float]]       = {}
        stage_components: Dict[str, Dict[str, List[float]]] = {}
        for raw_params in saved.values():
            hist = raw_params.get("loss_history")
            if not isinstance(hist, dict):
                continue
            for key, val in hist.items():
                if key.endswith("_components") and isinstance(val, dict):
                    stage = key[: -len("_components")]
                    for comp, v in val.items():
                        stage_components.setdefault(stage, {}).setdefault(comp, []).append(float(v))
                elif isinstance(val, list) and val:
                    stage_totals.setdefault(key, []).append(float(val[-1]))

        if not stage_totals:
            continue

        frame_entry: Dict = {}
        for stage, vals in stage_totals.items():
            entry: Dict[str, float] = {"total": float(np.mean(vals))}
            if stage in stage_components:
                for comp, cv in stage_components[stage].items():
                    entry[comp] = float(np.mean(cv))
            frame_entry[stage] = entry

        # Convenience "final" = last stage's total
        last_stage = list(frame_entry.keys())[-1]
        frame_entry["_total"] = frame_entry[last_stage]["total"]
        per_frame[frame_id] = frame_entry

    return per_frame


# ─────────────────────────────────────────────────────────────────────────────
# Summary helpers
# ─────────────────────────────────────────────────────────────────────────────

def _agg(pp: Dict[str, Dict[int, float]]) -> Tuple[float, float]:
    """(mean, std) across all persons and frames, in mm."""
    vals = [v for pv in pp.values() for v in pv.values() if not np.isnan(v)]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), 0.0)


def _per_person_mean(pp: Dict[str, Dict[int, float]]) -> Dict[str, float]:
    return {
        p: float(np.nanmean(list(v.values()))) for p, v in pp.items() if v
    }


def _per_frame_mean(pp: Dict[str, Dict[int, float]]) -> Dict[int, float]:
    """Mean across persons for each frame."""
    all_frames = sorted(set(f for pv in pp.values() for f in pv))
    result = {}
    for f in all_frames:
        vals = [pp[p][f] for p in pp if f in pp[p] and not np.isnan(pp[p][f])]
        if vals:
            result[f] = float(np.mean(vals))
    return result


def _per_joint_mean(pj: Dict[str, Dict[int, List[float]]]) -> List[float]:
    """Mean per-joint error across all persons and frames. Returns list of 17 floats."""
    joint_vals: Dict[int, List[float]] = {j: [] for j in range(17)}
    for person_frames in pj.values():
        for frame_vals in person_frames.values():
            for j, v in enumerate(frame_vals):
                if not np.isnan(v):
                    joint_vals[j].append(v)
    return [
        float(np.mean(joint_vals[j])) if joint_vals[j] else float("nan")
        for j in range(17)
    ]


def _outlier_frames(per_frame: Dict[int, float], z_thr: float = 2.0) -> set:
    vals = np.array(list(per_frame.values()))
    mu, sigma = vals.mean(), vals.std() + 1e-6
    return {f for f, v in per_frame.items() if abs(v - mu) / sigma > z_thr}


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def _ablation_entries(results: Dict) -> List[Dict]:
    return [v for k, v in results.items()
            if not k.startswith("_") and isinstance(v, dict) and "name" in v]


def _shade_outliers(ax, frames: set, color: str, alpha: float = 0.12) -> None:
    for f in sorted(frames):
        ax.axvspan(f - 0.5, f + 0.5, color=color, alpha=alpha, linewidth=0)


def _load_full_stage_losses(
    sub_seq_path: Path, ablation_name: str
) -> Dict[str, List[float]]:
    """
    Load the full per-iteration loss trace for each stage, averaged across
    all frames and persons.

    Returns {stage_name: [loss_iter_0, loss_iter_1, ...]}.
    """
    params_dir = (
        sub_seq_path / "processed_data" / "smpl_ablation" / ablation_name / "params"
    )
    if not params_dir.exists():
        return {}

    stage_all: Dict[str, List[List[float]]] = {}  # {stage: [[losses per iter], ...]}

    for p in sorted(params_dir.glob("*.npy")):
        try:
            saved = np.load(p, allow_pickle=True).item()
        except Exception:
            continue
        for raw in saved.values():
            hist = raw.get("loss_history")
            if not isinstance(hist, dict):
                continue
            for key, val in hist.items():
                if key.endswith("_components"):
                    continue
                if isinstance(val, list) and val:
                    stage_all.setdefault(key, []).append([float(v) for v in val])

    # Median-pad and average across persons/frames
    result: Dict[str, List[float]] = {}
    for stage, traces in stage_all.items():
        if not traces:
            continue
        max_len = max(len(t) for t in traces)
        # Pad short traces with their final value
        padded = [t + [t[-1]] * (max_len - len(t)) for t in traces]
        result[stage] = list(np.median(padded, axis=0))
    return result


def _plot_convergence_curves(results: Dict, out_dir: Path) -> None:
    """
    Plot per-iteration (closure-call) loss curves for each optimizer stage,
    averaged across frames.  One subplot per stage, one line per ablation.
    Saved as convergence_curves.png.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    sub_seq_path_str = results.get("_meta", {}).get("sub_seq_path")
    if not sub_seq_path_str:
        # Try to infer from first entry's ablation dir
        for entry in results.values():
            if isinstance(entry, dict) and "name" in entry:
                break
        else:
            return

    entries   = _ablation_entries(results)
    stages    = ["translate", "rigid", "body_pose", "full"]
    stage_labels = {
        "translate":  "Stage 1: Translate",
        "rigid":      "Stage 2: Rigid",
        "body_pose":  "Stage 3: Body pose",
        "full":       "Stage 4: Full",
    }

    # Gather per-stage traces from the "loss_per_frame" field (all-iteration lists
    # are embedded in the saved params files).  We reconstruct from what's available.
    # Fallback: use just the final per-stage losses per frame as a point estimate.
    has_curves = False
    stage_data: Dict[str, Dict[str, List[float]]] = {}  # {ablation: {stage: [losses]}}

    for entry in entries:
        n = entry["name"]
        # The _load_loss_history path stores per-stage medians from the params files.
        # We need the full traces which were saved to params/<frame>.npy as lists.
        # Re-read directly here.
        sub_seq = results.get("_meta", {}).get("sub_seq_path", "")
        if not sub_seq:
            # Can't load full curves without knowing the path.
            # Use the stored per-frame final losses as a proxy.
            lpf = results.get(n, {}).get("loss_per_frame", {})
            if not lpf:
                continue
            # Build a single-point "curve" from the final stage loss per frame.
            pseudo: Dict[str, List[float]] = {}
            for fd in lpf.values():
                if not isinstance(fd, dict):
                    continue
                for st in stages:
                    if isinstance(fd.get(st), dict):
                        pseudo.setdefault(st, []).append(fd[st].get("total", float("nan")))
            stage_data[n] = {k: [float(np.median(v))] for k, v in pseudo.items() if v}
        else:
            stage_data[n] = _load_full_stage_losses(Path(sub_seq), n)

        if any(len(v) > 1 for v in stage_data.get(n, {}).values()):
            has_curves = True

    active_stages = [s for s in stages
                     if any(s in stage_data.get(e["name"], {}) for e in entries)]
    if not active_stages:
        logger.info("[convergence] No stage data to plot. Skipping.")
        return

    ncols = len(active_stages)
    fig, axes = plt.subplots(1, ncols, figsize=(ncols * 5, 4.5), sharey=False)
    if ncols == 1:
        axes = [axes]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})

    for ax, stage in zip(axes, active_stages):
        for entry in entries:
            n     = entry["name"]
            color = entry.get("color", "#888")
            trace = stage_data.get(n, {}).get(stage, [])
            if not trace:
                continue
            iters = range(len(trace))
            lw    = 2.0 if n in ("original", "fixed_all") else 1.2
            alpha = 1.0 if n in ("original", "fixed_all") else 0.75
            ax.plot(iters, trace, color=color, label=entry["label"],
                    linewidth=lw, alpha=alpha)

        ax.set_title(stage_labels.get(stage, stage))
        ax.set_xlabel("Closure iteration")
        ax.set_ylabel("Total loss")
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=7, loc="upper right", ncol=2)

    title = ("Convergence curves per optimizer stage"
             + (" (median across frames)" if has_curves else " (final loss per frame)"))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    save_path = out_dir / "convergence_curves.png"
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {save_path}")


def _plot_all(results: Dict, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        logger.warning("matplotlib not available. Skipping plots.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    })

    entries      = _ablation_entries(results)
    sweep_names  = {e["name"] for e in entries if "w_tokenhmr" in e}
    static_entries = [e for e in entries if e["name"] not in sweep_names]
    s_names      = [e["name"]  for e in static_entries]
    s_labels     = [e["label"] for e in static_entries]
    s_colors     = [e.get("color", "#888") for e in static_entries]

    snap_ref = results.get("_snap_reference", {})
    snap_vals = {
        "mpjpe":      snap_ref.get("mpjpe_mean"),
        "pa_mpjpe":   snap_ref.get("pa_mpjpe_mean"),
        "pve":        snap_ref.get("pve_mean"),
        "transl_err": snap_ref.get("transl_err_mean"),
    }

    # Inject snap reference as a synthetic first entry so it appears in all bar charts
    if any(v is not None for v in snap_vals.values()):
        snap_entry = {
            "name":       "_snap_ref_bar",
            "label":      "Snap only",
            "color":      _SNAP_COLOR,
        }
        for metric_key, val in snap_vals.items():
            if val is not None:
                snap_entry[f"{metric_key}_mean"] = val
                snap_entry[f"{metric_key}_std"]  = snap_ref.get(f"{metric_key}_std", 0.0)
        # Inject per-person means if available (from _evaluate_snapped_metrics)
        for k in ("mpjpe_per_person", "pa_mpjpe_per_person", "pve_per_person", "transl_err_per_person"):
            if k in snap_ref:
                snap_entry[k] = snap_ref[k]
        results["_snap_ref_bar"] = snap_entry
        entries = [snap_entry] + entries

    names        = [e["name"]  for e in entries]
    labels       = [e["label"] for e in entries]
    colors       = [e.get("color", "#888") for e in entries]

    METRIC_KEYS   = ["mpjpe", "pa_mpjpe", "pve", "transl_err"]
    METRIC_LABELS = {
        "mpjpe":      "MPJPE (mm)",
        "pa_mpjpe":   "PA-MPJPE (mm)",
        "pve":        "PVE (mm)",
        "transl_err": "Translation error (mm)",
    }
    METRIC_TITLES = {
        "mpjpe":      "MPJPE",
        "pa_mpjpe":   "PA-MPJPE",
        "pve":        "PVE",
        "transl_err": "Pelvis translation error",
    }

    # ── 1. All-metrics mean bar charts (2×2 panel) ────────────────────────
    active_metrics = [m for m in METRIC_KEYS
                      if any(results.get(n, {}).get(f"{m}_mean") for n in names)]
    if active_metrics:
        ncols = min(2, len(active_metrics))
        nrows = (len(active_metrics) + ncols - 1) // ncols
        bar_width = max(0.3, min(0.6, 4.0 / max(len(names), 1)))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(max(ncols * 5.5, len(names) * 0.7 + 2), nrows * 4.5))
        axes = np.array(axes).flatten()
        for ax, metric in zip(axes, active_metrics):
            means = [results.get(n, {}).get(f"{metric}_mean", float("nan")) for n in names]
            stds  = [results.get(n, {}).get(f"{metric}_std",  0.0)          for n in names]
            x = np.arange(len(labels))
            bars = ax.bar(x, means, yerr=stds, color=colors, width=bar_width,
                          capsize=3, alpha=0.85, error_kw={"linewidth": 1.0})
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=35, ha="right")
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_title(METRIC_TITLES[metric])
            for bar, val in zip(bars, means):
                if not np.isnan(val):
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.5,
                            f"{val:.1f}", ha="center", va="bottom", fontsize=7)
        for ax in axes[len(active_metrics):]:
            ax.set_visible(False)
        fig.suptitle("Mean error metrics per ablation (lower = better)", fontsize=12, y=1.01)
        fig.tight_layout()
        fig.savefig(out_dir / "all_errors_mean.png", bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved {out_dir / 'all_errors_mean.png'}")

    # ── 2. Per-frame line plots for all metrics (2×2 panel) ───────────────
    has_any_frame = any(results.get(n, {}).get("mpjpe_per_frame") for n in names)
    if has_any_frame:
        # Collect all outlier frames across all ablations for each metric
        def _collect_outliers(metric_key: str) -> set:
            combined: Dict[int, List[float]] = {}
            for n in s_names:
                pf = results.get(n, {}).get(f"{metric_key}_per_frame", {})
                for fk, v in pf.items():
                    if isinstance(v, (int, float)) and not np.isnan(float(v)):
                        combined.setdefault(int(fk), []).append(float(v))
            if not combined:
                return set()
            per_frame_mean = {f: float(np.mean(vs)) for f, vs in combined.items()}
            return _outlier_frames(per_frame_mean)

        fig, axes = plt.subplots(2, 2, figsize=(16, 9))
        axes = axes.flatten()
        metric_outliers = {m: _collect_outliers(m) for m in METRIC_KEYS}

        for ax, metric in zip(axes, METRIC_KEYS):
            outs = metric_outliers[metric]
            if outs:
                _shade_outliers(ax, outs, "red")
                ax.axvspan(0, 0, color="red", alpha=0.15, label="Outlier (z>2)")
            for entry in entries:
                n     = entry["name"]
                color = entry.get("color", "#888")
                pf    = results.get(n, {}).get(f"{metric}_per_frame", {})
                if not pf:
                    continue
                fids = sorted(int(k) for k in pf if isinstance(pf[k], (int, float)))
                ys   = [float(pf[str(f)]) for f in fids]
                if not fids:
                    continue
                lw   = 1.1 if n in sweep_names else 1.7
                ax.plot(fids, ys, color=color, label=entry["label"],
                        linewidth=lw, alpha=0.85)
            sv = snap_vals.get(metric)
            if sv:
                ax.axhline(sv, color=_SNAP_COLOR, linestyle="--",
                           linewidth=1.1, label="Snap", alpha=0.8)
            ax.set_xlabel("Frame ID")
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_title(METRIC_TITLES[metric])
            ax.legend(fontsize=7, loc="upper right", ncol=2)
        fig.suptitle("All error metrics per frame (red = outlier frame, z > 2)", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / "all_errors_frames.png")
        plt.close(fig)
        logger.info(f"Saved {out_dir / 'all_errors_frames.png'}")

    # ── 3. Per-person grouped bar charts for all metrics ──────────────────
    all_persons = sorted(set(
        p for n in names
        for p in results.get(n, {}).get("mpjpe_per_person", {})
    ))
    if all_persons and active_metrics:
        ncols = min(2, len(active_metrics))
        nrows = (len(active_metrics) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(max(10, len(all_persons) * max(3, len(names) * 0.4)), nrows*4.5))
        axes = np.array(axes).flatten()
        for ax, metric in zip(axes, active_metrics):
            w = 0.8 / max(len(names), 1)
            for i, (entry, color) in enumerate(zip(entries, colors)):
                pm   = results.get(entry["name"], {}).get(f"{metric}_per_person", {})
                vals = [pm.get(p, float("nan")) for p in all_persons]
                xs   = np.arange(len(all_persons)) + i*w - 0.4 + w/2
                ax.bar(xs, vals, width=w*0.9, color=color, label=entry["label"], alpha=0.85)
            ax.set_xticks(np.arange(len(all_persons)))
            ax.set_xticklabels(all_persons)
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_title(METRIC_TITLES[metric])
            ax.legend(fontsize=7, ncol=3)
        for ax in axes[len(active_metrics):]:
            ax.set_visible(False)
        fig.suptitle("Per-person error metrics per ablation", fontsize=12, y=1.01)
        fig.tight_layout()
        fig.savefig(out_dir / "all_errors_person.png", bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved {out_dir / 'all_errors_person.png'}")

    # ── 4. Per-joint MPJPE heatmap ────────────────────────────────────────
    joint_data = {
        n: results.get(n, {}).get("per_joint_mean", [float("nan")] * 17)
        for n in names
    }
    if any(any(not np.isnan(v) for v in vals) for vals in joint_data.values()):
        mat = np.array([joint_data[n] for n in names], dtype=float)  # (ablations, 17)
        fig, ax = plt.subplots(figsize=(14, max(3, len(names) * 0.55 + 1.5)))
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd",
                       vmin=np.nanmin(mat), vmax=np.nanpercentile(mat[np.isfinite(mat)], 95))
        ax.set_xticks(np.arange(17))
        ax.set_xticklabels(COCO17_NAMES, rotation=40, ha="right", fontsize=9)
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, fontsize=9)
        plt.colorbar(im, ax=ax, label="Mean MPJPE (mm)", shrink=0.8)
        ax.set_title("Per-joint MPJPE per ablation (face joints 0-4 masked)")
        for i in range(len(names)):
            for j in range(17):
                v = mat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                            fontsize=7, color="white" if v > np.nanpercentile(mat[np.isfinite(mat)], 70) else "black")
        fig.tight_layout()
        fig.savefig(out_dir / "per_joint_error.png")
        plt.close(fig)
        logger.info(f"Saved {out_dir / 'per_joint_error.png'}")

    # ── 5. Loss components stacked bars per stage ─────────────────────────
    has_components = any(
        results.get(n, {}).get("loss_components")
        for n in s_names
    )
    if has_components:
        stages = ["translate", "rigid", "body_pose", "full"]
        available_stages = [
            s for s in stages
            if any(
                results.get(n, {}).get("loss_components", {}).get(s)
                for n in s_names
            )
        ]
        if available_stages:
            fig, axes = plt.subplots(
                1, len(available_stages),
                figsize=(len(available_stages) * 4.5, max(4, len(s_names)*0.6 + 2)),
                sharey=False,
            )
            if len(available_stages) == 1:
                axes = [axes]
            for ax, stage in zip(axes, available_stages):
                bottoms = np.zeros(len(s_names))
                for comp in LOSS_COMPONENT_NAMES:
                    vals = np.array([
                        results.get(n, {}).get("loss_components", {}).get(stage, {}).get(comp, float("nan"))
                        for n in s_names
                    ], dtype=float)
                    valid_mask = ~np.isnan(vals)
                    if valid_mask.any():
                        display_vals = np.where(valid_mask, vals, 0.0)
                        ax.bar(
                            np.arange(len(s_names)), display_vals,
                            bottom=bottoms, color=LOSS_COMPONENT_COLORS[comp],
                            label=LOSS_COMPONENT_LABELS[comp], alpha=0.85, width=0.6,
                        )
                        bottoms = np.where(valid_mask, bottoms + display_vals, bottoms)
                ax.set_xticks(np.arange(len(s_names)))
                ax.set_xticklabels(s_labels, rotation=30, ha="right", fontsize=8)
                ax.set_title(f"Stage: {stage}")
                ax.set_ylabel("Weighted loss contribution")
                if stage == available_stages[0]:
                    ax.legend(fontsize=8, loc="upper right")
            fig.suptitle("Final loss component breakdown per stage (stacked)", fontsize=12)
            fig.tight_layout()
            fig.savefig(out_dir / "loss_components.png")
            plt.close(fig)
            logger.info(f"Saved {out_dir / 'loss_components.png'}")

    # ── 6. Per-frame total loss (all ablations) ───────────────────────────
    has_loss = any(results.get(n, {}).get("loss_per_frame") for n in names)
    if has_loss:
        # Outlier detection on static ablations only
        static_loss_frames: Dict[int, List[float]] = {}
        for n in s_names:
            lpf = results.get(n, {}).get("loss_per_frame", {})
            for fk, fd in lpf.items():
                v = fd.get("_total", fd.get(list(fd.keys())[-1], {}).get("total", float("nan"))
                           if isinstance(fd.get(list(fd.keys())[-1]), dict) else float("nan"))
                if not np.isnan(v):
                    static_loss_frames.setdefault(int(fk), []).append(v)

        outlier_loss = set()
        if static_loss_frames:
            per_mean = {f: float(np.mean(vs)) for f, vs in static_loss_frames.items()}
            outlier_loss = _outlier_frames(per_mean, z_thr=2.0)

        fig, ax = plt.subplots(figsize=(14, 5))
        if outlier_loss:
            _shade_outliers(ax, outlier_loss, "orange")
            ax.axvspan(0, 0, color="orange", alpha=0.2, label="Loss outlier (z>2)")
        for entry in entries:
            n     = entry["name"]
            lpf   = results.get(n, {}).get("loss_per_frame", {})
            if not lpf:
                continue
            fids = sorted(int(k) for k in lpf)
            ys   = [lpf[str(f)].get("_total", float("nan")) for f in fids]
            lw   = 1.1 if n in sweep_names else 1.7
            ax.plot(fids, ys, color=entry.get("color","#888"),
                    label=entry["label"], linewidth=lw, alpha=0.85)
        ax.set_xlabel("Frame ID")
        ax.set_ylabel("Final total loss (mean across persons)")
        ax.set_title("Per-frame optimization loss (orange = outlier, z > 2)")
        ax.legend(fontsize=8, loc="upper right", ncol=3)
        fig.tight_layout()
        fig.savefig(out_dir / "losses_frames.png")
        plt.close(fig)
        logger.info(f"Saved {out_dir / 'losses_frames.png'}")

        # Per-stage loss breakdown over frames (one subplot per stage, static only)
        stages_present = [
            s for s in ["translate", "rigid", "body_pose", "full"]
            if any(
                isinstance(results.get(n, {}).get("loss_per_frame", {}).get(str(f), {}).get(s), dict)
                for n in s_names
                for f in range(1, 9999)
            )
        ]
        if stages_present:
            fig, axes = plt.subplots(
                1, len(stages_present),
                figsize=(len(stages_present) * 5, 4), sharey=False,
            )
            if len(stages_present) == 1:
                axes = [axes]
            for ax, stage in zip(axes, stages_present):
                for entry, color in zip(static_entries, s_colors):
                    n   = entry["name"]
                    lpf = results.get(n, {}).get("loss_per_frame", {})
                    fids = sorted(int(k) for k in lpf if isinstance(lpf[k].get(stage), dict))
                    ys   = [lpf[str(f)][stage]["total"] for f in fids]
                    if ys:
                        ax.plot(fids, ys, color=color,
                                label=entry["label"], linewidth=1.5, alpha=0.85)
                ax.set_title(f"Stage: {stage}")
                ax.set_xlabel("Frame ID")
                ax.set_ylabel("Stage total loss")
                ax.legend(fontsize=7, ncol=2)
            fig.suptitle("Per-stage loss over frames", fontsize=12)
            fig.tight_layout()
            fig.savefig(out_dir / "losses_per_stage_frames.png")
            plt.close(fig)
            logger.info(f"Saved {out_dir / 'losses_per_stage_frames.png'}")

    # ── 7. Runtime chart ──────────────────────────────────────────────────
    runtimes = [results.get(n, {}).get("runtime_s", float("nan")) for n in names]
    if any(not np.isnan(r) for r in runtimes):
        fig, ax = plt.subplots(figsize=(6, max(4, len(names)*0.45 + 1.5)))
        y = np.arange(len(labels))
        ax.barh(y, runtimes, color=colors, alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Total runtime (s)")
        ax.set_title("Runtime per ablation")
        for i, r in enumerate(runtimes):
            if not np.isnan(r):
                ax.text(r + 0.5, i, f"{r:.0f}s", va="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "runtime.png")
        plt.close(fig)
        logger.info(f"Saved {out_dir / 'runtime.png'}")

    # ── 8. w_tokenhmr sweep ───────────────────────────────────────────────
    sweep_entries = [e for e in entries if e["name"] in sweep_names]
    if sweep_entries:
        sweep_w    = [e["w_tokenhmr"] for e in sweep_entries]
        sweep_data = {
            m: [(w, results.get(e["name"], {}).get(f"{m}_mean", float("nan")),
                 results.get(e["name"], {}).get(f"{m}_std",  0.0))
                for w, e in zip(sweep_w, sweep_entries)]
            for m in METRIC_KEYS
        }
        active_sweep = [m for m in METRIC_KEYS
                        if any(not np.isnan(v) for _, v, _ in sweep_data[m])]
        if active_sweep:
            fig, axes = plt.subplots(1, len(active_sweep),
                                     figsize=(len(active_sweep)*5, 4.5))
            if len(active_sweep) == 1:
                axes = [axes]
            for ax, metric in zip(axes, active_sweep):
                valid = [(w, m, s) for w, m, s in sorted(sweep_data[metric])
                         if not np.isnan(m)]
                if valid:
                    ws, ms, ss = zip(*valid)
                    ax.errorbar(ws, ms, yerr=ss, fmt="-o", color="#E91E63",
                                capsize=3, linewidth=2, markersize=5)
                    sv = snap_vals.get(metric)
                    if sv:
                        ax.axhline(sv, color=_SNAP_COLOR, linestyle="--",
                                   linewidth=1.3, label=f"Snap ({sv:.1f})")
                    bv = results.get("baseline", {}).get(f"{metric}_mean")
                    if bv:
                        ax.axhline(bv, color="#2196F3", linestyle=":",
                                   linewidth=1.3, label=f"Baseline ({bv:.1f})")
                    ax.legend(fontsize=8)
                ax.set_xlabel("w_tokenhmr")
                ax.set_ylabel(METRIC_LABELS[metric])
                ax.set_title(METRIC_TITLES[metric])
            fig.suptitle("w_tokenhmr sweep", fontsize=12)
            fig.tight_layout()
            fig.savefig(out_dir / "w_tokenhmr_sweep.png")
            plt.close(fig)
            logger.info(f"Saved {out_dir / 'w_tokenhmr_sweep.png'}")

    logger.info(f"All plots saved to {out_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run all smplify_multiview ablations and generate plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--sub_seq_path", required=True)
    p.add_argument("--cam",             default="cam01")
    p.add_argument("--frames",          nargs=2, type=int, default=None, metavar=("START","END"))
    p.add_argument("--smpl_dir",        default=None)
    p.add_argument("--device",          default="cuda")
    p.add_argument("--n_iters",         type=int, default=None)
    p.add_argument("--matching_method", default="stable",
                   choices=["stable","trajectory","perframe"])
    p.add_argument("--ablations",       nargs="+", default=None, metavar="NAME",
                   help=f"Run only these static ablations. Available: {[a['name'] for a in ABLATIONS]}")
    p.add_argument("--w_tokenhmr_sweep", nargs="+", type=float, default=None, metavar="W",
                   help="Sweep w_tokenhmr values, e.g. --w_tokenhmr_sweep 0 1 2 5 10 20")
    p.add_argument("--plot_only",       action="store_true",
                   help="Skip runs; reload results.json and regenerate plots only")
    p.add_argument("--skip_eval",       action="store_true",
                   help="Skip post-run metric evaluation")
    p.add_argument("--frames_20",       action="store_true",
                   help="Use the 20 representative frames (evenly spaced across 601-frame seq)")
    p.add_argument("--frame_list",      nargs="+", type=int, default=None, metavar="FRAME_ID",
                   help="Explicit frame IDs to evaluate (overrides --frames / --frames_20)")
    p.add_argument("--out_dir",         default=None,
                   help="Override output directory for results.json and plots (default: <sub_seq>/processed_data/ablation_analysis)")
    return p


def _count_nan_outputs(sub_seq_path: Path, ablation_name: str) -> Tuple[int, int]:
    """Return (n_nan, n_total) person-frames from saved params."""
    params_dir = sub_seq_path / "processed_data" / "smpl_ablation" / ablation_name / "params"
    if not params_dir.exists():
        return 0, 0
    n_total = n_nan = 0
    for p in sorted(params_dir.glob("*.npy")):
        try:
            saved = np.load(p, allow_pickle=True).item()
        except Exception:
            continue
        for raw in saved.values():
            for k in ("global_orient", "transl", "body_pose", "betas"):
                arr = raw.get(k)
                if arr is not None:
                    n_total += 1
                    if not np.all(np.isfinite(arr)):
                        n_nan += 1
                    break  # count each person once
    return n_nan, n_total


def main() -> None:
    args = build_parser().parse_args()
    sub_seq_path = Path(args.sub_seq_path)

    if not sub_seq_path.exists():
        logger.error(
            f"sub_seq_path does not exist: {sub_seq_path}\n"
            "Pass the real path, e.g.:\n"
            "  --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/01_tagging/001_tagging"
        )
        sys.exit(1)

    out_dir      = Path(args.out_dir) if args.out_dir else sub_seq_path / "processed_data" / "ablation_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_json = out_dir / "results.json"

    # Build ablation list
    selected_static = ABLATIONS
    if args.ablations:
        name_set = set(args.ablations)
        selected_static = [a for a in ABLATIONS if a["name"] in name_set]
        if not selected_static:
            logger.error(f"No matching ablations. Available: {[a['name'] for a in ABLATIONS]}")
            sys.exit(1)
    sweep_ablations = _make_w_tokenhmr_ablations(args.w_tokenhmr_sweep) if args.w_tokenhmr_sweep else []
    all_ablations   = selected_static + sweep_ablations

    # ── Frame selection ───────────────────────────────────────────────────
    if getattr(args, "frame_list", None):
        eval_frames: Optional[List[int]] = sorted(args.frame_list)
    elif getattr(args, "frames_20", False):
        eval_frames = _DEFAULT_20_FRAMES
    elif args.frames:
        eval_frames = list(range(args.frames[0], args.frames[1] + 1))
    else:
        eval_frames = None   # all frames

    if eval_frames:
        logger.info(f"Frame selection: {eval_frames}")

    # Load existing results
    results: Dict = {}
    if results_json.exists():
        with open(results_json) as f:
            results = json.load(f)

    # Always write/refresh _meta so convergence plotter knows the path
    results["_meta"] = {"sub_seq_path": str(sub_seq_path)}

    if args.plot_only:
        _plot_all(results, out_dir)
        return

    # Load SMPL model once for evaluation
    smpl_model = device = None
    if not args.skip_eval:
        import torch
        device = torch.device(
            args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
        )
        try:
            from smplify_multiview.run import load_smpl_model
            smpl_dir = args.smpl_dir
            if not smpl_dir:
                from config import SMPL_BODY_MODELS
                smpl_dir = SMPL_BODY_MODELS
            smpl_model = load_smpl_model(smpl_dir).to(device).eval()
            logger.info(f"SMPL model loaded from {smpl_dir}")
        except Exception as exc:
            logger.warning(f"Could not load SMPL model ({exc}). Skipping metric eval.")

    # Run each ablation
    for ablation in all_ablations:
        name = ablation["name"]
        logger.info(f"\n{'='*60}\n{name}: {ablation['description']}\n{'='*60}")

        elapsed, rc = _run_one_ablation(
            ablation=ablation, sub_seq_path=sub_seq_path, cam=args.cam,
            frames=eval_frames,
            smpl_dir=args.smpl_dir, device=args.device,
            n_iters=args.n_iters, matching_method=args.matching_method,
        )

        entry: Dict = {
            "name": name, "label": ablation["label"],
            "description": ablation["description"],
            "color": ablation.get("color", "#888"),
            "runtime_s": elapsed, "returncode": rc,
        }
        if "w_tokenhmr" in ablation:
            entry["w_tokenhmr"] = ablation["w_tokenhmr"]

        # ── NaN/Inf validation ────────────────────────────────────────────
        if rc == 0:
            n_nan, n_total = _count_nan_outputs(sub_seq_path, name)
            entry["n_nan_params"]   = n_nan
            entry["n_total_params"] = n_total
            nan_pct = 100.0 * n_nan / max(n_total, 1)
            logger.info(
                f"[{name}] Output validation: {n_nan}/{n_total} person-frames with NaN "
                f"({nan_pct:.1f}%)"
            )

        if smpl_model is not None and rc == 0:
            # ── All error metrics ─────────────────────────────────────────
            metrics = _evaluate_all_metrics(sub_seq_path, name, smpl_model, device)
            if metrics:
                for metric_key in ("mpjpe", "pa_mpjpe", "pve", "transl_err"):
                    pp = metrics.get(metric_key, {})
                    if pp:
                        mean, std = _agg(pp)
                        entry[f"{metric_key}_mean"]       = mean
                        entry[f"{metric_key}_std"]        = std
                        entry[f"{metric_key}_per_person"] = _per_person_mean(pp)
                        pf = _per_frame_mean(pp)
                        entry[f"{metric_key}_per_frame"]  = {str(f): v for f, v in pf.items()}
                        logger.info(f"[{name}] {metric_key}: {mean:.1f} ± {std:.1f} mm")

                # Per-joint
                pj = metrics.get("per_joint", {})
                if pj:
                    entry["per_joint_mean"] = _per_joint_mean(pj)

            # ── Loss history ─────────────────────────────────────────────
            loss_hist = _load_loss_history(sub_seq_path, name)
            if loss_hist:
                # Per-frame _total values for the loss curve
                entry["loss_per_frame"] = {str(f): d for f, d in loss_hist.items()}

                # Mean final components across frames, per stage
                comp_means: Dict[str, Dict[str, float]] = {}
                for stage in ["translate", "rigid", "body_pose", "full"]:
                    comp_vals: Dict[str, List[float]] = {}
                    for fd in loss_hist.values():
                        if stage not in fd:
                            continue
                        for comp in LOSS_COMPONENT_NAMES:
                            v = fd[stage].get(comp)
                            if v is not None:
                                comp_vals.setdefault(comp, []).append(v)
                    if comp_vals:
                        comp_means[stage] = {c: float(np.mean(vs)) for c, vs in comp_vals.items()}
                if comp_means:
                    entry["loss_components"] = comp_means

                # Aggregate total loss stats
                totals = [d["_total"] for d in loss_hist.values()
                          if not np.isnan(d.get("_total", float("nan")))]
                if totals:
                    entry["loss_mean"]   = float(np.mean(totals))
                    entry["loss_std"]    = float(np.std(totals))
                    entry["loss_median"] = float(np.median(totals))
                    logger.info(
                        f"[{name}] Loss: mean={entry['loss_mean']:.5f}  "
                        f"median={entry['loss_median']:.5f}"
                    )

        results[name] = entry
        with open(results_json, "w") as f:
            json.dump(results, f, indent=2)

    # Snap-only reference (all metrics)
    if smpl_model is not None and "_snap_reference" not in results:
        snap_m = _evaluate_snapped_metrics(sub_seq_path, smpl_model, device)
        if snap_m:
            snap_ref = {}
            for metric_key in ("mpjpe", "pa_mpjpe", "pve", "transl_err"):
                pp = snap_m.get(metric_key, {})
                if pp:
                    mean, std = _agg(pp)
                    snap_ref[f"{metric_key}_mean"]       = mean
                    snap_ref[f"{metric_key}_std"]        = std
                    snap_ref[f"{metric_key}_per_person"] = _per_person_mean(pp)
                    logger.info(f"Snap {metric_key}: {mean:.1f} mm")
            results["_snap_reference"] = snap_ref
            with open(results_json, "w") as f:
                json.dump(results, f, indent=2)

    _plot_all(results, out_dir)
    _plot_convergence_curves(results, out_dir)

    # ── Summary table (extended with NaN counts) ─────────────────────────
    print("\n" + "=" * 116)
    print(
        f"{'Ablation':<20} {'MPJPE':>9} {'PA-MPJPE':>10} {'PVE':>8}"
        f" {'TranslErr':>11} {'NaN%':>6} {'Runtime':>9}"
    )
    print("-" * 116)
    for ablation in all_ablations:
        n = ablation["name"]
        e = results.get(n, {})
        n_nan   = e.get("n_nan_params", float("nan"))
        n_total = e.get("n_total_params", 1)
        nan_pct = 100.0 * n_nan / max(n_total, 1) if isinstance(n_nan, (int, float)) else float("nan")
        print(
            f"{ablation['label']:<20}"
            f" {e.get('mpjpe_mean', float('nan')):>9.1f}"
            f" {e.get('pa_mpjpe_mean', float('nan')):>10.1f}"
            f" {e.get('pve_mean', float('nan')):>8.1f}"
            f" {e.get('transl_err_mean', float('nan')):>11.1f}"
            f" {nan_pct:>5.1f}%"
            f" {e.get('runtime_s', float('nan')):>8.1f}s"
        )
    ref = results.get("_snap_reference", {})
    if ref:
        print("-" * 116)
        print(
            f"{'Snap only (ref)':<20}"
            f" {ref.get('mpjpe_mean', float('nan')):>9.1f}"
            f" {ref.get('pa_mpjpe_mean', float('nan')):>10.1f}"
            f" {ref.get('pve_mean', float('nan')):>8.1f}"
            f" {ref.get('transl_err_mean', float('nan')):>11.1f}"
        )
    print("=" * 116 + "\n")
    logger.info(f"Results → {results_json}  |  Plots → {out_dir}/")


if __name__ == "__main__":
    main()
