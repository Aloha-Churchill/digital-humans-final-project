#!/usr/bin/env python3
"""
plot_metrics.py
===============
Compute MVE, MPJPE, and PA-MPJPE for TokenHMR track, snapped, and refined SMPL
predictions versus EgoHumans GT, then produce:

  1. overall_errors.png: bar chart (mean ± std) for all methods
  2. perframe_errors.png: per-frame line plot for all three metrics

Usage:
    cd /home/aloha/eth/digital_humans
    python -m error_metrics.plot_metrics \\
        --sub_seq_path /media/aloha/.../001_tagging

Optional:
    --frames 1 200          Only evaluate frames 1–200 (inclusive)
    --max_dist 0.5          Centroid-match threshold for track method (metres)
    --methods track snapped refined
    --out_dir <dir>         Save plots here (default: <sub_seq_path>/processed_data/error_metrics)
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SMPL_PKL  = Path(__file__).resolve().parent / "SMPL_NEUTRAL.pkl"

sys.path.insert(0, str(_REPO_ROOT / "visualization"))

from loaders.smpl_loader          import load_smpl
from loaders.smpl_track_loader    import load_smpl_track
from loaders.smpl_snapped_loader  import load_smpl_snapped
from loaders.smpl_refined_loader  import load_smpl_refined
from loaders.smpl_ablation_loader import load_smpl_ablation
from utils.matching               import match_by_centroid


def _load_translate_only(sub_seq_path, frame_id):
    return load_smpl_ablation(sub_seq_path, frame_id, "translate_only")


def _load_smpl_tokenhmr_matched(sub_seq_path, frame_id):
    path = Path(sub_seq_path) / "processed_data" / "smpl_tokenhmr_matched" / f"{frame_id:05d}.npy"
    try:
        data = np.load(path, allow_pickle=True).item()
        return {p: {k: np.array(v, dtype=np.float32) if isinstance(v, np.ndarray) else v
                    for k, v in params.items()} for p, params in data.items()}
    except Exception:
        return {}


# ─── SMPL joint regressor ────────────────────────────────────────────────────

_J_REG: np.ndarray | None = None

def _joint_regressor() -> np.ndarray:
    global _J_REG
    if _J_REG is None:
        import smplx
        model = smplx.create(str(_SMPL_PKL), model_type="smpl")
        _J_REG = model.J_regressor.detach().cpu().numpy()  # (24, 6890)
    return _J_REG


def _joints(vertices: np.ndarray) -> np.ndarray:
    """(6890, 3) → (24, 3) via SMPL joint regressor."""
    return _joint_regressor() @ vertices


# ─── Metrics ─────────────────────────────────────────────────────────────────

def calc_mve(v_gt: np.ndarray, v_pred: np.ndarray) -> float:
    return float(np.linalg.norm(v_gt - v_pred, axis=1).mean()) * 1000  # mm

def calc_mpjpe(j_gt: np.ndarray, j_pred: np.ndarray) -> float:
    return float(np.linalg.norm(j_gt - j_pred, axis=1).mean()) * 1000  # mm

def calc_pa_mpjpe(j_gt: np.ndarray, j_pred: np.ndarray) -> float | None:
    """Scaled Procrustes alignment (Umeyama), then MPJPE in mm. Returns None on SVD failure."""
    eps = 1e-8
    gt   = j_gt   - j_gt.mean(axis=0)
    pred = j_pred - j_pred.mean(axis=0)

    gt_norm   = np.linalg.norm(gt)   + eps
    pred_norm = np.linalg.norm(pred) + eps

    H = (pred / pred_norm).T @ (gt / gt_norm)
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return None

    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        S[-1]     *= -1
        R = Vt.T @ U.T

    s       = S.sum() * (gt_norm / pred_norm)
    aligned = s * (pred @ R)
    return float(np.linalg.norm(aligned - gt, axis=1).mean()) * 1000  # mm


# ─── Method config ───────────────────────────────────────────────────────────

METHOD_ORDER = ["track", "snapped", "translate_only", "refined"]

METHOD_CONFIG = {
    "track": {
        "label":    "TokenHMR (track)",
        "subdir":   "smpl_tokenhmr_matched",
        "loader":   _load_smpl_tokenhmr_matched,
        "matching": "name",
        "color":    "#1f77b4",   # blue
    },
    "snapped": {
        "label":    "Snapped",
        "subdir":   "smpl_snapped",
        "loader":   load_smpl_snapped,
        "matching": "name",
        "color":    "#f5a623",   # yellow-orange
    },
    "translate_only": {
        "label":    "Translate only",
        "subdir":   "smpl_ablation/translate_only",
        "loader":   _load_translate_only,
        "matching": "name",
        "color":    "#f5a623",   # yellow-orange
    },
    "refined": {
        "label":    "Refined",
        "subdir":   "smpl_refined",
        "loader":   load_smpl_refined,
        "matching": "name",
        "color":    "#2ca02c",   # green
    },
}


# ─── Matching ────────────────────────────────────────────────────────────────

def _match_by_name(gt_data: dict, pred_data: dict) -> list[tuple[str, str]]:
    return [(n, n) for n in sorted(gt_data) if n in pred_data]


# ─── Frame discovery ─────────────────────────────────────────────────────────

def discover_frames(sub_seq_path: Path, subdir: str) -> list[int]:
    gt_dir   = sub_seq_path / "processed_data" / "smpl"
    pred_dir = sub_seq_path / "processed_data" / subdir
    if not gt_dir.exists() or not pred_dir.exists():
        return []
    gt_frames   = {int(p.stem) for p in gt_dir.glob("*.npy")}
    pred_frames = {int(p.stem) for p in pred_dir.glob("*.npy")}
    return sorted(gt_frames & pred_frames)


# ─── Evaluation ──────────────────────────────────────────────────────────────

def evaluate_method(
    method_key:   str,
    sub_seq_path: Path,
    frames:       list[int],
    max_dist:     float,
    max_mve:      float | None = None,
) -> tuple[dict[str, list[float]], dict[int, dict[str, float]]]:
    """
    Returns:
        overall:    {metric: [per-person-frame values]}  (for bar chart)
        per_frame:  {frame_id: {metric: mean across persons}}  (for line plot)
    max_mve: if set, skip person-frames where MVE (mm) exceeds this threshold.
    """
    cfg        = METHOD_CONFIG[method_key]
    loader     = cfg["loader"]
    match_mode = cfg["matching"]
    overall: dict[str, list[float]] = defaultdict(list)
    per_frame: dict[int, dict[str, float]] = {}
    n_filtered = 0

    for frame_id in frames:
        gt_data   = load_smpl(sub_seq_path, frame_id)
        pred_data = loader(sub_seq_path, frame_id)
        if not gt_data or not pred_data:
            continue

        if match_mode == "centroid":
            pairs = [(g, p) for g, p, _ in
                     match_by_centroid(gt_data, pred_data, max_dist=max_dist)]
        else:
            pairs = _match_by_name(gt_data, pred_data)

        if not pairs:
            continue

        frame_mve, frame_mpjpe, frame_pa = [], [], []
        for gt_name, pred_name in pairs:
            v_gt   = np.array(gt_data[gt_name]["vertices"],    dtype=np.float32)
            v_pred = np.array(pred_data[pred_name]["vertices"], dtype=np.float32)
            if np.any(~np.isfinite(v_pred)) or np.any(~np.isfinite(v_gt)):
                continue
            j_gt   = _joints(v_gt)
            j_pred = _joints(v_pred)

            mve      = calc_mve(v_gt, v_pred)
            if max_mve is not None and mve > max_mve:
                n_filtered += 1
                continue
            mpjpe    = calc_mpjpe(j_gt, j_pred)
            pa_mpjpe = calc_pa_mpjpe(j_gt, j_pred)

            overall["mve"].append(mve)
            overall["mpjpe"].append(mpjpe)
            frame_mve.append(mve)
            frame_mpjpe.append(mpjpe)
            if pa_mpjpe is not None:
                overall["pa_mpjpe"].append(pa_mpjpe)
                frame_pa.append(pa_mpjpe)

        if frame_mve:
            per_frame[frame_id] = {
                "mve":      float(np.mean(frame_mve)),
                "mpjpe":    float(np.mean(frame_mpjpe)),
                "pa_mpjpe": float(np.mean(frame_pa)) if frame_pa else float("nan"),
            }

    if n_filtered:
        print(f"  [{cfg['label']}] Outlier filter (>{max_mve:.0f}mm MVE): removed {n_filtered} person-frames")
    return dict(overall), per_frame


# ─── Plots ───────────────────────────────────────────────────────────────────

def plot_overall(method_results: dict[str, dict], out_path: Path) -> None:
    metrics   = [("mve", "MVE"), ("mpjpe", "MPJPE"), ("pa_mpjpe", "PA-MPJPE")]
    available = [k for k in METHOD_ORDER
                 if k in method_results and method_results[k].get("mve")]

    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 5))
    fig.suptitle("Mean Errors with Standard Deviation", fontsize=13)

    x = np.arange(len(available))
    for ax, (metric_key, metric_label) in zip(axes, metrics):
        means, stds, colors, labels = [], [], [], []
        for k in available:
            vals = np.array(method_results[k].get(metric_key, []))
            means.append(vals.mean() if len(vals) else 0.0)
            stds.append(vals.std()   if len(vals) else 0.0)
            colors.append(METHOD_CONFIG[k]["color"])
            labels.append(METHOD_CONFIG[k]["label"])

        ax.bar(x, means, width=0.6, color=colors, zorder=3)
        ax.errorbar(x, means, yerr=stds, fmt="none", color="black",
                    capsize=5, linewidth=1.5, zorder=4)
        ax.set_title(metric_label, fontsize=12)
        ax.set_ylabel("Error (mm)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
        ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {out_path}")
    plt.close(fig)


def plot_perframe(per_frame_results: dict[str, dict], out_path: Path) -> None:
    metrics   = [("mve", "MVE (mm)"), ("mpjpe", "MPJPE (mm)"), ("pa_mpjpe", "PA-MPJPE (mm)")]
    available = [k for k in METHOD_ORDER
                 if k in per_frame_results and per_frame_results[k]]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle("Per-Frame Errors", fontsize=13)

    for ax, (metric_key, metric_label) in zip(axes, metrics):
        for k in available:
            pf = per_frame_results[k]
            frames = sorted(pf.keys())
            vals   = [pf[f][metric_key] for f in frames]
            ax.plot(frames, vals,
                    color=METHOD_CONFIG[k]["color"],
                    label=METHOD_CONFIG[k]["label"],
                    linewidth=0.8, alpha=0.85)
        ax.set_ylabel(metric_label)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Frame")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {out_path}")
    plt.close(fig)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sub_seq_path", required=True,
                        help="Path to EgoHumans sub-sequence root")
    parser.add_argument("--frames", nargs=2, type=int, metavar=("START", "END"),
                        help="Only evaluate frame IDs in [START, END] inclusive")
    parser.add_argument("--frame_list", nargs="+", type=int, metavar="FRAME_ID",
                        help="Evaluate only these specific frame IDs (applied to all methods)")
    parser.add_argument("--max_dist", type=float, default=0.5,
                        help="Centroid-match threshold for track method (metres, default 0.5)")
    parser.add_argument("--max_mve", type=float, default=None,
                        help="Outlier filter: skip person-frames with MVE > this value (mm). "
                             "Useful to exclude optimizer-diverged frames (e.g. --max_mve 1000)")
    parser.add_argument("--methods", nargs="+",
                        default=["track", "translate_only", "refined"],
                        choices=list(METHOD_CONFIG),
                        help="Which methods to include (default: all three)")
    parser.add_argument("--out_dir", default=None,
                        help="Directory for output plots "
                             "(default: <sub_seq_path>/processed_data/error_metrics)")
    args = parser.parse_args()

    sub_seq_path = Path(args.sub_seq_path)
    if not sub_seq_path.exists():
        sys.exit(f"ERROR: path not found: {sub_seq_path}")

    out_dir = Path(args.out_dir) if args.out_dir else \
              sub_seq_path / "processed_data" / "error_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading SMPL joint regressor ...")
    _joint_regressor()

    method_results:   dict[str, dict] = {}
    per_frame_results: dict[str, dict] = {}

    for method_key in args.methods:
        cfg    = METHOD_CONFIG[method_key]
        frames = discover_frames(sub_seq_path, cfg["subdir"])

        if args.frame_list:
            keep = set(args.frame_list)
            frames = [f for f in frames if f in keep]
        elif args.frames:
            lo, hi = args.frames
            frames = [f for f in frames if lo <= f <= hi]

        if not frames:
            print(f"[{cfg['label']}] No frames found. Skipping.")
            continue

        print(f"[{cfg['label']}] Evaluating {len(frames)} frames ...")
        overall, per_frame = evaluate_method(method_key, sub_seq_path, frames, args.max_dist, args.max_mve)

        if not overall.get("mve"):
            print(f"[{cfg['label']}] No matched pairs. Skipping.")
            continue

        for metric, vals in overall.items():
            arr = np.array(vals)
            print(f"  {metric:12s}: {arr.mean():6.1f} ± {arr.std():.1f} mm  (n={len(vals)})")

        method_results[method_key]    = overall
        per_frame_results[method_key] = per_frame

    if not method_results:
        sys.exit("No results to plot.")

    plot_overall(method_results,   out_dir / "overall_errors.png")
    plot_perframe(per_frame_results, out_dir / "perframe_errors.png")


if __name__ == "__main__":
    main()
