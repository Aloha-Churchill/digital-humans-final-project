"""Centroid-proximity matching between GT SMPL and predicted meshes."""
import numpy as np


def match_by_centroid(
    gt_data: dict,
    pred_data: dict,
    max_dist: float = 0.5,
) -> list[tuple[str, str, float]]:
    """
    Greedy centroid-proximity matching (GT → prediction).

    Returns list of (gt_name, pred_name, centroid_dist_metres).
    GT persons with no prediction within max_dist are skipped.
    Each prediction is matched at most once (greedy nearest-neighbour, sorted
    by GT name for determinism).
    """
    gt_centroids   = {n: d["vertices"].mean(axis=0) for n, d in gt_data.items()}
    pred_centroids = {n: d["vertices"].mean(axis=0) for n, d in pred_data.items()}

    if not pred_centroids:
        return []

    pred_names   = list(pred_centroids.keys())
    matched_pred = set()
    pairs: list[tuple[str, str, float]] = []

    for gt_name in sorted(gt_centroids.keys()):
        best_name, best_dist = None, float("inf")
        for pn in pred_names:
            if pn in matched_pred:
                continue
            d = float(np.linalg.norm(gt_centroids[gt_name] - pred_centroids[pn]))
            if d < best_dist:
                best_dist, best_name = d, pn
        if best_name is not None and best_dist <= max_dist:
            pairs.append((gt_name, best_name, best_dist))
            matched_pred.add(best_name)

    return pairs
