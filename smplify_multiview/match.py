"""
Track → EgoHumans person matching utilities.

Three levels of matching are provided:

  Per-frame (fast, may flip):
      match_tracks_to_persons(): greedy nearest-neighbour per frame.

  Sequence-level stable (majority vote):
      build_sequence_track_mapping(): majority-vote across all frames,
      then a one-to-one greedy assignment by vote count.  Each track keeps
      the same person across the entire sub-sequence.

  Sequence-level trajectory (velocity correlation):
      build_trajectory_track_mapping(): compares each PHALP track's full
      displacement history against known Aria head trajectories.  Handles
      ID swaps naturally by allowing temporally non-overlapping tracks to
      share the same aria assignment.

Pelvis positions are extracted from the PHALP `3d_joints` array stored
inside the track pkl (joint index 0 = SMPL pelvis, camera space) and
converted to world space via COLMAP R/t; no SMPL model forward pass
is required for matching.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np

logger = logging.getLogger(__name__)

_POSES3D_DIR = Path("processed_data") / "poses3d"


# ─────────────────────────────────────────────────────────────────────────────
# GT helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_gt_pelvis(sub_seq_path: Path, frame_id: int) -> Dict[str, np.ndarray]:
    """
    Return {person_name: (3,) world-space pelvis} from poses3d.
    Pelvis = mean of COCO-17 L_hip (11) and R_hip (12).
    """
    path = sub_seq_path / _POSES3D_DIR / f"{frame_id:05d}.npy"
    try:
        gt = np.load(path, allow_pickle=True).item()
    except Exception:
        return {}
    return {
        name: (kpts[11, :3] + kpts[12, :3]) / 2.0
        for name, kpts in gt.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# Track pelvis extraction from pkl (no SMPL model required)
# ─────────────────────────────────────────────────────────────────────────────

def get_track_pelvis_from_pkl_frame(
    frame_data: dict,
    R_wc: np.ndarray,     # (3,3) world→cam  (COLMAP convention)
    t_wc: np.ndarray,     # (3,) world→cam translation
    fx_colmap: float,     # real camera focal length (pixels)
    img_max_dim: int,     # max(width, height) of the camera image
) -> Dict[str, np.ndarray]:
    """
    Extract world-space pelvis approximations for each track in one frame.

    Uses PHALP's `camera` field (cam_t_virt) as a pelvis proxy.  The virtual
    camera convention in PHALP/TokenHMR uses a virtual focal length:
        f_virtual = (5000 / 256) * img_max_dim
    The Z component of cam_t_virt is in virtual-focal-length units; X and Y
    are already in the right relative units and need no scaling.  Convert:
        cam_t_real = [ct[0], ct[1], ct[2] * (fx_colmap / f_virtual)]
        pelvis_world = R_wc.T @ (cam_t_real - t_wc)

    Returns {track_key: np.ndarray(3,)}; empty dict if data missing.
    """
    camera_list = frame_data.get("camera", [])
    tracked_ids = frame_data.get("tracked_ids", [])
    if not camera_list or not tracked_ids:
        return {}

    f_virtual = (5000.0 / 256.0) * float(img_max_dim)
    scale = fx_colmap / f_virtual

    R = np.array(R_wc, dtype=np.float64)
    t = np.array(t_wc, dtype=np.float64)

    result: Dict[str, np.ndarray] = {}
    for tid, ct in zip(tracked_ids, camera_list):
        ct = np.array(ct, dtype=np.float64).flatten()
        if len(ct) < 3:
            continue
        cam_t_real = np.array([ct[0], ct[1], ct[2] * scale])
        pelvis_world = R.T @ (cam_t_real - t)
        result[f"track_{tid}"] = pelvis_world.astype(np.float32)

    return result


def load_track_pelvis_for_frame(
    sub_seq_path: Path,
    cam_name: str,
    frame_id: int,
    cam_R_wc: np.ndarray,
    cam_t_wc: np.ndarray,
    fx_colmap: float,
    img_max_dim: int,
    _pkl_cache: dict,
) -> Dict[str, np.ndarray]:
    """
    Load pelvis positions for one frame from the track pkl.
    Caches the pkl in `_pkl_cache` (pass a persistent dict across calls).
    """
    cache_key = str(sub_seq_path / cam_name)
    if cache_key not in _pkl_cache:
        pkl_path = sub_seq_path / "tokenhmr_track" / cam_name / "results" / "demo_images.pkl"
        if not pkl_path.exists():
            return {}
        _pkl_cache[cache_key] = joblib.load(pkl_path)

    pkl = _pkl_cache[cache_key]
    frame_data = None
    for k, v in pkl.items():
        try:
            if int(Path(k).stem) == frame_id:
                frame_data = v
                break
        except ValueError:
            pass

    if frame_data is None:
        return {}

    return get_track_pelvis_from_pkl_frame(frame_data, cam_R_wc, cam_t_wc, fx_colmap, img_max_dim)


# ─────────────────────────────────────────────────────────────────────────────
# Track deduplication
# ─────────────────────────────────────────────────────────────────────────────

def _deduplicate_track_positions(
    pred_positions: Dict[str, np.ndarray],
    dist_threshold: float = 0.5,
) -> Dict[str, np.ndarray]:
    """
    Remove near-duplicate tracks whose world-space pelvis positions are within
    *dist_threshold* metres of each other.

    When PHALP creates two tracklets for the same physical person (e.g. after a
    brief occlusion), both end up at almost the same world position.  Keeping
    both would cause the one-to-one Aria assignment to drop one of them anyway,
    but it also wastes optimisation time and can mislead the sequence-level
    majority vote.  This function prunes duplicates early.

    Tracks are processed in sorted order (stable IDs are lexicographically
    smaller); the first one in sort order wins.

    Returns a filtered copy of pred_positions (no mutation of the input).
    """
    keys = sorted(pred_positions.keys())
    keep: Dict[str, np.ndarray] = {}
    for k in keys:
        pos = np.asarray(pred_positions[k], dtype=np.float64)
        is_dup = False
        for k2, pos2 in keep.items():
            if float(np.linalg.norm(pos - pos2)) < dist_threshold:
                logger.info(
                    f"[dedup] Dropping {k} as duplicate of {k2} "
                    f"(dist={np.linalg.norm(pos - pos2):.3f} m < {dist_threshold} m)"
                )
                is_dup = True
                break
        if not is_dup:
            keep[k] = pos
    return keep


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame matching
# ─────────────────────────────────────────────────────────────────────────────

def match_tracks_to_persons(
    pred_positions: Dict[str, np.ndarray],   # {track_key: (3,) world pelvis}
    sub_seq_path: Path,
    frame_id: int,
    max_dist: float = 3.0,
    dedup_dist: float = 0.5,
    excluded_persons: Optional[set] = None,
) -> Dict[str, Optional[str]]:
    """
    Greedy nearest-neighbour matching for one frame.

    pred_positions can come from either:
      - load_tokenhmr_smpl_params()['transl']  (after cam_params_to_world)
      - load_track_pelvis_for_frame()          (faster, from 3d_joints)

    Duplicate tracks (pelvis within *dedup_dist* metres of each other) are
    pruned before matching so a single person cannot absorb two tracks.

    excluded_persons: set of person names already claimed by stable-mapping
        assignments that survived per-frame validation; these are skipped
        during fallback matching so they can't be double-assigned.

    Returns {track_key: person_name_or_None}.
    """
    gt_pos = get_gt_pelvis(sub_seq_path, frame_id)
    if not gt_pos:
        logger.warning(f"[match] poses3d not found for frame {frame_id}.")
        return {k: None for k in pred_positions}

    excluded = excluded_persons or set()

    # Remove near-duplicate tracks before matching (Issue #3).
    deduped = _deduplicate_track_positions(pred_positions, dist_threshold=dedup_dist)
    # Tracks that were pruned as duplicates map to None.
    pruned_keys = set(pred_positions.keys()) - set(deduped.keys())

    used: set = set(excluded)   # seed with already-claimed persons
    mapping: Dict[str, Optional[str]] = {k: None for k in pruned_keys}

    for track_key in sorted(deduped.keys()):
        pred_p = np.asarray(deduped[track_key], dtype=np.float64)
        best_name: Optional[str] = None
        best_dist = float("inf")

        # Log full distance table for this track
        dist_table = {}
        for name, gp in gt_pos.items():
            d = float(np.linalg.norm(pred_p - gp))
            dist_table[name] = d
            if name not in used and d < best_dist:
                best_dist = d
                best_name = name

        dist_str = "  ".join(
            f"{n}={'*' if n in used else ''}{d:.2f}m"
            for n, d in sorted(dist_table.items())
        )
        logger.info(f"[match] frame {frame_id} {track_key} distances: {dist_str}")

        if best_name is not None and best_dist < max_dist:
            mapping[track_key] = best_name
            used.add(best_name)
            logger.info(f"[match] {track_key} → {best_name}  (dist={best_dist:.2f}m)")
        else:
            mapping[track_key] = None
            logger.warning(
                f"[match] {track_key}: no GT within {max_dist}m "
                f"(nearest={best_dist:.2f}m)"
            )

    return mapping


# ─────────────────────────────────────────────────────────────────────────────
# Sequence-level stable matching
# ─────────────────────────────────────────────────────────────────────────────

def build_sequence_track_mapping(
    sub_seq_path: Path,
    cam_name: str,
    frames: List[int],
    cam_R_wc: np.ndarray,   # (3,3) world→cam for the primary camera
    cam_t_wc: np.ndarray,   # (3,) world→cam translation
    fx_colmap: float,        # real focal length (pixels)
    img_max_dim: int,        # max(width, height) of the camera image
    max_dist: float = 2.5,
) -> Tuple[Dict[str, Optional[str]], Dict[int, Dict[str, Optional[str]]]]:
    """
    Build a stable, temporally-consistent track_key → person_name mapping
    by accumulating per-frame votes across the sequence.

    Uses PHALP cam_t_virt → world-space pelvis conversion (no SMPL model needed).

    Returns:
        stable_mapping:    {track_key: person_name or None}
        per_frame_matches: {frame_id: {track_key: person_name or None}}
    """
    _pkl_cache: dict = {}
    votes: Dict[str, Counter] = defaultdict(Counter)
    per_frame_matches: Dict[int, Dict[str, Optional[str]]] = {}
    all_track_keys: set = set()

    logger.info(f"[seq-match] Voting over {len(frames)} frames for camera {cam_name} ...")

    for frame_id in frames:
        gt_pos = get_gt_pelvis(sub_seq_path, frame_id)
        if not gt_pos:
            continue

        pred_pos = load_track_pelvis_for_frame(
            sub_seq_path, cam_name, frame_id, cam_R_wc, cam_t_wc,
            fx_colmap, img_max_dim, _pkl_cache
        )
        if not pred_pos:
            continue

        all_track_keys.update(pred_pos.keys())

        # Remove near-duplicate tracks before voting (Issue #3).
        deduped_pos = _deduplicate_track_positions(pred_pos)
        pruned_keys_vote = pred_pos.keys() - deduped_pos.keys()

        # Greedy frame-level match
        used: set = set()
        frame_map: Dict[str, Optional[str]] = {k: None for k in pruned_keys_vote}

        for tk in sorted(deduped_pos.keys()):
            best_name, best_dist = None, float("inf")
            for name, gp in gt_pos.items():
                if name in used:
                    continue
                d = float(np.linalg.norm(deduped_pos[tk] - gp))
                if d < best_dist:
                    best_dist = d
                    best_name = name

            if best_name is not None and best_dist < max_dist:
                frame_map[tk] = best_name
                used.add(best_name)
                votes[tk][best_name] += 1
            else:
                frame_map[tk] = None

        per_frame_matches[frame_id] = frame_map

    # ── Stable assignment: greedy by total vote count (descending) ────────
    stable_mapping: Dict[str, Optional[str]] = {}
    used_persons: set = set()

    for tk in sorted(votes.keys(), key=lambda k: -sum(votes[k].values())):
        counter = votes[tk]
        total = sum(counter.values())
        assigned = None
        for person_name, count in counter.most_common():
            if person_name not in used_persons:
                assigned = person_name
                used_persons.add(person_name)
                logger.info(
                    f"[seq-match] {tk} → {person_name}  "
                    f"({count}/{total} frames = {100*count//total}%)"
                )
                # Report any frames that voted differently
                minority_votes = {p: c for p, c in counter.items() if p != person_name}
                if minority_votes:
                    logger.info(
                        f"           minority votes: "
                        + ", ".join(f"{p}:{c}" for p, c in minority_votes.items())
                    )
                break
        if assigned is None:
            logger.warning(f"[seq-match] {tk}: all candidates claimed. Unmatched.")
        stable_mapping[tk] = assigned

    for tk in all_track_keys - set(stable_mapping.keys()):
        stable_mapping[tk] = None
        logger.warning(f"[seq-match] {tk}: never in voting window. Unmatched.")

    logger.info(f"[seq-match] Final stable mapping: {stable_mapping}")
    return stable_mapping, per_frame_matches


# ─────────────────────────────────────────────────────────────────────────────
# Persist / load stable mapping
# ─────────────────────────────────────────────────────────────────────────────

def save_stable_mapping(
    stable_mapping: Dict[str, Optional[str]],
    sub_seq_path: Path,
    cam_name: str,
    method: str = "stable",
) -> Path:
    """Save stable mapping to JSON for reuse / inspection."""
    out_dir = sub_seq_path / "processed_data" / "track_mapping"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cam_name}_mapping_{method}.json"
    with open(out_path, "w") as f:
        json.dump(stable_mapping, f, indent=2)
    logger.info(f"[seq-match] Saved {method} mapping → {out_path}")
    return out_path


def load_stable_mapping(
    sub_seq_path: Path,
    cam_name: str,
    method: str = "stable",
) -> Optional[Dict[str, Optional[str]]]:
    """Load a previously saved stable mapping, or return None if not found."""
    path = sub_seq_path / "processed_data" / "track_mapping" / f"{cam_name}_mapping_{method}.json"
    if not path.exists():
        # Legacy fallback: old files had no method suffix
        legacy = sub_seq_path / "processed_data" / "track_mapping" / f"{cam_name}_mapping.json"
        if legacy.exists() and method == "stable":
            path = legacy
        else:
            return None
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Sequence-level trajectory matching
# ─────────────────────────────────────────────────────────────────────────────

def build_trajectory_track_mapping(
    sub_seq_path:      Path,
    cam_name:          str,
    frames:            List[int],
    cam_R_wc:          np.ndarray,
    cam_t_wc:          np.ndarray,
    fx_colmap:         float,
    img_max_dim:       int,
    aria_trajectories: Dict[str, Dict[int, np.ndarray]],  # {aria: {frame: (3,) head pos}}
    max_mean_dist:     float = 2.5,
) -> Tuple[Dict[str, Optional[str]], Dict[int, Dict[str, Optional[str]]]]:
    """
    Build a stable track→aria mapping using trajectory velocity correlation.

    Unlike majority-vote, this treats each PHALP track as a continuous entity
    and scores it against each known Aria head trajectory by comparing
    frame-to-frame displacement vectors.  Displacement comparison is immune
    to the constant pelvis–head offset, so mismatches are caught even when
    two people are close together.

    Temporally non-overlapping tracks (e.g. after a PHALP ID swap) may both
    be assigned to the same aria person as long as they do not coexist in any
    frame. This is the correct behaviour for ID-swap recovery.

    Args:
        aria_trajectories:
            {aria_name: {frame_id: (3,) world-space head position}}
            Load with _load_aria_trajectories() in run.py; only arias that
            have per-frame calib files are included.

    Returns:
        stable_mapping:    {track_key: person_name or None}
        per_frame_matches: {frame_id: {track_key: person_name or None}}
    """
    _pkl_cache: dict = {}

    # ── Step 1: collect full pelvis trajectories for every track ──────────
    track_trajectories: Dict[str, Dict[int, np.ndarray]] = defaultdict(dict)
    per_frame_track_pos: Dict[int, Dict[str, np.ndarray]] = {}
    all_track_keys: set = set()

    logger.info(
        f"[traj-match] Collecting trajectories over {len(frames)} frames "
        f"for camera {cam_name} ..."
    )

    for frame_id in frames:
        pred_pos = load_track_pelvis_for_frame(
            sub_seq_path, cam_name, frame_id, cam_R_wc, cam_t_wc,
            fx_colmap, img_max_dim, _pkl_cache,
        )
        if not pred_pos:
            continue
        deduped = _deduplicate_track_positions(pred_pos)
        per_frame_track_pos[frame_id] = deduped
        for tk, pos in deduped.items():
            track_trajectories[tk][frame_id] = np.array(pos, dtype=np.float64)
            all_track_keys.add(tk)

    if not track_trajectories:
        logger.warning("[traj-match] No track trajectories found.")
        return {}, {}

    logger.info(
        f"[traj-match] Found {len(track_trajectories)} tracks across "
        f"{len(per_frame_track_pos)} frames.  "
        f"Arias: {list(aria_trajectories.keys())}"
    )

    # ── Step 2: compute pairwise similarity scores ────────────────────────
    # score(track_k, aria_i) = mean squared velocity difference (lower = better)
    # Falls back to mean squared position distance for short / stationary tracks.
    scores: Dict[Tuple[str, str], float] = {}

    for tk, track_traj in track_trajectories.items():
        track_frames = sorted(track_traj.keys())

        for aria_name, aria_traj in aria_trajectories.items():
            common = sorted(set(track_frames) & set(aria_traj.keys()))

            if not common:
                scores[(tk, aria_name)] = float("inf")
                continue

            # Velocity similarity on consecutive-frame pairs only
            vel_sq: List[float] = []
            for i in range(1, len(common)):
                f0, f1 = common[i - 1], common[i]
                if f1 - f0 != 1:
                    continue
                d_track = track_traj[f1]  - track_traj[f0]
                d_aria  = aria_traj[f1]   - aria_traj[f0]
                vel_sq.append(float(np.sum((d_track - d_aria) ** 2)))

            pos_dists = [
                float(np.linalg.norm(track_traj[f] - aria_traj[f]))
                for f in common
            ]
            mean_pos = float(np.mean(pos_dists))

            if vel_sq:
                # Velocity is primary; position distance breaks ties
                scores[(tk, aria_name)] = float(np.mean(vel_sq)) + 0.1 * mean_pos ** 2
            else:
                # No consecutive pairs; short or sporadic track; use position only
                scores[(tk, aria_name)] = mean_pos ** 2

    # ── Step 3: greedy one-to-one assignment with temporal non-overlap ────
    # Sorted ascending by score (lower = better match).
    # An aria already assigned to track_j may still be assigned to track_k
    # if track_k and track_j have no frames in common (ID-swap case).
    sorted_pairs = sorted(scores.items(), key=lambda x: x[1])

    stable_mapping: Dict[str, Optional[str]] = {}
    aria_to_tracks: Dict[str, List[str]] = defaultdict(list)   # tracks per aria
    assigned_tracks: set = set()

    for (tk, aria_name), score in sorted_pairs:
        if tk in assigned_tracks:
            continue
        if score == float("inf"):
            continue

        # Sanity check: mean position must be within threshold
        aria_traj = aria_trajectories.get(aria_name, {})
        common = set(track_trajectories[tk].keys()) & set(aria_traj.keys())
        if not common:
            continue
        mean_dist = float(np.mean([
            np.linalg.norm(track_trajectories[tk][f] - aria_traj[f])
            for f in common
        ]))
        if mean_dist > max_mean_dist:
            continue

        # Allow if aria is unclaimed OR claimed only by temporally disjoint tracks
        tk_frames = set(track_trajectories[tk].keys())
        has_overlap = any(
            bool(tk_frames & set(track_trajectories[existing].keys()))
            for existing in aria_to_tracks[aria_name]
        )
        if has_overlap:
            continue

        stable_mapping[tk] = aria_name
        aria_to_tracks[aria_name].append(tk)
        assigned_tracks.add(tk)
        logger.info(
            f"[traj-match] {tk} → {aria_name}  "
            f"(score={score:.4f}, mean_dist={mean_dist:.2f}m, "
            f"frames={len(common)}, vel_pairs={sum(1 for i in range(1,len(sorted(common))) if sorted(common)[i]-sorted(common)[i-1]==1)})"
        )

    for tk in all_track_keys - assigned_tracks:
        stable_mapping[tk] = None
        logger.warning(f"[traj-match] {tk}: unmatched (no aria within {max_mean_dist}m).")

    # ── Step 4: build per_frame_matches (same format as stable mapping) ───
    per_frame_matches: Dict[int, Dict[str, Optional[str]]] = {}
    for frame_id, frame_pos in per_frame_track_pos.items():
        per_frame_matches[frame_id] = {
            tk: stable_mapping.get(tk) for tk in frame_pos
        }

    logger.info(f"[traj-match] Final mapping: {stable_mapping}")
    return stable_mapping, per_frame_matches
