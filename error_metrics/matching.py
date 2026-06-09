import pickle
import sys
import numpy as np
from pathlib import Path
from typing import List, Optional, Union
import itertools
import re

import cv2

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "visualization"))

from visualization.loaders.colmap_loader import load_colmap
from visualization.loaders.smpl_loader import load_smpl
from visualization.loaders.smpl_tokenhmr_loader import load_smpl_tokenhmr
from visualization.loaders.smpl_track_loader import load_smpl_track
from visualization.utils.matching import match_by_centroid

PATH_TO_BB_PICKLE = 'detections_exo.pkl'


def _find_colmap_dir(sub_seq_path: Path) -> Path:
    for candidate in [sub_seq_path / "colmap" / "workplace", sub_seq_path / "colmap"]:
        if (candidate / "cameras.txt").exists() or (candidate / "cameras.bin").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP model found under {sub_seq_path}/colmap/")


def _resolve_colmap_dir(colmap_dir: Path) -> Path:
    if (colmap_dir / "cameras.txt").exists() or (colmap_dir / "cameras.bin").exists():
        return colmap_dir
    workplace = colmap_dir / "workplace"
    if (workplace / "cameras.txt").exists() or (workplace / "cameras.bin").exists():
        return workplace
    raise FileNotFoundError(f"No COLMAP model found under {colmap_dir}")


def _parse_cam_id(cam_name: str) -> int:
    match = re.search(r"(\d+)", cam_name)
    if not match:
        raise ValueError(f"Could not parse camera id from '{cam_name}'")
    return int(match.group(1))


def _get_intrinsics(camera: dict) -> tuple[float, float, float, float]:
    model = camera.get("model", "")
    params = np.array(camera.get("params", []), dtype=np.float64)
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"} and params.size >= 3:
        f, cx, cy = params[:3]
        return float(f), float(f), float(cx), float(cy)
    if model in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"} and params.size >= 4:
        fx, fy, cx, cy = params[:4]
        return float(fx), float(fy), float(cx), float(cy)
    if params.size >= 3:
        f, cx, cy = params[:3]
        return float(f), float(f), float(cx), float(cy)
    raise ValueError(f"Unsupported COLMAP camera model or params: {model} {params}")


def _get_cam_params(colmap_data: dict, cam_name: str) -> tuple[np.ndarray, np.ndarray, float, float, float, float, int, int]:
    matches = [v for v in colmap_data["images"].values() if cam_name in v.get("name", "")]
    if not matches:
        raise ValueError(f"Camera '{cam_name}' not found in COLMAP images")
    entry = min(matches, key=lambda v: v["name"])
    cam_id = entry["camera_id"]
    cam = colmap_data["cameras"][cam_id]
    fx, fy, cx, cy = _get_intrinsics(cam)
    w = int(cam["width"])
    h = int(cam["height"])
    return np.array(entry["R"], dtype=np.float64), np.array(entry["t"], dtype=np.float64), fx, fy, cx, cy, w, h


def _project_world_to_image(points_world: np.ndarray, R: np.ndarray, t: np.ndarray,
                            fx: float, fy: float, cx: float, cy: float,
                            w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam = (R @ points_world.T).T + t
    valid = cam[:, 2] > 1e-6
    if not np.any(valid):
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    cam = cam[valid]
    u = fx * (cam[:, 0] / cam[:, 2]) + cx
    v = fy * (cam[:, 1] / cam[:, 2]) + cy
    u = np.clip(u, 0, w - 1)
    v = np.clip(v, 0, h - 1)
    return u, v, cam[:, 2]


def _bbox_from_uv(u: np.ndarray, v: np.ndarray) -> Optional[np.ndarray]:
    if u.size == 0 or v.size == 0:
        return None
    return np.array([float(np.min(u)), float(np.min(v)), float(np.max(u)), float(np.max(v)), 1.0], dtype=np.float32)


def _normalize_frame_bboxes(frame_bbs: np.ndarray) -> np.ndarray:
    arr = np.array(frame_bbs)
    if arr.ndim == 3 and arr.shape[0] > 0:
        arr = arr[0]
    return arr


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    denom = area_a + area_b - inter_area
    return float(inter_area / denom) if denom > 0 else 0.0


def _best_assignment(cost: np.ndarray, gt_ids: list[int], recon_ids: list[int]) -> dict[int, int]:
    if cost.size == 0:
        return {}
    n_gt, n_recon = cost.shape
    if n_gt == 0 or n_recon == 0:
        return {}

    best_cost = float("inf")
    best_map: dict[int, int] = {}

    if n_gt <= n_recon:
        for perm in itertools.permutations(range(n_recon), n_gt):
            total = float(sum(cost[i, perm[i]] for i in range(n_gt)))
            if total < best_cost:
                best_cost = total
                best_map = {gt_ids[i]: recon_ids[perm[i]] for i in range(n_gt)}
    else:
        for gt_subset in itertools.combinations(range(n_gt), n_recon):
            for perm in itertools.permutations(range(n_recon), n_recon):
                total = float(sum(cost[gt_subset[i], perm[i]] for i in range(n_recon)))
                if total < best_cost:
                    best_cost = total
                    best_map = {gt_ids[gt_subset[i]]: recon_ids[perm[i]] for i in range(n_recon)}

    return best_map


def match_reconstructions_to_gt(
    sub_seq_path: Union[str, Path],
    frame_id: int,
    cam_name: str = "cam01",
    event_name: Optional[str] = None,
    bb_pickle_path: Optional[Union[str, Path]] = None,
    depth_weight: float = 0.3,
    colmap_dir: Optional[Union[str, Path]] = None,
) -> dict[int, int]:
    sub_seq_path = Path(sub_seq_path)
    event_name = event_name or sub_seq_path.name
    cam_id = _parse_cam_id(cam_name)

    bb_path = str(bb_pickle_path) if bb_pickle_path else PATH_TO_BB_PICKLE
    if bb_path == PATH_TO_BB_PICKLE:
        bbs = load_pickel_bounding_boxes()
    else:
        with open(bb_path, "rb") as file:
            bbs = pickle.load(file)["det_bboxes"]
    frame_bbs_dict = get_frame_bbs_dict(cam_id, event_name, bbs)
    frame_key = f"{frame_id:05d}"
    if frame_key not in frame_bbs_dict:
        return {}
    gt_bbs = _normalize_frame_bboxes(frame_bbs_dict[frame_key])

    if colmap_dir:
        colmap_root = _resolve_colmap_dir(Path(colmap_dir))
    else:
        colmap_root = _find_colmap_dir(sub_seq_path)
    colmap_data = load_colmap(colmap_root)
    R, t, fx, fy, cx, cy, w, h = _get_cam_params(colmap_data, cam_name)

    recon_data = load_smpl_tokenhmr(sub_seq_path, frame_id)
    gt_data = load_smpl(sub_seq_path, frame_id)

    recon_items: list[tuple[int, np.ndarray, float]] = []
    for person_name, pdata in recon_data.items():
        if "vertices" not in pdata:
            continue
        try:
            recon_id = int(person_name.split("_")[-1])
        except ValueError:
            recon_id = len(recon_items)
        u, v, z = _project_world_to_image(np.asarray(pdata["vertices"]), R, t, fx, fy, cx, cy, w, h)
        bbox = _bbox_from_uv(u, v)
        if bbox is None:
            continue
        depth = float(np.median(z)) if z.size else float("inf")
        recon_items.append((recon_id, bbox, depth))

    gt_items: list[tuple[int, np.ndarray, float]] = []
    for idx, bbox in enumerate(gt_bbs[:4]):
        gt_id = idx + 1
        gt_name = f"aria{gt_id:02d}"
        depth = float("inf")
        if gt_name in gt_data and "vertices" in gt_data[gt_name]:
            u, v, z = _project_world_to_image(np.asarray(gt_data[gt_name]["vertices"]), R, t, fx, fy, cx, cy, w, h)
            if z.size:
                depth = float(np.median(z))
        gt_items.append((gt_id, np.array(bbox, dtype=np.float32), depth))

    if not recon_items or not gt_items:
        return {}

    gt_ids = [g[0] for g in gt_items]
    recon_ids = [r[0] for r in recon_items]
    cost = np.zeros((len(gt_items), len(recon_items)), dtype=np.float64)

    for i, (_, gt_bbox, gt_depth) in enumerate(gt_items):
        for j, (_, recon_bbox, recon_depth) in enumerate(recon_items):
            iou = _bbox_iou(gt_bbox, recon_bbox)
            if not np.isfinite(gt_depth) or not np.isfinite(recon_depth):
                depth_term = 0.0
            else:
                depth_term = abs(gt_depth - recon_depth) / max(gt_depth, recon_depth, 1e-6)
            cost[i, j] = (1.0 - iou) + depth_weight * depth_term

    return _best_assignment(cost, gt_ids, recon_ids)


def match_track_to_gt(
    sub_seq_path: Union[str, Path],
    max_dist: float = 0.5,
    anchor_frame: Optional[int] = None,
) -> dict[str, str]:
    """
    Build a stable track_name → gt_name mapping using temporal track IDs.

    track.py (PHALP) assigns a single integer track ID per person that is
    consistent across all frames of a sequence.  We exploit this by running
    centroid-proximity matching only once at an *anchor frame* (the first
    frame where both GT (smpl/) and track data (smpl_tokenhmr_track/) are
    available, or the caller-specified frame.  The returned mapping is then
    valid for every subsequent frame without re-matching.

    Args:
        sub_seq_path:  Path to sub-sequence root (must contain processed_data/).
        max_dist:      Maximum centroid distance in metres to accept a match.
        anchor_frame:  Frame index to use for matching.  Defaults to the first
                       frame present in both GT and track directories.

    Returns:
        dict mapping 'track_<tid>' → 'ariaXX' (e.g. {'track_3': 'aria01'}).
        Empty dict if no matches are found or data directories are missing.
    """
    sub_seq_path = Path(sub_seq_path)
    smpl_dir  = sub_seq_path / "processed_data" / "smpl"
    track_dir = sub_seq_path / "processed_data" / "smpl_tokenhmr_track"

    if not smpl_dir.exists():
        raise FileNotFoundError(f"GT SMPL dir not found: {smpl_dir}")
    if not track_dir.exists():
        raise FileNotFoundError(
            f"Track SMPL dir not found: {track_dir}\n"
            f"Run convert_track_pkl_to_npy.py first."
        )

    gt_frames    = sorted(int(p.stem) for p in smpl_dir.glob("*.npy"))
    track_frames = sorted(int(p.stem) for p in track_dir.glob("*.npy"))
    common = sorted(set(gt_frames) & set(track_frames))

    if not common:
        return {}

    if anchor_frame is not None:
        if anchor_frame not in common:
            raise ValueError(
                f"Anchor frame {anchor_frame} is not present in both GT and "
                f"track dirs.  Available common frames: {common[:10]}…"
            )
        frame = anchor_frame
    else:
        frame = common[0]

    gt_data    = load_smpl(sub_seq_path, frame)
    track_data = load_smpl_track(sub_seq_path, frame)

    if not gt_data or not track_data:
        return {}

    # match_by_centroid returns [(gt_name, pred_name, dist), …]
    pairs = match_by_centroid(gt_data, track_data, max_dist=max_dist)

    # Invert to track_name → gt_name for convenient lookup per frame
    return {track_name: gt_name for gt_name, track_name, _ in pairs}


def load_pickel_bounding_boxes() -> dict[str, np.ndarray]:
    # Open the file in binary read mode ('rb')
    with open(PATH_TO_BB_PICKLE, 'rb') as file:
        # Load the data into a Python variable
        data = pickle.load(file)
        return data['det_bboxes']

def get_frame_bbs_dict(cam_id : int, event_name : str, bbs : dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    This function create a dictionary containing the bounding boxes relevant given the camera id and event name.

    :param cam_id: An int representing the camera id (e.g., 1 for cam01)
    :param event_name: String representing the event name e.g. 001_tagging
    :param bbs: loaded bounding boxes from the pickle file, i.e. the output of load_pickel_bounding_boxes()
    :return: dictionary that has the frame id (e.g. 00672, 00001) as the key, and it's value are the corresponding bounding boxes
    """

    relevant_keys : list[str] = [key for key in bbs.keys() if (event_name in key and f"cam{cam_id:02d}" in key)]
    print("length relevant keys: ", len(relevant_keys))

    relevant_bbs : dict[str, np.ndarray] = { key[-9:-4]: bbs[key] for key in relevant_keys}

    return relevant_bbs


def draw_bboxes_on_image(
    image_path: Union[str, Path],
    bboxes: np.ndarray,
    colors: Optional[List[tuple]] = None,
    thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """
    Load an image and draw bounding boxes on it.

    Args:
        image_path: Path to the input JPG image.
        bboxes: np.array of 4 bounding boxes in the format
            [x_min, y_min, x_max, y_max, score_or_class]
        colors: Optional list of BGR color tuples to cycle through for boxes.
        thickness: Rectangle line thickness.
        font_scale: Scale for label text.

    Returns:
        The annotated image as a numpy array (BGR, uint8).
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    color_names =[]
    # Default colors (BGR for cv2). If PIL fallback is used, colors will be converted.
    if colors is None:
        colors = [
            (0, 255, 0),    # green
            (0, 0, 255),    # red
            (255, 0, 0),    # blue
            (0, 255, 255),  # yellow
        ]

        color_names = ["green", "red", "blue", "yellow"]


    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    for i, box in enumerate(bboxes[:4]):
        if box is None or len(box) < 4:
            continue
        x_min, y_min, x_max, y_max = map(int, box[:4])
        label = i

        color = colors[i % len(colors)]
        print(color_names[i%len(colors)])

        # Draw rectangle
        cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, thickness)

        # Draw label (score or class). Place above the box if possible.
        if label is not None and label != "":
            text = str(label)
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            text_x = x_min
            text_y = y_min - 6 if (y_min - 6) > text_h else y_min + text_h + 6

            # Draw filled rectangle behind text for readability
            cv2.rectangle(img, (text_x, text_y - text_h - 4), (text_x + text_w, text_y + 2), color, -1)
            cv2.putText(img, text, (text_x, text_y - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    return img


if __name__ == "__main__":

    event_name = "001_tagging"
    cam_id = 1

    # Let's define the target frame as a variable so it's consistent
    target_frame = "00501"  # Change this to the desired frame ID (e.g., "00001")
    target_frame2 = "00270"  # Change this to the desired frame ID (e.g., "00001")


    bbs = load_pickel_bounding_boxes()
    frame_bbs_dict = get_frame_bbs_dict(cam_id, event_name, bbs)

    # Use the target_frame variable in the path
    image_path = Path(
        f"001_tagging/media/rawalk/disk1/rawalk/datasets/ego_exo/camera_ready/01_tagging/001_tagging/exo/cam01/undistorted_images/{target_frame}.jpg")

    if image_path.exists():
        print("The path exists!")
    else:
        print("The path does not exist.")


    image_path_dist = Path(
        f"001_tagging/media/rawalk/disk1/rawalk/datasets/ego_exo/camera_ready/01_tagging/001_tagging/exo/cam01/images/{target_frame2}.jpg")

    # Pass the matching bounding boxes AND increase the thickness/font scale
    image = draw_bboxes_on_image(
        image_path_dist,
        frame_bbs_dict[target_frame2][0],
        thickness=8,  # Increased from 2
        font_scale=2.0  # Increased from 0.5
    )

    image_dist = draw_bboxes_on_image(
        image_path,
        frame_bbs_dict[target_frame][0],
        thickness=8,  # Increased from 2
        font_scale=2.0  # Increased from 0.5
    )

    # Stitch images horizontally (side-by-side)
    # To stitch them vertically (top-and-bottom), use np.vstack instead
    combined_image = np.hstack((image, image_dist))

    # Create a single resizable window
    cv2.namedWindow("Side-by-Side Comparison", cv2.WINDOW_NORMAL)

    # Make the window wide enough to fit both nicely on your screen
    cv2.resizeWindow("Side-by-Side Comparison", 1600, 450)

    cv2.imshow("Side-by-Side Comparison", combined_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
