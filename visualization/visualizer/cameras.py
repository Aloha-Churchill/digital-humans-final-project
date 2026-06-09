"""Render camera frustums (ego=blue, exo=orange) with optional image panels."""
import numpy as np
import viser
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EGO_FRUSTUM_COLOR, EXO_FRUSTUM_COLOR, EXO_TOKENHMR_MONOCULAR_COLOR
from visualizer.scene import colmap_to_viser

EXO_FRUSTUM_COLOR_MAIN = (1.0, 0.0, 0.0, 1.0)  # yellow


def _cam_label(name: str) -> str:
    """Extract camera name from COLMAP image name like 'aria01/00001.jpg' → 'aria01'."""
    return name.replace("\\", "/").split("/")[0]


def _frame_stem(name: str) -> str:
    """Extract frame stem from COLMAP image name like 'aria01/00001.jpg' → '00001'."""
    base = name.replace("\\", "/").split("/")[-1]
    return base.rsplit(".", 1)[0]


def _fov_from_params(model: str, params: np.ndarray, width: int) -> float:
    """Estimate horizontal FOV in radians from COLMAP camera params."""
    if model in ("SIMPLE_PINHOLE", "PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
        fx = float(params[0])
        return 2.0 * np.arctan(width / (2.0 * fx))
    return np.radians(60)  # fallback


def render_cameras(
    server: viser.ViserServer,
    colmap_data: dict,
    show_ego: bool = True,
    show_exo: bool = True,
    solo_cam: str | None = None,
    show_images: bool = False,
    frustum_scale: float = 0.3,
    sub_seq_path: str | None = None,
    frame_id: int | None = None,
    image_loader_fn=None,
):
    # Create explicit parent so remove_by_name("/cameras") removes all children.
    server.scene.add_frame("/cameras", show_axes=False)

    cameras = colmap_data.get("cameras", {})
    images  = colmap_data.get("images", {})

    # Determine which frame stem to show (filter COLMAP images to current frame)
    target_stem = f"{frame_id:05d}" if frame_id is not None else None

    # Exo cameras are physically static across the sequence.  COLMAP may only
    # register them at a single reference frame (or a handful of keyframes),
    # so filtering by target_stem would hide them on every frame except the
    # one where they were registered.  We instead accept any registered entry
    # for each exo label and deduplicate so each camera is rendered exactly once.
    rendered_exo_labels: set = set()

    for img_id, img_data in images.items():
        name = img_data["name"]
        label = _cam_label(name)
        is_ego = label.startswith("aria")
        is_exo = label.startswith("cam")

        if solo_cam is not None:
            if label != solo_cam:
                continue
        else:
            if is_ego and not show_ego:
                continue
            if is_exo and not show_exo:
                continue
            if not is_ego and not is_exo:
                continue

        if target_stem is not None:
            if is_ego:
                # Ego cameras move per-frame; strict frame filter.
                if _frame_stem(name) != target_stem:
                    continue
            elif is_exo:
                # Exo cameras are static; show regardless of registered frame,
                # but only once per camera label (deduplicate multi-entry labels).
                if label in rendered_exo_labels:
                    continue
                rendered_exo_labels.add(label)

        color = EGO_FRUSTUM_COLOR if is_ego else EXO_FRUSTUM_COLOR
        # if cam01, then use EXO_TOKENHMR_MONOCULAR_COLOR to make it more visible
        if is_exo and label == "cam01":
            color = EXO_TOKENHMR_MONOCULAR_COLOR
        cam_id = img_data["camera_id"]
        cam = cameras.get(cam_id, {})
        params = cam.get("params", np.array([500, 500, 320, 240]))
        width  = cam.get("width", 640)
        height = cam.get("height", 480)
        fov    = _fov_from_params(cam.get("model", "PINHOLE"), params, width)
        aspect = width / height

        R = img_data["R"]  # camera-from-world (normalized)
        t = img_data["t"]

        # Aria RGB cameras are mounted with a ~90° roll on the glasses.
        # COLMAP encodes this faithfully, so the frustum "up" ends up horizontal.
        # Apply a -90° roll around the camera's forward axis to correct the display.
        if is_ego:
            # R_world_corrected = R.T @ R_roll_m90
            # where R_roll_m90 = [[0,1,0],[-1,0,0],[0,0,1]] (−90° around cam-Z)
            R_roll_m90 = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
            R_world_corrected = R.T @ R_roll_m90
            from visualizer.scene import rotation_matrix_to_wxyz
            wxyz = rotation_matrix_to_wxyz(R_world_corrected).astype(np.float32)
            pos = (-R.T @ t).astype(np.float32)
        else:
            wxyz, pos = colmap_to_viser(R, t)

        scene_name = f"/cameras/{label}"
        img_arr = None
        if show_images and image_loader_fn is not None and sub_seq_path and frame_id is not None:
            img_arr = image_loader_fn(sub_seq_path, label, frame_id)

        server.scene.add_camera_frustum(
            name=scene_name,
            fov=float(fov),
            aspect=float(aspect),
            scale=frustum_scale,
            color=color,
            image=img_arr,
            wxyz=wxyz,
            position=pos,
        )


def remove_cameras(server: viser.ViserServer):
    try:
        server.scene.remove_by_name("/cameras")
    except Exception:
        pass
