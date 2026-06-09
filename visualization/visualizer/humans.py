"""Render 3D skeletons and SMPL meshes."""
import numpy as np
import viser
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import person_color
from utils.skeleton_utils import COCO17_SKELETON
from utils.matching import match_by_centroid

_UNMATCHED_COLOR = (0.55, 0.55, 0.55)   # gray for TokenHMR meshes with no GT match
_CONNECTOR_COLOR = (255, 220, 30)        # bright yellow for centroid connector lines


def _color_arr(rgb_tuple: tuple, alpha: float = 1.0) -> np.ndarray:
    return np.array([*rgb_tuple, alpha], dtype=np.float32)


def render_skeleton(
    server: viser.ViserServer,
    poses: dict[str, np.ndarray],
    prefix: str = "/skeleton",
    point_size: float = 0.03,
    line_width: float = 3.0,
    alpha: float = 1.0,
):
    """poses: {person_name: (17,4)} array."""
    server.scene.add_frame(prefix, show_axes=False)
    for idx, (person, kpts) in enumerate(sorted(poses.items())):
        xyz = kpts[:, :3].astype(np.float32)
        conf = kpts[:, 3]
        color = person_color(person, idx)
        color_uint8 = (np.array(color) * 255).astype(np.uint8)

        # Joints as point cloud
        server.scene.add_point_cloud(
            name=f"{prefix}/{person}/joints",
            points=xyz,
            colors=np.tile(color_uint8, (len(xyz), 1)),
            point_size=point_size,
        )

        # Limbs as line segments
        for li, (i, j) in enumerate(COCO17_SKELETON):
            if i >= len(xyz) or j >= len(xyz):
                continue
            if conf[i] < 0.1 and conf[j] < 0.1:
                continue
            pts = np.stack([xyz[i], xyz[j]], axis=0)
            server.scene.add_spline_catmull_rom(
                name=f"{prefix}/{person}/limb_{li:02d}",
                points=pts,
                line_width=line_width,
                color=tuple(color_uint8.tolist()),
            )


def remove_skeleton(server: viser.ViserServer, prefix: str = "/skeleton"):
    try:
        server.scene.remove_by_name(prefix)
    except Exception:
        pass


def render_smpl_meshes(
    server: viser.ViserServer,
    smpl_data: dict[str, dict],
    faces: np.ndarray,
    prefix: str = "/smpl",
    opacity: float = 0.7,
    mycolor = None,
):
    if faces is None or len(faces) == 0:
        return

    server.scene.add_frame(prefix, show_axes=False)
    for idx, (person, params) in enumerate(sorted(smpl_data.items())):
        vertices = params.get("vertices")
        if vertices is None or np.any(np.isnan(vertices)):
            continue
        vertices = vertices.astype(np.float32)
        color = person_color(person, idx)
        color_uint8 = (np.array([*color, opacity]) * 255).astype(np.uint8)

        try:
            import trimesh
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            if mycolor is not None:
                color_uint8 = (np.array([*mycolor, opacity]) * 255).astype(np.uint8)
            mesh.visual.vertex_colors = np.tile(color_uint8, (len(vertices), 1))
            server.scene.add_mesh_trimesh(
                name=f"{prefix}/{person}",
                mesh=mesh,
            )
        except Exception:
            server.scene.add_mesh_simple(
                name=f"{prefix}/{person}",
                vertices=vertices,
                faces=faces.astype(np.uint32),
                color=tuple(color_uint8[:3].tolist()),
                opacity=float(opacity),
            )


def remove_smpl(server: viser.ViserServer, prefix: str = "/smpl"):
    try:
        server.scene.remove_by_name(prefix)
    except Exception:
        pass


def render_tokenhmr_matched(
    server: viser.ViserServer,
    gt_data: dict,
    tkhmr_data: dict,
    faces: np.ndarray,
    opacity: float = 0.5,
    prefix: str = "/tokenhmr",
    max_dist: float = 0.5,
    pairs: list | None = None,
):
    """
    Render TokenHMR meshes colored to match their EgoHumans GT pair.

    Matched pairs share the same color as the GT person (slightly more
    transparent to stay visually distinct).  Unmatched TokenHMR meshes are
    shown in gray.  A bright yellow line is drawn between the centroids of
    each matched pair so the correspondence is immediately obvious.

    pairs: optional pre-computed [(gt_name, pred_name, dist), ...].
           If None, centroid matching is run automatically.
    """
    if faces is None or len(faces) == 0:
        return

    if pairs is None:
        pairs = match_by_centroid(gt_data, tkhmr_data, max_dist=max_dist)
    # {tkhmr_name: (gt_name, gt_sorted_idx)}
    tkhmr_to_gt: dict[str, tuple[str, int]] = {}
    gt_sorted = sorted(gt_data.keys())
    for gt_name, pred_name, _ in pairs:
        tkhmr_to_gt[pred_name] = (gt_name, gt_sorted.index(gt_name))

    # --- Render TokenHMR meshes ---
    for person, params in sorted(tkhmr_data.items()):
        vertices = params.get("vertices")
        if vertices is None or np.any(np.isnan(vertices)):
            continue
        vertices = vertices.astype(np.float32)

        if person in tkhmr_to_gt:
            gt_name, gt_idx = tkhmr_to_gt[person]
            color = person_color(gt_name, gt_idx)
        else:
            color = _UNMATCHED_COLOR

        color_uint8 = (np.array([*color, opacity]) * 255).astype(np.uint8)

        try:
            import trimesh
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            mesh.visual.vertex_colors = np.tile(color_uint8, (len(vertices), 1))
            server.scene.add_mesh_trimesh(name=f"{prefix}/{person}", mesh=mesh)
        except Exception:
            server.scene.add_mesh_simple(
                name=f"{prefix}/{person}",
                vertices=vertices,
                faces=faces.astype(np.uint32),
                color=tuple(color_uint8[:3].tolist()),
                opacity=float(opacity),
            )

    # --- Draw centroid connector lines for each matched pair ---
    remove_match_lines(server)
    for gt_name, pred_name, _ in pairs:
        gt_c   = gt_data[gt_name]["vertices"].mean(axis=0).astype(np.float32)
        pred_c = tkhmr_data[pred_name]["vertices"].mean(axis=0).astype(np.float32)
        server.scene.add_spline_catmull_rom(
            name=f"/match_lines/{gt_name}__{pred_name}",
            points=np.stack([gt_c, pred_c], axis=0),
            line_width=3.0,
            color=_CONNECTOR_COLOR,
        )


def remove_match_lines(server: viser.ViserServer):
    try:
        server.scene.remove_by_name("/match_lines")
    except Exception:
        pass
