"""Load camera-space SMPL mesh OBJs from mesh_cam/."""
from pathlib import Path


def load_mesh_cam(sub_seq_path: str | Path, cam_name: str, frame_id: int) -> dict:
    """
    Returns {person_name: trimesh.Trimesh} in camera space, or {} on failure.
    Only call when mesh layer + camera view is active.
    """
    try:
        import trimesh
    except ImportError:
        return {}

    frame_dir = Path(sub_seq_path) / "processed_data" / "mesh_cam" / cam_name / "rgb" / f"{frame_id:05d}"
    if not frame_dir.exists():
        return {}

    meshes = {}
    for obj_file in sorted(frame_dir.glob("mesh_*.obj")):
        person = obj_file.stem[len("mesh_"):]  # strip 'mesh_' prefix
        try:
            mesh = trimesh.load(str(obj_file), process=False)
            meshes[person] = mesh
        except Exception:
            pass
    return meshes
