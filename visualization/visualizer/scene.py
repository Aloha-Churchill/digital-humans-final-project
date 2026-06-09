"""Viser server setup and coordinate helpers."""
import numpy as np
import viser


def rotation_matrix_to_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3×3 rotation matrix to quaternion (w, x, y, z)."""
    m = R
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m[2, 1] - m[1, 2]) * s
        y = (m[0, 2] - m[2, 0]) * s
        z = (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z], dtype=np.float64)


def colmap_to_viser(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert COLMAP (R, t) to viser (wxyz quaternion, world position)."""
    R_world = R.T
    pos = (-R.T @ t).astype(np.float32)
    wxyz = rotation_matrix_to_wxyz(R_world).astype(np.float32)
    return wxyz, pos


def create_server(host: str = "0.0.0.0", port: int = 8080) -> viser.ViserServer:
    server = viser.ViserServer(host=host, port=port)
    server.scene.set_up_direction("+z")
    server.scene.add_frame("/world", axes_length=0.3, axes_radius=0.005)
    return server
