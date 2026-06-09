"""2D keypoint overlay rendering (draws onto a copy of the image, attaches to a panel)."""
import numpy as np
import viser
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import person_color
from utils.skeleton_utils import COCO17_SKELETON


def render_poses2d_overlay(
    server: viser.ViserServer,
    image: np.ndarray,
    poses2d: list[dict],
    cam_name: str,
    prefix: str = "/poses2d",
):
    """Draw 2D keypoint overlay on image and attach as a scene panel."""
    try:
        import cv2
        canvas = image.copy()
        for det in poses2d:
            person = det.get("human_name", "unknown")
            kpts = det.get("keypoints")  # (133, 3)
            bbox = det.get("bbox")       # (5,)
            idx = det.get("human_id", 0)
            color = person_color(person, idx)
            color_bgr = (int(color[2]*255), int(color[1]*255), int(color[0]*255))

            if bbox is not None:
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, 2)

            if kpts is not None:
                body = kpts[:17]  # COCO-17
                for ki, (x, y, c) in enumerate(body):
                    if c > 0.3:
                        cv2.circle(canvas, (int(x), int(y)), 4, color_bgr, -1)
                for i, j in COCO17_SKELETON:
                    if body[i, 2] > 0.3 and body[j, 2] > 0.3:
                        cv2.line(canvas, (int(body[i, 0]), int(body[i, 1])),
                                 (int(body[j, 0]), int(body[j, 1])), color_bgr, 2)

        h, w = canvas.shape[:2]
        server.scene.add_image(
            name=f"{prefix}/{cam_name}",
            image=canvas,
            render_width=w / 1000.0,
            render_height=h / 1000.0,
            wxyz=np.array([1.0, 0, 0, 0], dtype=np.float32),
            position=np.array([0.0, 0.0, -2.0], dtype=np.float32),
        )
    except Exception:
        pass
