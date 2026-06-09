"""
dump_keypoint_overlays.py
=========================
Render poses2d detections onto ego (Aria) images and save to disk.

Usage:
    python visualization/dump_keypoint_overlays.py \
        --sub_seq_paths \
            /media/.../01_tagging/001_tagging \
            /media/.../04_basketball/001_basketball \
            /media/.../02_lego/001_legoassemble \
        --cams aria01 aria02 aria03 aria04 \
        --frames 30 60 90 120 150 180 210 240 270 300 330 360 390 420 450 480 510 540 570 600 \
        --out_dir /tmp/kp_overlays

Output layout:
    <out_dir>/<seq_name>/<cam>/<frame_id:05d>.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

COCO17_SKELETON = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),
    (5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]

COLORS = [
    (255, 80,  80),   # red
    (80,  180, 255),  # blue
    (80,  255, 120),  # green
    (255, 200, 50),   # yellow
    (200, 80,  255),  # purple
    (80,  255, 220),  # cyan
]


def _color(idx: int) -> tuple:
    return COLORS[idx % len(COLORS)]


def load_image(sub_seq_path: Path, cam: str, frame_id: int):
    path = sub_seq_path / "ego" / cam / "images" / "rgb" / f"{frame_id:05d}.jpg"
    img = cv2.imread(str(path))
    return img  # None if missing


def load_poses2d(sub_seq_path: Path, cam: str, frame_id: int) -> list:
    path = sub_seq_path / "processed_data" / "poses2d" / cam / "rgb" / f"{frame_id:05d}.npy"
    try:
        return list(np.load(path, allow_pickle=True))
    except Exception:
        return []


def draw_overlay(img: np.ndarray, detections: list, scale: float = 1.0) -> np.ndarray:
    canvas = img.copy()
    h, w = canvas.shape[:2]

    for det_idx, det in enumerate(detections):
        color = _color(det.get("human_id", det_idx))
        name  = det.get("human_name", f"p{det_idx}")
        kpts  = det.get("keypoints")   # (133, 3) or None
        bbox  = det.get("bbox")        # (5,)     or None

        # Bounding box
        if bbox is not None and len(bbox) >= 4:
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, name, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # COCO-17 skeleton (first 17 of 133 whole-body points)
        if kpts is not None and len(kpts) >= 17:
            body = kpts[:17]  # (17, 3)  x, y, conf
            for i, j in COCO17_SKELETON:
                ci, cj = float(body[i, 2]), float(body[j, 2])
                if ci > 0.3 and cj > 0.3:
                    pt1 = (int(body[i, 0]), int(body[i, 1]))
                    pt2 = (int(body[j, 0]), int(body[j, 1]))
                    cv2.line(canvas, pt1, pt2, color, 2, cv2.LINE_AA)
            for ki in range(17):
                x, y, c = float(body[ki, 0]), float(body[ki, 1]), float(body[ki, 2])
                if c > 0.3:
                    cv2.circle(canvas, (int(x), int(y)), 4, color, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (int(x), int(y)), 4, (255,255,255), 1, cv2.LINE_AA)

    return canvas


def process(sub_seq_path: Path, cams: list[str], frames: list[int],
            out_dir: Path, max_width: int = 1408) -> None:
    seq_name = f"{sub_seq_path.parent.name}_{sub_seq_path.name}"
    print(f"\n=== {seq_name} ===")

    for cam in cams:
        cam_out = out_dir / seq_name / cam
        cam_out.mkdir(parents=True, exist_ok=True)

        n_saved = 0
        for frame_id in frames:
            img = load_image(sub_seq_path, cam, frame_id)
            if img is None:
                continue

            # Resize to max_width keeping aspect ratio
            h, w = img.shape[:2]
            if w > max_width:
                scale = max_width / w
                img = cv2.resize(img, (max_width, int(h * scale)))

            detections = load_poses2d(sub_seq_path, cam, frame_id)
            canvas = draw_overlay(img, detections)

            # Frame counter label
            cv2.putText(canvas, f"{cam}  frame {frame_id:05d}  ({len(detections)} people)",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{cam}  frame {frame_id:05d}  ({len(detections)} people)",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1, cv2.LINE_AA)

            out_path = cam_out / f"{frame_id:05d}.jpg"
            cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
            n_saved += 1

        print(f"  {cam}: {n_saved}/{len(frames)} frames → {cam_out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sub_seq_paths", nargs="+", required=True)
    parser.add_argument("--cams", nargs="+",
                        default=["aria01", "aria02", "aria03", "aria04"])
    parser.add_argument("--frames", nargs="+", type=int,
                        default=[30,60,90,120,150,180,210,240,270,300,
                                 330,360,390,420,450,480,510,540,570,600])
    parser.add_argument("--out_dir", default="/tmp/kp_overlays")
    parser.add_argument("--max_width", type=int, default=1408,
                        help="Resize images wider than this (default: full Aria resolution)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in args.sub_seq_paths:
        process(Path(p), args.cams, args.frames, out_dir, args.max_width)

    print(f"\nDone. Open with:\n  nautilus {out_dir}")


if __name__ == "__main__":
    main()
