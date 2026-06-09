import numpy as np

COCO17_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

COCO17_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def limb_segments(keypoints_xyz: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of (start, end) 3-D point pairs for each limb."""
    segments = []
    for i, j in COCO17_SKELETON:
        if i < len(keypoints_xyz) and j < len(keypoints_xyz):
            segments.append((keypoints_xyz[i], keypoints_xyz[j]))
    return segments
