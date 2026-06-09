import os
import socket
import numpy as np

# ─── Environment detection ────────────────────────────────────────────────────
# Override everything by setting DH_DATA_ROOT in the shell before running.
# Falls back to cluster detection, then local external drive.
def _detect_project_root() -> str:
    env_override = os.environ.get("DH_PROJECT_ROOT", "")
    if env_override:
        return env_override
    if (os.path.exists("/work/courses/digital_human/team5") or
            "student-cluster" in socket.gethostname()):
        return "/work/courses/digital_human/team5"
    return "/media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551"

PROJECT_ROOT    = _detect_project_root()
DATA_ROOT       = os.path.join(PROJECT_ROOT, "data")
BENCHMARK_ROOT  = os.path.join(PROJECT_ROOT, "benchmark")
PHALP_ROOT      = os.path.join(PROJECT_ROOT, "phalp")

# TokenHMR repo: on cluster it lives inside PROJECT_ROOT; locally it sits next
# to this visualization/ package, two levels up.
def _detect_tokenhmr_root() -> str:
    cluster_path = os.path.join(PROJECT_ROOT, "TokenHMR")
    if os.path.exists(cluster_path):
        return cluster_path
    # Repo-relative fallback: visualization/../TokenHMR
    return os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "TokenHMR"))

TOKENHMR_ROOT   = _detect_tokenhmr_root()
SMPL_BODY_MODELS = os.path.join(TOKENHMR_ROOT, "data", "body_models")

BENCHMARK_PICKLE = os.path.join(
    BENCHMARK_ROOT,
    "01_tagging_02_legoassemble_03_fencing", "all", "coco_track", "detections_exo.pkl",
)

# ─── Fixed 8-color palette per person slot (RGBA uint8)
PERSON_COLORS = [
    (0.267, 0.447, 0.769),   # aria01 – blue
    (0.929, 0.490, 0.192),   # aria02 – orange
    (0.173, 0.627, 0.173),   # aria03 – green
    (0.839, 0.153, 0.157),   # aria04 – red
    (0.580, 0.404, 0.741),   # cam05  – purple
    (0.549, 0.337, 0.294),   # cam06  – brown
    (0.890, 0.467, 0.761),   # cam07  – pink
    (0.498, 0.498, 0.498),   # cam08  – grey
]

EGO_FRUSTUM_COLOR  = (0.2, 0.4, 0.9)   # blue
EXO_FRUSTUM_COLOR  = (0.9, 0.5, 0.1)   # orange
EXO_TOKENHMR_MONOCULAR_COLOR = (0.9, 0.1, 0.1)  # red
WORLD_AXES_LENGTH  = 0.3

MAX_POINTCLOUD_PTS = 200_000
IMAGE_MAX_WIDTH    = 640
LRU_CACHE_SIZE     = 10

# Known COLMAP param lengths per model name
COLMAP_PARAM_COUNTS = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "OPENCV_FISHEYE": 8,
    "FULL_OPENCV": 12,
    "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "THIN_PRISM_FISHEYE": 12,
}

def person_color(name: str, idx: int | None = None) -> tuple:
    """Return RGB float tuple for a person name (or fallback index)."""
    order = ["aria01", "aria02", "aria03", "aria04"]
    if name in order:
        return PERSON_COLORS[order.index(name)]
    if idx is not None:
        return PERSON_COLORS[idx % len(PERSON_COLORS)]
    return PERSON_COLORS[hash(name) % len(PERSON_COLORS)]
