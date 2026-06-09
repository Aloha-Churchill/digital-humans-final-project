#!/usr/bin/env python3
"""
TokenHMR Compatibility & EgoHumans Data Diagnostic Script
==========================================================
Run this before starting the TokenHMR pipeline to verify your system
and inspect your EgoHumans output data schemas.

Usage:
    python check_tokenhmr_compat.py --data_dir /path/to/processed_data
                                    --tokenhmr_dir /path/to/TokenHMR
                                    --aria_csv /path/to/mps_slam_trajectory.csv  (optional)
"""

import sys
import os
import argparse
import importlib
import traceback
from pathlib import Path

# Pull path constants from the central config (works when run from repo root)
sys.path.insert(0, str(Path(__file__).parent / "visualization"))
try:
    from config import DATA_ROOT as _DATA_ROOT, TOKENHMR_ROOT as _TOKENHMR_ROOT
except Exception:
    _DATA_ROOT = "/media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data"
    _TOKENHMR_ROOT = str(Path(__file__).parent / "TokenHMR")

# ─── Terminal colours ───────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg):    print(f"  {GREEN}✔{RESET}  {msg}")
def warn(msg):  print(f"  {YELLOW}⚠{RESET}  {msg}")
def fail(msg):  print(f"  {RED}✘{RESET}  {msg}")
def info(msg):  print(f"  {CYAN}→{RESET}  {msg}")
def header(msg):print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}\n{BOLD}  {msg}{RESET}\n{'─'*60}")

ERRORS   = []
WARNINGS = []

def record_fail(msg):
    fail(msg)
    ERRORS.append(msg)

def record_warn(msg):
    warn(msg)
    WARNINGS.append(msg)


# ════════════════════════════════════════════════════════════════════════════
# 1. PYTHON VERSION
# ════════════════════════════════════════════════════════════════════════════
def check_python():
    header("1 · Python Version")
    v = sys.version_info
    info(f"Python {v.major}.{v.minor}.{v.micro}  ({sys.executable})")
    if v.major == 3 and v.minor >= 9:
        ok("Python ≥ 3.9. Compatible with TokenHMR.")
    else:
        record_fail(f"Python {v.major}.{v.minor} detected. TokenHMR requires Python ≥ 3.9.")


# ════════════════════════════════════════════════════════════════════════════
# 2. CUDA / GPU
# ════════════════════════════════════════════════════════════════════════════
def check_cuda():
    header("2 · CUDA / GPU")
    try:
        import torch
        info(f"PyTorch version : {torch.__version__}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                mem_gb = props.total_memory / 1e9
                ok(f"GPU {i}: {props.name}  |  {mem_gb:.1f} GB VRAM")
                if mem_gb < 6:
                    record_warn(f"GPU {i} has < 6 GB VRAM. TokenHMR inference may OOM on large batches.")
            info(f"CUDA version    : {torch.version.cuda}")
        else:
            record_warn("No CUDA GPU detected. TokenHMR will run on CPU (very slow).")

        # Check torch compiled with CUDA
        if "+cu" not in torch.__version__ and torch.cuda.is_available():
            record_warn("PyTorch may not be compiled with CUDA. Reinstall with: "
                        "pip install torch --index-url https://download.pytorch.org/whl/cu118")
    except ImportError:
        record_fail("PyTorch is NOT installed. Run: pip install torch torchvision")


# ════════════════════════════════════════════════════════════════════════════
# 3. REQUIRED PYTHON PACKAGES
# ════════════════════════════════════════════════════════════════════════════
REQUIRED_PACKAGES = {
    # package_name        : import_name
    "numpy"              : "numpy",
    "opencv-python"      : "cv2",
    "Pillow"             : "PIL",
    "scipy"              : "scipy",
    "smplx"              : "smplx",
    "einops"             : "einops",
    "trimesh"            : "trimesh",
    "roma"               : "roma",
    "yacs"               : "yacs",
    "loguru"             : "loguru",
    "tqdm"               : "tqdm",
    "matplotlib"         : "matplotlib",
    "viser"              : "viser",          # your visualiser
    "pandas"             : "pandas",         # Aria CSV parsing
    "pyrender"           : "pyrender",       # optional renderer
}

def check_packages():
    header("3 · Required Python Packages")
    missing = []
    for pkg, imp in REQUIRED_PACKAGES.items():
        try:
            mod = importlib.import_module(imp)
            version = getattr(mod, "__version__", "unknown")
            ok(f"{pkg:<22} {version}")
        except ImportError:
            record_fail(f"{pkg:<22} NOT INSTALLED")
            missing.append(pkg)
    if missing:
        info(f"Install missing packages:  pip install {' '.join(missing)}")


# ════════════════════════════════════════════════════════════════════════════
# 4. TOKENHMR REPO STRUCTURE
# ════════════════════════════════════════════════════════════════════════════
TOKENHMR_EXPECTED = [
    "tokenhmr",
    "tokenhmr/lib",
    "tokenhmr/lib/models",
    "data",
    "data/smpl",
]

TOKENHMR_CHECKPOINTS = [
    "data/tokenhmr_trained_on_bedlam.ckpt",
    "data/tokenhmr_trained_on_bedlam_w_prohmr.ckpt",
]

SMPL_FILES = [
    "data/smpl/SMPL_NEUTRAL.pkl",
    "data/smpl/SMPL_MALE.pkl",
    "data/smpl/SMPL_FEMALE.pkl",
    "data/smpl/smpl_mean_params.npz",
]

def check_tokenhmr_repo(tokenhmr_dir: str):
    header("4 · TokenHMR Repository")
    base = Path(tokenhmr_dir)

    if not base.exists():
        record_fail(f"TokenHMR directory not found: {tokenhmr_dir}")
        info("Clone it with: git clone https://github.com/saidwivedi/TokenHMR.git")
        return

    ok(f"Repo found at: {base.resolve()}")

    # Directory structure
    for rel in TOKENHMR_EXPECTED:
        p = base / rel
        if p.exists():
            ok(f"  {rel}/")
        else:
            record_fail(f"  Missing: {rel}/")

    # Checkpoints
    print()
    info("Checking model checkpoints:")
    ckpt_found = False
    for ckpt in TOKENHMR_CHECKPOINTS:
        p = base / ckpt
        if p.exists():
            size_mb = p.stat().st_size / 1e6
            ok(f"  {ckpt}  ({size_mb:.0f} MB)")
            ckpt_found = True
        else:
            warn(f"  Not found: {ckpt}")
    if not ckpt_found:
        record_fail("No TokenHMR checkpoint found. Run: bash fetch_data.sh inside the repo.")

    # SMPL files
    print()
    info("Checking SMPL model files:")
    for smpl in SMPL_FILES:
        p = base / smpl
        if p.exists():
            size_mb = p.stat().st_size / 1e6
            ok(f"  {smpl}  ({size_mb:.1f} MB)")
        else:
            record_fail(f"  Missing SMPL file: {smpl}")

    # Try importing tokenhmr
    print()
    info("Attempting to import TokenHMR:")
    sys.path.insert(0, str(base))
    try:
        import tokenhmr
        ok("tokenhmr package importable")
    except ImportError as e:
        record_fail(f"Cannot import tokenhmr: {e}")
    except Exception as e:
        record_warn(f"tokenhmr import raised: {e}")


# ════════════════════════════════════════════════════════════════════════════
# 5. EGOHUMANS DATA DIRECTORY
# ════════════════════════════════════════════════════════════════════════════
EGOHUMANS_DIRS = [
    "poses2d",
    "poses3d",
    "refine_poses3d",
    "fit_poses3d",
    "smpl",
    "init_smpl",
    "mesh_cam",
    "vis_smpl",
    "vis_fit_poses3d",
    "vis_smpl_cam_blender",
]

def check_egohumans_data(data_dir: str):
    header("5 · EgoHumans Output Directory")
    base = Path(data_dir)

    if not base.exists():
        record_fail(f"Data directory not found: {data_dir}")
        return

    ok(f"Data root: {base.resolve()}")

    for d in EGOHUMANS_DIRS:
        p = base / d
        if p.exists():
            npy_files = list(p.glob("**/*.npy"))
            ok(f"  {d:<30} ({len(npy_files)} .npy files)")
        else:
            record_warn(f"  Missing (optional or not yet generated): {d}/")

    # Deep-inspect each key directory
    for d in ["poses2d", "poses3d", "refine_poses3d", "smpl"]:
        p = base / d
        if p.exists():
            _inspect_npy_schema(p, d)


def _inspect_npy_schema(directory: Path, label: str):
    """Load the first .npy file found, print its schema."""
    import numpy as np

    # Search recursively for first .npy
    files = sorted(directory.glob("**/*.npy"))
    if not files:
        warn(f"    [{label}] No .npy files found to inspect")
        return

    sample = files[0]
    print(f"\n  {CYAN}Schema inspection → {label}/{sample.relative_to(directory)}{RESET}")
    try:
        raw = np.load(sample, allow_pickle=True)

        # Handle various storage formats
        if isinstance(raw, np.ndarray) and raw.ndim == 0:
            # scalar wrapper (allow_pickle dict)
            data = raw.item()
        else:
            data = raw

        _print_schema(data, indent=4, max_depth=3)

        # Extra checks
        if isinstance(data, dict):
            info(f"    Keys (person IDs?): {list(data.keys())[:5]} ...")
            first_val = next(iter(data.values()))
            if hasattr(first_val, "shape"):
                info(f"    Value shape: {first_val.shape}  dtype: {first_val.dtype}")
        elif isinstance(data, np.ndarray):
            info(f"    Array shape: {data.shape}  dtype: {data.dtype}")

    except Exception as e:
        record_warn(f"    Could not load {sample.name}: {e}")
        traceback.print_exc()


def _print_schema(obj, indent=4, max_depth=3, depth=0):
    """Recursively pretty-print the schema of a nested dict/array."""
    import numpy as np
    pad = " " * indent * (depth + 1)

    if depth >= max_depth:
        print(f"{pad}... (truncated at depth {max_depth})")
        return

    if isinstance(obj, dict):
        for k, v in list(obj.items())[:6]:
            if isinstance(v, np.ndarray):
                print(f"{pad}{BOLD}{k}{RESET}: ndarray  shape={v.shape}  dtype={v.dtype}")
            elif isinstance(v, dict):
                print(f"{pad}{BOLD}{k}{RESET}: dict  ({len(v)} keys)")
                _print_schema(v, indent, max_depth, depth + 1)
            elif isinstance(v, (list, tuple)):
                print(f"{pad}{BOLD}{k}{RESET}: {type(v).__name__}  len={len(v)}")
            else:
                print(f"{pad}{BOLD}{k}{RESET}: {type(v).__name__}  = {repr(v)[:60]}")
        if len(obj) > 6:
            print(f"{pad}... ({len(obj) - 6} more keys)")
    elif isinstance(obj, np.ndarray):
        print(f"{pad}ndarray  shape={obj.shape}  dtype={obj.dtype}")
    else:
        print(f"{pad}{type(obj).__name__}  = {repr(obj)[:80]}")


# ════════════════════════════════════════════════════════════════════════════
# 6. ARIA TRAJECTORY CSV  (optional)
# ════════════════════════════════════════════════════════════════════════════
ARIA_EXPECTED_COLS = [
    "timestamp_ns",
    "tx_world_device", "ty_world_device", "tz_world_device",
    "qx", "qy", "qz", "qw",
]

def check_aria_csv(csv_path: str):
    header("6 · Aria MPS Trajectory (optional)")
    if not csv_path:
        warn("No Aria CSV path provided. Pass --aria_csv to check.")
        return

    p = Path(csv_path)
    if not p.exists():
        record_fail(f"Aria CSV not found: {csv_path}")
        return

    try:
        import pandas as pd
        import numpy as np

        df = pd.read_csv(p)
        ok(f"Loaded: {p.name}  ({len(df)} rows, {len(df.columns)} columns)")
        info(f"Columns: {list(df.columns)}")

        missing_cols = [c for c in ARIA_EXPECTED_COLS if c not in df.columns]
        if missing_cols:
            record_warn(f"Missing expected Aria columns: {missing_cols}")
            info("Actual columns may use different naming. Check Aria MPS docs.")
        else:
            ok("All expected Aria columns present")

        # Timestamp range
        ts_col = next((c for c in df.columns if "timestamp" in c.lower()), None)
        if ts_col:
            ts = df[ts_col].values
            duration_s = (ts[-1] - ts[0]) / 1e9
            freq = len(ts) / duration_s if duration_s > 0 else 0
            ok(f"Timestamp range: {ts[0]} → {ts[-1]}")
            info(f"Duration: {duration_s:.2f} s  |  ~{freq:.1f} Hz")

        # Check for NaNs
        nan_counts = df[ARIA_EXPECTED_COLS].isnull().sum()
        if nan_counts.any():
            record_warn(f"NaN values found:\n{nan_counts[nan_counts > 0]}")
        else:
            ok("No NaN values in pose columns")

        # Quaternion norm check
        if all(c in df.columns for c in ["qx","qy","qz","qw"]):
            quats = df[["qx","qy","qz","qw"]].values
            norms = np.linalg.norm(quats, axis=1)
            bad = np.sum(np.abs(norms - 1.0) > 0.01)
            if bad > 0:
                record_warn(f"{bad} quaternions have norm ≠ 1 (threshold 0.01). Normalisation may be needed.")
            else:
                ok("Quaternion norms all ≈ 1.0")

    except Exception as e:
        record_fail(f"Failed to parse Aria CSV: {e}")
        traceback.print_exc()


# ════════════════════════════════════════════════════════════════════════════
# 7. COORDINATE FRAME PROBE
# ════════════════════════════════════════════════════════════════════════════
def check_coordinate_frames(data_dir: str):
    header("7 · Coordinate Frame Probe")
    import numpy as np

    base = Path(data_dir)

    for subdir in ["poses3d", "refine_poses3d"]:
        p = base / subdir
        if not p.exists():
            continue

        files = sorted(p.glob("**/*.npy"))
        if not files:
            continue

        raw = np.load(files[0], allow_pickle=True)
        data = raw.item() if (isinstance(raw, np.ndarray) and raw.ndim == 0) else raw

        print(f"\n  Probing {subdir}/{files[0].name}")
        try:
            if isinstance(data, dict):
                for pid, poses in list(data.items())[:2]:
                    if isinstance(poses, np.ndarray):
                        info(f"  person_id={pid}  shape={poses.shape}  dtype={poses.dtype}")
                        if poses.ndim >= 2:
                            mins = poses.reshape(-1, poses.shape[-1]).min(axis=0)
                            maxs = poses.reshape(-1, poses.shape[-1]).max(axis=0)
                            info(f"  coordinate range   min={np.round(mins,3)}   max={np.round(maxs,3)}")
                            # Heuristic: check if Z is up (positive range) or Y is up
                            z_range = maxs[2] - mins[2] if len(mins) > 2 else 0
                            y_range = maxs[1] - mins[1] if len(mins) > 1 else 0
                            if z_range > y_range:
                                info("  Likely Z-up coordinate system")
                            else:
                                info("  Likely Y-up coordinate system")
                            info("  → Compare this against Aria's world frame (Aria uses right-hand, Z-up)")
            elif isinstance(data, np.ndarray) and data.ndim >= 2:
                info(f"  shape={data.shape}  dtype={data.dtype}")
                mins = data.reshape(-1, data.shape[-1]).min(axis=0)
                maxs = data.reshape(-1, data.shape[-1]).max(axis=0)
                info(f"  coordinate range   min={np.round(mins,3)}   max={np.round(maxs,3)}")
        except Exception as e:
            warn(f"  Could not probe {subdir}: {e}")


# ════════════════════════════════════════════════════════════════════════════
# 8. FRAME ↔ TIMESTAMP MAPPING PROBE
# ════════════════════════════════════════════════════════════════════════════
def check_frame_timestamps(data_dir: str):
    header("8 · Frame ↔ Timestamp Mapping")
    base = Path(data_dir)

    # Common places EgoHumans stores timestamps
    candidates = [
        base / "timestamps.txt",
        base / "timestamps.npy",
        base / "frame_timestamps.csv",
        base.parent / "timestamps.txt",
        base.parent / "aria_timestamps.csv",
    ]

    found = [p for p in candidates if p.exists()]
    if found:
        for f in found:
            ok(f"Found: {f}")
    else:
        record_warn("No timestamp file found in standard locations")
        info("You will need to manually create a frame→timestamp map for Aria fusion")
        info("Check your raw EgoHumans sequence folder for 'timestamps.txt' or similar")
        info("Expected format:  frame_id,timestamp_ns")

    # Check if .npy filenames encode timestamps
    for subdir in ["poses2d", "poses3d"]:
        p = base / subdir
        if not p.exists():
            continue
        files = sorted(p.glob("**/*.npy"))[:5]
        if files:
            info(f"\n  Sample filenames in {subdir}/:")
            for f in files:
                print(f"    {f.name}")
            info("  → If filenames are numeric (e.g. 000123.npy), they may encode frame numbers")


# ════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════════════════════════════════
def print_summary():
    header("SUMMARY")
    if not ERRORS and not WARNINGS:
        print(f"  {GREEN}{BOLD}All checks passed. System is ready for the TokenHMR pipeline.{RESET}\n")
    else:
        if ERRORS:
            print(f"  {RED}{BOLD}{len(ERRORS)} ERROR(S). Fix before running the pipeline:{RESET}")
            for i, e in enumerate(ERRORS, 1):
                print(f"    {RED}{i}. {e}{RESET}")
        if WARNINGS:
            print(f"\n  {YELLOW}{BOLD}{len(WARNINGS)} WARNING(S). Review before running:{RESET}")
            for i, w in enumerate(WARNINGS, 1):
                print(f"    {YELLOW}{i}. {w}{RESET}")
    print()


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="TokenHMR + EgoHumans compatibility checker")
    parser.add_argument(
        "--data_dir",
        default=os.path.join(_DATA_ROOT, "01_tagging", "001_tagging", "processed_data"),
        help="Path to EgoHumans processed_data directory",
    )
    parser.add_argument(
        "--tokenhmr_dir",
        default=_TOKENHMR_ROOT,
        help="Path to cloned TokenHMR repository",
    )
    parser.add_argument(
        "--aria_csv",
        default=None,
        help="(Optional) Path to Aria MPS trajectory CSV (mps_slam_trajectory.csv)",
    )
    args = parser.parse_args()

    print(f"\n{BOLD}{CYAN}{'═'*60}")
    print("  TokenHMR × EgoHumans × Aria  Compatibility Checker")
    print(f"{'═'*60}{RESET}")

    check_python()
    check_cuda()
    check_packages()
    check_tokenhmr_repo(args.tokenhmr_dir)
    check_egohumans_data(args.data_dir)
    check_aria_csv(args.aria_csv)
    check_coordinate_frames(args.data_dir)
    check_frame_timestamps(args.data_dir)
    print_summary()


if __name__ == "__main__":
    main()
