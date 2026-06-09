# error_metrics

Compute error metrics between SMPL ground-truth meshes and TokenHMR reconstructions, with automatic
GT↔reconstruction matching based on 2D bounding boxes and depth. Evaluation results using these
scripts are presented in the accompanying report, Section 4 (Experiments).

## What is in this folder

- `error_metrics.py`: CLI entry point to compute MPJPE, PA-MPJPE, and MVE for a frame.
- `matching.py`: GT↔reconstruction matching using projected meshes, detection bboxes, and depth.
- `SMPL_NEUTRAL.pkl`: SMPL model used to compute joints from vertices.

## Data layout assumptions

The scripts read data from two different locations:

1) **Per-frame SMPL data** (ground truth and reconstructions)
   - GT: `<sub_seq_path>/processed_data/smpl/<frame_id:05d>.npy`
   - TokenHMR recon: `<sub_seq_path>/processed_data/smpl_tokenhmr/<frame_id:05d>.npy`

2) **COLMAP model** (camera intrinsics/extrinsics for projection)
   - Default search: `<sub_seq_path>/colmap/` or `<sub_seq_path>/colmap/workplace/`
   - Override via `--colmap_dir` if your COLMAP folder lives elsewhere.

3) **Detection bboxes** (for matching)
   - Default: `detections_exo.pkl` in the project root
   - Override via `--bb_pickle` if stored elsewhere.

If your data lives in different folders, use the CLI flags below.

## Usage

From the project root (one level above `error_metrics/`):

```powershell
uv run python -m error_metrics.error_metrics --mode metrics --sub_seq_path .\data\01_tagging\001_tagging\ --frame_id 1
```

### When your COLMAP folder is elsewhere

```powershell
uv run python -m error_metrics.error_metrics --mode metrics --sub_seq_path .\data\01_tagging\001_tagging\ --frame_id 1 --colmap_dir .\001_tagging\media\rawalk\disk1\rawalk\datasets\ego_exo\camera_ready\01_tagging\001_tagging\colmap
```

The code will automatically use `<colmap_dir>/workplace` if that is where `cameras.txt` lives.

### When detections are stored elsewhere

```powershell
uv run python -m error_metrics.error_metrics --mode metrics --sub_seq_path .\data\01_tagging\001_tagging\ --frame_id 1 --bb_pickle .\path\to\detections_exo.pkl
```

## CLI flags

- `--mode`: `metrics` (default) or `visualize`
- `--sub_seq_path`: root of the sub-sequence (must contain `processed_data/`)
- `--frame_id`: frame index (integer, will be zero-padded to 5 digits)
- `--cam`: camera name used in COLMAP and detections (default: `cam01`)
- `--event_name`: event name in detection keys (default: last folder name of `sub_seq_path`)
- `--bb_pickle`: path to `detections_exo.pkl`
- `--colmap_dir`: explicit path to COLMAP model directory
- `--depth_weight`: weight for depth term in matching cost (default: `0.3`)
- `--no_auto_match`: disable automatic matching and use manual mapping in `error_metrics.py`

## How matching works (short)

1) Project each reconstruction mesh into the camera image using COLMAP intrinsics/extrinsics.
2) Build a 2D bbox for each reconstruction from projected vertices.
3) Compare those to the detection bboxes using IoU and a depth consistency term.
4) Use the best assignment to map reconstructions to GT ids.

## Common path changes

If your data does not follow the repository defaults, update these flags:

- `--sub_seq_path`: must point to the sub-sequence that contains `processed_data/`.
- `--colmap_dir`: use when COLMAP is stored under a separate dataset tree.
- `--bb_pickle`: use when detections are not in the project root.
- `--cam`: use the camera name that appears inside COLMAP image names (e.g., `cam01`).

## Notes

- Metrics are computed in meters because SMPL vertices are in meters.
- The SMPL warning about 10 shape coefficients is expected with the provided model.

