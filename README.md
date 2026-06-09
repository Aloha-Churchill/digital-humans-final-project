# Multi-view SMPLify for EgoHumans


This is the repository for our (Konstantin Luncy, Simon Wadsack, and Aloha Churchill) final project for the Digital Humans class at ETH Zurich, during the Spring Semester 2026.


**Description:** Multi-view 3D human body reconstruction for the EgoHumans dataset. The pipeline takes TokenHMR monocular SMPL estimates, anchors them to known Aria head-rig positions, and refines body pose through multi-view 2D keypoint reprojection. Full methodology is described in the accompanying report: *Global 3D Human Reconstruction with Ego-centric Guidance* (ETH Zurich, 2026).

**Note:** There were equal contributions from all group members. The single "mono-commit" and ownership of the repository is to present a clean, public, code repository to be used in the final report.


---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Repository Structure](#repository-structure)
3. [Installation](#installation)
4. [Running the Pipeline](#running-the-pipeline)
5. [Evaluation](#evaluation)
6. [Ablation Study](#ablation-study)
7. [Visualizer](#visualizer)
8. [Cluster Usage](#cluster-usage)
9. [External Data](#external-data)

---

## Prerequisites

- Python 3.9+
- NVIDIA GPU with 8+ GB VRAM (tested on RTX 3090)
- CUDA 11.8+
- EgoHumans dataset (external drive, not included)
- TokenHMR repository cloned at `TokenHMR/`
- smplx Python library with SMPL neutral model

### External drive layout

The EgoHumans dataset is expected at:

```
/media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/
    01_tagging/001_tagging/
    02_lego/001_legoassemble/
    04_basketball/001_basketball/
    ...
```

Each sub-sequence contains:
- `colmap/` - COLMAP reconstruction (cameras, images, sparse point cloud)
- `ego/aria01..04/` - Aria ego-camera images and per-frame calibration
- `exo/cam01..15/` - Exo camera images
- `processed_data/` - poses2d, poses3d, smpl, and other outputs

---

## Repository Structure

```
digital_humans/
├── smplify_multiview/       # Refinement pipeline (main module)
│   ├── run.py               # Entry point: matching, snapping, optimization
│   ├── match.py             # Track-to-Aria person matching
│   ├── snap.py              # Head-rig snapping and orientation correction
│   ├── optimize.py          # L-BFGS multi-view SMPLify
│   ├── camera.py            # Differentiable projection (pinhole + fisheye)
│   ├── losses.py            # Geman-McClure reprojection loss, priors
│   ├── prior.py             # GMM and L2 pose priors
│   ├── run_ablations.py     # Ablation study runner
│   └── saved_graphs/        # Saved ablation result plots
├── visualization/           # Interactive 3D visualizer (viser)
│   ├── main.py              # Entry point
│   ├── loaders/             # Per-type data loaders
│   └── visualizer/          # Rendering modules
├── error_metrics/           # Evaluation scripts
│   ├── error_pve.py         # Per-vertex error vs GT SMPL
│   ├── error_pve_track.py   # PVE against raw TokenHMR tracks
│   ├── plot_metrics.py      # Comparison bar charts
│   ├── matching.py          # GT-to-reconstruction matching
│   └── SMPL_NEUTRAL.pkl     # SMPL faces (Git LFS)
├── convert_tokenhmr_to_npy.py  # Convert TokenHMR pkl to world-space npy
├── convert_track_pkl_to_npy.py # Convert PHALP track pkl to per-frame npy
├── check_system.py             # Verify environment before running
├── CITATIONS.md                # References and acknowledgements
└── environment.yml             # Conda environment spec
```

---

## Installation

### Create conda environment

```bash
conda env create -f environment.yml
conda activate eh
```

### Verify environment

```bash
python check_system.py --tokenhmr_dir TokenHMR
```

### SMPL neutral model

Copy `SMPL_NEUTRAL.pkl` to `error_metrics/` if it is not already present:

```bash
cp TokenHMR/data/smpl/SMPL_NEUTRAL.pkl error_metrics/
```

---

## Running the Pipeline

### Step 1: TokenHMR inference

Run TokenHMR on one exo camera to generate per-frame SMPL estimates:

```bash
conda activate eh
cd TokenHMR

python scripts/run_phalp.py \
  --video_path /media/aloha/.../01_tagging/001_tagging/exo/cam01/images \
  --save_path  /media/aloha/.../01_tagging/001_tagging/processed_data/tracks \
  --cfg_path   configs/demo.yaml \
  --save_mesh
```

`--save_mesh` is required. It writes `.npz` files with body-centered vertices and camera
translation parameters that the conversion script reads.

### Step 2: Convert to world-space npy

```bash
conda activate eh
cd /home/aloha/eth/digital_humans

python convert_tokenhmr_to_npy.py \
  --pkl_path   /media/aloha/.../01_tagging/001_tagging/processed_data/tracks/cam01/*.pkl \
  --colmap_dir /media/aloha/.../01_tagging/001_tagging/colmap \
  --cam_name   cam01 \
  --out_dir    /media/aloha/.../01_tagging/001_tagging/processed_data/smpl_tokenhmr
```

Output: `processed_data/smpl_tokenhmr/{frame:05d}.npy` with world-space SMPL vertices.

### Step 2b: Temporal tracking (required for smplify_multiview)

```bash
python convert_track_pkl_to_npy.py \
  --pkl_dir    /media/aloha/.../01_tagging/001_tagging/processed_data/tracks/cam01 \
  --colmap_dir /media/aloha/.../01_tagging/001_tagging/colmap \
  --cam_name   cam01 \
  --out_dir    /media/aloha/.../01_tagging/001_tagging/processed_data/smpl_track
```

### Step 3: SMPLify multiview refinement

```bash
conda activate eh
cd /home/aloha/eth/digital_humans

python -m smplify_multiview.run \
  --sub_seq_path /media/aloha/.../01_tagging/001_tagging \
  --cam          cam01 \
  --matching_method stable \
  --device cuda \
  --verbose \
  2>&1 | tee /tmp/smplify_run.log
```

Outputs written to `processed_data/`:
- `smpl_snapped/{frame:05d}.npy` - vertices after head-rig snap only
- `smpl_refined/{frame:05d}.npy` - vertices after snap and optimization
- `smpl_refined/params/{frame:05d}.npy` - full SMPL params for re-running forward pass

#### Key options

| Flag | Default | Description |
|------|---------|-------------|
| `--cam` | `cam01` | Exo camera providing TokenHMR input |
| `--matching_method` | `stable` | `stable`, `trajectory`, or `greedy` |
| `--no_snap` | off | Skip head-rig snapping |
| `--camera_mode` | `all` | `all`, `exo_only`, or `ego_only` |
| `--frames N M` | all | Run only frames N through M |
| `--device` | `cpu` | `cuda` recommended |
| `--n_iters` | 50 | Max L-BFGS iterations per stage |
| `--w_tokenhmr` | 10.0 | Weight on TokenHMR pose prior |

#### Diagnostic log greps

```bash
# MPJPE at each pipeline stage (raw, snap, optimized)
grep "raw=.*snap=.*opt=" /tmp/smplify_run.log

# Camera coverage per person per frame
grep "camera(s) available" /tmp/smplify_run.log

# Matching decisions and fallback events
grep -E "seq-match|traj-match|invalidated|Fallback|Final mapping" /tmp/smplify_run.log
```

---

## Evaluation

Compute per-vertex error (PVE) and MPJPE against EgoHumans GT SMPL:

```bash
conda activate eh
cd /home/aloha/eth/digital_humans

# PVE: refined results vs GT SMPL
python error_metrics/error_pve.py \
  --sub_seq_path /media/aloha/.../01_tagging/001_tagging \
  --pred_dir     processed_data/smpl_refined \
  --smpl_pkl     error_metrics/SMPL_NEUTRAL.pkl

# PVE: snapped results only
python error_metrics/error_pve.py \
  --sub_seq_path /media/aloha/.../01_tagging/001_tagging \
  --pred_dir     processed_data/smpl_snapped \
  --smpl_pkl     error_metrics/SMPL_NEUTRAL.pkl

# Multi-method comparison plot
python error_metrics/plot_metrics.py \
  --sub_seq_path /media/aloha/.../01_tagging/001_tagging \
  --smpl_pkl     error_metrics/SMPL_NEUTRAL.pkl \
  --out_dir      error_metrics/tagging
```

Saved plots go to `error_metrics/{sequence_name}/`.

---

## Ablation Study

Run the full ablation suite to evaluate the contribution of each pipeline component:

```bash
conda activate eh
cd /home/aloha/eth/digital_humans

python -m smplify_multiview.run_ablations \
  --sub_seq_path /media/aloha/.../01_tagging/001_tagging \
  --cam   cam01 \
  --frames 1 50 \
  --device cuda

# Regenerate plots from a saved results.json without re-running
python -m smplify_multiview.run_ablations \
  --sub_seq_path /media/aloha/.../01_tagging/001_tagging \
  --plot_only
```

Results are written to `processed_data/ablation_analysis/`. See
`smplify_multiview/README.md` for a description of each ablation variant.

Pre-computed results for three sequences are saved under `smplify_multiview/saved_graphs/`.

---

## Visualizer

Interactive 3D browser-based visualizer using viser:

```bash
conda activate eh
cd /home/aloha/eth/digital_humans

python visualization/main.py \
  --data_root /media/aloha/.../data \
  --host 0.0.0.0 \
  --port 8080
```

Open `http://localhost:8080` in a browser.

### Available layers

- COLMAP sparse point cloud
- Camera frustums (ego Aria cameras in blue, exo cameras in orange)
- 3D skeleton from `poses3d/` (COCO-17 joints)
- Refined skeleton from `refine_poses3d/`
- GT SMPL mesh from `smpl/`
- TokenHMR raw mesh from `smpl_tokenhmr/`
- Snapped mesh from `smpl_snapped/`
- Refined mesh from `smpl_refined/`
- Ablation variant meshes from `smpl_ablation/`
- 2D keypoint overlays per camera
- Camera images attached to frustums

### Keypoint overlay tool

```bash
python visualization/dump_keypoint_overlays.py \
  --sub_seq_paths /media/aloha/.../01_tagging/001_tagging \
  --cams aria01 aria02 aria03 aria04 \
  --frames 30 60 90 120 150 \
  --out_dir /tmp/kp_overlays
```

---

## Cluster Usage

All paths are auto-detected at runtime. The pipeline runs on `student-cluster2`
without code changes, provided the external drive is mounted at the same path.

### Setting up on the cluster

```bash
# Copy the environment
conda env create -f environment.yml
conda activate eh

# Verify GPU access
python check_system.py --tokenhmr_dir /path/to/TokenHMR
```

### Visualizer with port forwarding

```bash
# On your LOCAL machine: open a forwarded tunnel
ssh -L 8080:localhost:8080 user@student-cluster2

# On the CLUSTER: launch the visualizer
conda activate eh
python visualization/main.py --data_root /media/aloha/.../data --port 8080
```

---

## External Data

The following are NOT included in this repository:

- `TokenHMR/` and `egohumans/` full clones (3.8 GB checkpoints, 676 MB assets)
- EgoHumans dataset files (62 GB, stored on external drive)
- `error_metrics/SMPL_NEUTRAL.pkl` (38 MB, copy from TokenHMR manually)

The `error_metrics/SMPL_NEUTRAL.pkl` file is tracked in Git LFS. After cloning,
run `git lfs pull` to retrieve it.

---

## License

Research use only. This project uses EgoHumans dataset, TokenHMR, and the SMPL body model,
each with its own license. See their respective project pages for terms.

See [CITATIONS.md](CITATIONS.md) for full references.
