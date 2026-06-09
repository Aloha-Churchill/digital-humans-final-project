# EgoHumans Viser Visualizer

Interactive 3D visualizer for EgoHumans dataset pipeline output using [viser](https://github.com/nerfstudio-project/viser). See report Section 3.5 (Visualization) for a description of the tool and its role in diagnostic assessment.

## Install

```bash
cd visualization
pip install -r requirements.txt
```

## Run

```bash
python main.py --data_root /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data
```

Open **http://localhost:8080** in a browser.

Options:
- `--host`  bind address (default `0.0.0.0`)
- `--port`  port number (default `8080`)
- `--no_cache`  ignore cached sequence index and rescan

## GUI Controls

| Section | Control | Description |
|---|---|---|
| Sequence | Big / Sub-sequence | Select which sequence to view |
| Frame | Slider | Step through frames |
| Frame | ▶ Play / ⏸ Pause | Toggle playback at ~5 fps |
| Layers | checkboxes | Toggle individual scene layers |
| Appearance | Point cloud size | COLMAP point size |
| Appearance | Skeleton line width | 3D limb line width |
| Appearance | Mesh opacity | SMPL mesh transparency |
| Appearance | Frustum scale | Camera frustum size |
| Appearance | Active camera (2D) | Camera used for 2D keypoint overlay |

## Data Layers

- **COLMAP point cloud**: sparse 3D reconstruction (loaded once per sub-sequence)
- **Camera frustums (ego)**: Aria fisheye cameras (blue)
- **Camera frustums (exo)**: GoPro/exo cameras (orange), optionally with images attached
- **3D skeleton**: COCO-17 keypoints from `poses3d/`
- **Refined skeleton**: from `refine_poses3d/` (lighter shade)
- **SMPL mesh**: world-space mesh from pre-computed vertices in `smpl/`
- **Camera images**: JPEG frames attached to frustums
- **2D keypoints overlay**: 133-pt whole-body keypoints drawn over selected camera image

## Coordinate System

The scene is rendered in the COLMAP world frame (Z-up). Viser's up-direction is set to `+z`.

## Notes

- Frame indices use 5-digit zero-padding (e.g. `00001`).
- SMPL faces are loaded from `../egohumans/egohumans/external/cliff/data/smpl/SMPL_NEUTRAL.pkl`.
- The sequence index is cached at `.cache/index.json`. Delete it or use `--no_cache` to rescan.
