# Modified EgoHumans Files

This directory contains **only the files added or modified from the upstream EgoHumans repository**.
The full upstream repo lives at `../egohumans/` locally and is excluded from version control
because `egohumans/egohumans/` and `egohumans/assets/` are ~676 MB.

Upstream: https://github.com/rawalkhirodkar/egohumans

## Files Changed

### `blender_animation_script.py` *(new)*
Blender Python script for rendering SMPL mesh animations. Run inside Blender's scripting workspace.

### `scripts/data_process/0_undistort_images.sh`
**What changed:** `SEQUENCE_ROOT_DIR` updated from the original author's path to
`/media/aloha/data/data` (local external drive mount). Active sequence set to
`01_tagging / 001_tagging`.

### `scripts/vis/0_poses3d.sh`
**What changed:** `SEQUENCE_ROOT_DIR` updated; active sequence set to `01_tagging / 001_tagging`.

### `scripts/vis/1_smpl.sh`
**What changed:** `SEQUENCE_ROOT_DIR` updated; active sequence set to `01_tagging / 001_tagging`.

### `scripts/vis/2_smpl_blender.sh`
**What changed:** `SEQUENCE_ROOT_DIR` updated from original author's path to
`/media/aloha/data/data`.

## How to apply

Drop these files into your local egohumans clone:
```bash
cp modified_deps/egohumans/blender_animation_script.py  egohumans/blender_animation_script.py
cp modified_deps/egohumans/scripts/data_process/0_undistort_images.sh \
   egohumans/scripts/data_process/0_undistort_images.sh
cp modified_deps/egohumans/scripts/vis/0_poses3d.sh    egohumans/scripts/vis/0_poses3d.sh
cp modified_deps/egohumans/scripts/vis/1_smpl.sh       egohumans/scripts/vis/1_smpl.sh
cp modified_deps/egohumans/scripts/vis/2_smpl_blender.sh egohumans/scripts/vis/2_smpl_blender.sh
```
