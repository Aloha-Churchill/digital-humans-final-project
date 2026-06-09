# Modified TokenHMR Files

This directory contains **only the files modified from the upstream TokenHMR repository**.
The full upstream repo lives at `../TokenHMR/` locally and is excluded from version control
because `TokenHMR/data/` contains ~3.8 GB of model checkpoints.

Upstream: https://github.com/syguan96/TokenHMR

## Files Changed

### `tokenhmr/demo.py`
**What changed:**
- Replaced the ViTDet cascade-mask-rcnn detector (requires ViTDet weights download) with the
  standard `mask_rcnn_R_50_FPN_3x` Detectron2 model zoo preset for easier reproducibility.
- Added `np.savez(...)` export at the end of per-person inference to save
  `{img_fn}_{person_id}.npz` containing `verts` (6890×3 body-centered vertices) and `cam_t`
  (camera translation). This `.npz` output is required by `convert_tokenhmr_to_npy.py` to
  project meshes into world space.

### `tokenhmr/track.py`
**What changed:**
- `Human4DConfig` now hard-codes `checkpoint` and `model_config` to the local paths under
  `TokenHMR/data/checkpoints/` so the CLI does not require `+checkpoint=...` flags every run.
- The default PHALP detector is overridden from `vitdet` to `maskrcnn` at runtime inside
  `main()`. PHALP's upstream default is ViTDet-H (cascade mask-rcnn with a ViT-H backbone),
  which requires ~3.5 GB VRAM on top of TokenHMR and the RPN model, exceeding 6 GB GPUs.
  The `maskrcnn` detector (RegNetY-4GF FPN) uses ~400 MB and fits comfortably. Body pose
  quality is unaffected; only the bounding-box detection step changes.
  To force ViTDet-H (e.g. on a 16+ GB GPU), pass `phalp.detector=vitdet` on the CLI.

## How to apply

Drop these files into your local TokenHMR clone:
```bash
cp modified_deps/TokenHMR/tokenhmr/demo.py  TokenHMR/tokenhmr/demo.py
cp modified_deps/TokenHMR/tokenhmr/track.py TokenHMR/tokenhmr/track.py
```
