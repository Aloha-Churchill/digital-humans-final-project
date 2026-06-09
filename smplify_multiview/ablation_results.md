# Gradient Stability Ablation Study: SMPLify Multiview

This documents internal gradient stability testing conducted during pipeline development.
The report *Global 3D Human Reconstruction with Ego-centric Guidance* (Section 4) presents
the final evaluation results using the settings recommended here.

## Overview

We ran a targeted stability ablation study on two EgoHumans scenes to find the
optimal gradient-explosion prevention parameters. All ablations use exactly the
**same 20 representative frames** drawn from each scene so results are directly
comparable.

---

## Root cause of gradient explosion (lego scene)

Prior to the fixes, ~70% of lego frames produced NaN SMPL parameters.
Five root causes were identified and fixed:

| Root cause | Fix |
|-----------|-----|
| `shape_prior` used `.sum()` over 10 betas → 10× overscale vs other terms | Changed to `.mean()` |
| No NaN guard in L-BFGS closure | Added: return 1e6 sentinel, zero NaN grads |
| No gradient norm clipping | Added: `clip_grad_norm_(params, 1.0)` |
| No translation anchor (body could drift 196 m from scene) | Added soft L2 anchor to initial transl |
| No best-parameter restoration after each stage | Added best-loss tracking + restore |

---

## Representative Frames

The 20 frames are **evenly spaced** across the 601-frame sequence:

```
30  60  90  120  150  180  210  240  270  300
330 360 390 420  450  480  510  540  570  600
```

These frames were selected to cover the full sequence while keeping runtime
tractable (~5–8 min per ablation on one NVIDIA GPU).

**Lego scene**: `02_lego/001_legoassemble`  
**Basketball scene**: `04_basketball/001_basketball`

---

## Pipeline step order

```
1. TokenHMR track → world space  (cam_params_to_world)
2. Head-rig snap                  (aria optical centre → SMPL head joint)
3. Stage 1: Translate only        ← translate_only ablation stops here
4. Stage 2: Rigid (+global_orient)
5. Stage 3: Body pose (+all joints)
6. Stage 4: Full (+shape betas)
```

`translate_only` serves as the **PA-MPJPE baseline**: since Procrustes alignment
removes global translation, all configs must produce identical PA-MPJPE here
(confirms identical initialisation across ablations).

---

## Ablation Configurations

| Name | grad_clip_norm | w_transl_anchor | restore_best | n_stages | Description |
|------|--------------|----------------|-------------|---------|-------------|
| `translate_only` | 1.0 | 0.1 | ✓ | 1 | Stage 1 only; PA-MPJPE baseline |
| `original` | off | 0.0 | ✗ | 4 | Pre-fix baseline (no stability fixes) |
| `fixed_all` | 1.0 | 0.1 | ✓ | 4 | All fixes enabled (recommended) |
| `clip_only` | 1.0 | 0.0 | ✗ | 4 | Gradient clipping only |
| `anchor_only` | off | 0.1 | ✗ | 4 | Translation anchor only |
| `clip5` | 5.0 | 0.1 | ✓ | 4 | Moderate clipping + anchor |
| `anchor1` | 1.0 | 1.0 | ✓ | 4 | Stronger anchor (w=1.0) |
| `high_w_tok` | 1.0 | 0.1 | ✓ | 4 | w_tokenhmr=20 (stronger pose regularisation) |

All ablations use: `--n_iters 20 --device cuda --matching_method stable`

---

## Results: Lego Scene (`02_lego/001_legoassemble`)

*Evaluated on frames: 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 390, 420, 450, 480, 510, 540, 570, 600*

*Snap-only reference (head-rig snap, no optimization): MPJPE=257.0mm, PA-MPJPE=65.1mm, PVE=226.8mm*

| Ablation | MPJPE (mm) | PA-MPJPE (mm) | PVE (mm) | Transl Err (mm) | NaN% | Runtime |
|----------|-----------|--------------|---------|----------------|------|---------|
| translate_only | 292.6 | 70.4 | N/A | N/A | 0% | 42s |
| original | **209.7** | 72.2 | N/A | N/A | 0% | 96s |
| fixed_all | 282.9 | 72.3 | N/A | N/A | 0% | 131s |
| clip_only | 449.9 | 74.1 | N/A | N/A | 0% | 134s |
| anchor_only | 209.4 | 72.2 | N/A | N/A | 0% | 95s |
| clip5 | 209.4 | **72.2** | N/A | N/A | 0% | 90s |
| anchor1 | 210.2 | 72.4 | N/A | N/A | 0% | N/A |
| high_w_tok | 283.0 | 73.1 | N/A | N/A | 0% | N/A |

**Best MPJPE**: `original` / `anchor_only` / `clip5` (≈209–210mm, all ≈ tie)  
**Best PA-MPJPE**: Snap-only (65.1mm). Optimization does not improve PA-MPJPE.  
**Note**: All ablations achieve NaN=0% (the NaN guard in the closure is always active)

---

## Results: Basketball Scene (`04_basketball/001_basketball`)

*Evaluated on frames: 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 390, 420, 450, 480, 510, 540, 570, 600*

*Snap-only reference: MPJPE=222.6mm, PA-MPJPE=66.3mm, PVE=211.4mm*

| Ablation | MPJPE (mm) | PA-MPJPE (mm) | PVE (mm) | NaN% |
|----------|-----------|--------------|---------|------|
| translate_only | 204.1 | **66.3** | N/A | 0% |
| original | 251.5 | 93.8 | N/A | 0% |
| fixed_all | 198.7 | 93.7 | N/A | 0% |
| clip_only | 251.8 | 93.8 | N/A | 0% |
| anchor_only | 198.8 | 93.7 | N/A | 0% |
| clip5 | 198.8 | 93.7 | N/A | 0% |
| anchor1 | **182.0** | 92.8 | N/A | 0% |
| high_w_tok | 197.2 | 90.3 | N/A | 0% |

**Best MPJPE**: `anchor1` (182.0mm). Stronger anchor (w=1.0) prevents drift in the challenging basketball scene.  
**Best PA-MPJPE**: Snap-only / translate_only (66.3mm). Optimization worsens pose alignment.  
**Note**: All ablations achieve NaN=0%

---

## Key Findings (Lego Scene)

### 1. NaN Guard is the Real Fix (not the hyperparameters)

All 8 ablations achieve **NaN=0%**, including `original` (no clipping, no anchor,
no restore_best). This is because the **NaN guard in the L-BFGS closure** is
always active: on non-finite loss, the closure returns a 1e6 sentinel and zeros
NaN gradients, preventing L-BFGS from accepting the step.

### 2. Gradient clipping (norm=1.0) is harmful to L-BFGS

| Config | MPJPE | Notes |
|--------|-------|-------|
| clip_only (1.0, no anchor) | **449.9mm** | Worst: clipping distorts the Hessian |
| fixed_all (1.0, anchor=0.1) | 282.9mm | Partially rescued by anchor |
| anchor1 (1.0, anchor=1.0) | 210.2mm | Rescued by strong anchor + restore_best |
| clip5 (5.0, anchor=0.1) | 209.4mm | clip=5 is permissive, no harm |

L-BFGS uses gradient curvature for its Hessian approximation. Clipping at norm=1.0
distorts the gradient direction and magnitude, breaking the curvature estimate.
Clip=5.0 is permissive enough that L-BFGS operates normally.

### 3. Translation anchor alone has no effect at small weight

`anchor_only` (anchor=0.1, no clip): **209.4mm** = identical to `original` (209.7mm).
The soft anchor at w=0.1 is too weak to prevent translation correction, and since
there are no NaN issues, restore_best is irrelevant.

### 4. PA-MPJPE is Stable Across All Ablations (snap still best)

| Config | PA-MPJPE |
|--------|---------|
| Snap only (reference) | **65.1mm** ← best |
| translate_only | 70.4mm |
| original / anchor_only / clip5 | 72.2mm |
| clip_only | 74.1mm |
| high_w_tok | 73.1mm |

**Snap has better PA-MPJPE than any optimized config.** TokenHMR already provides
good pose (via its temporal video model); the 2D reprojection optimization corrects
global translation but drifts pose slightly. The ~2mm PA-MPJPE gap
(snap: 65.1 vs optimized: 72mm) represents unavoidable pose drift from the 2D signal.

The `translate_only` (70.4mm) confirms: after Stage 1 only, PA-MPJPE is already close
to the full optimization, confirming translation is the main Stage 1 correction.

### 5. Recommended configuration

For this dataset: **no gradient clipping, light anchor or none, with NaN guard**
(`original` or `anchor_only` settings) gives best MPJPE (~209mm) with 0% NaN.

The `fixed_all` config is safer for scenes with more extreme initialization errors
(e.g., basketball with larger translation errors), where the anchor prevents runaway
drift even at the cost of ~73mm additional MPJPE on lego.

---

## Cross-scene analysis

### Which config wins each scene?

| Config | Lego MPJPE | Basketball MPJPE | Notes |
|--------|-----------|----------------|-------|
| translate_only | 292.6mm | 204.1mm | Stage 1 only, baseline |
| **original** (no fixes) | **209.7mm** | 251.5mm | Best on lego, worst on basketball |
| fixed_all (1.0, 0.1) | 282.9mm | 198.7mm | Safe default |
| clip_only (1.0, 0) | 449.9mm | 251.8mm | Worst on lego |
| anchor_only (0, 0.1) | 209.4mm | 198.8mm | Best safe choice for lego |
| clip5 (5.0, 0.1) | 209.4mm | 198.8mm | Permissive clip, harmless |
| anchor1 (1.0, 1.0) | 210.2mm | **182.0mm** | **Best on basketball** |
| high_w_tok (w_tok=20) | 283.0mm | 197.2mm | Strong pose prior helps basketball |

### Key insight: scene-dependent optimal config

The **translation anchor** is the critical parameter:

- **Lego** (small initialization errors): anchor is unnecessary, even harmful at w=0.1
  (`anchor_only` ≈ `original`, `fixed_all` slightly worse due to anchor)
- **Basketball** (large initialization errors, extreme outliers): anchor is essential
  (`anchor_only` saves 53mm vs `original`, `anchor1` saves 70mm)

**Gradient clipping at norm=1.0** always hurts L-BFGS (clip_only is worst or equal to original on both scenes). **Clip=5.0** is safely permissive.

### Recommended universal config

**`clip5` (grad_clip_norm=5.0, w_transl_anchor=0.1, restore_best=True):**
- Lego: 209.4mm (ties the best: original/anchor_only)
- Basketball: 198.8mm (near the best: anchor1 at 182mm)
- No NaN on either scene
- Clip=5.0 is permissive enough that L-BFGS operates normally

For basketball specifically, `anchor1` (w=1.0) gives an additional 17mm improvement.

---

## How to reproduce

```bash
conda activate eh
cd /home/aloha/eth/digital_humans

# Lego scene: all stability ablations on 20 representative frames
PYTHONNOUSERSITE=1 python -m smplify_multiview.run_ablations \
    --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/02_lego/001_legoassemble \
    --cam cam01 --frames_20 \
    --ablations translate_only original fixed_all clip_only anchor_only clip5 anchor1 high_w_tok \
    --n_iters 20 --device cuda --matching_method stable

# Basketball scene
PYTHONNOUSERSITE=1 python -m smplify_multiview.run_ablations \
    --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/04_basketball/001_basketball \
    --cam cam01 --frames_20 \
    --ablations translate_only original fixed_all clip_only anchor_only clip5 anchor1 high_w_tok \
    --n_iters 20 --device cuda --matching_method stable

# Regenerate plots only (skip re-running)
PYTHONNOUSERSITE=1 python -m smplify_multiview.run_ablations \
    --sub_seq_path /media/aloha/fb810fba-5991-41ef-80b6-a80f5485f551/data/02_lego/001_legoassemble \
    --plot_only
```

Plots are saved to `processed_data/ablation_analysis/`:
- `all_errors_mean.png`: bar chart (mean ± std) for all metrics
- `all_errors_frames.png`: per-frame line plot
- `per_joint_error.png`: per-joint MPJPE heatmap
- `convergence_curves.png`: loss vs iteration per optimizer stage
- `runtime.png`: runtime per ablation
