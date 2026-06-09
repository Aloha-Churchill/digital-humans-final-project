# smplify_multiview

Multi-view SMPLify pipeline for EgoHumans. Takes TokenHMR track outputs, anchors them using known Aria head-rig positions, and refines body pose through L-BFGS optimization over 2D keypoint reprojection from exo and ego cameras.

The full methodology is described in the accompanying report *Global 3D Human Reconstruction with Ego-centric Guidance*, Section 3 (Method).

---

## Module layout

| File | Purpose |
|------|---------|
| `run.py` | CLI entry point: matching, snapping, and optimization per frame |
| `match.py` | Track-to-Aria person matching |
| `snap.py` | Head-rig snapping and root-orientation correction |
| `optimize.py` | Multi-view 2D SMPLify optimization loop |
| `camera.py` | Differentiable projection (pinhole + fisheye) |
| `losses.py` | Geman-McClure reprojection loss, TokenHMR and shape priors |
| `prior.py` | GMM pose prior (MaxMixture) plus L2 fallback |

---

## Coordinate systems

EgoHumans uses a Z-up right-handed world frame established by COLMAP. See report Section 3.4 (Pre-processing: Unifying Coordinate Frames).

| Symbol | Meaning | Convention |
|--------|---------|-----------|
| `R_wc` | world-to-cam rotation | COLMAP: `x_cam = R_wc @ x_world + t_wc` |
| `R_cw = R_wc.T` | cam-to-world rotation | columns are camera axes in world space |
| `aria_t_world` | Aria optical centre in world | `= -R_wc.T @ t_wc` |
| `world_up` | `(0, 0, 1)` | always Z-up |

---

## Step 0: TokenHMR initialisation (camera space to world space)

TokenHMR outputs SMPL parameters in camera space using a virtual focal length. `cam_params_to_world()` in `snap.py` converts them to world space, implementing the depth recovery and camera-to-world transform from report Section 3.4.

**Virtual camera scale correction** (report equation: `t_z_real = t_z_virt * f_COLMAP / f_virt`):

```
f_virtual = (5000 / 256) * max(image_width, image_height)
scale       = f_colmap / f_virtual
cam_t_real  = (tx, ty, tz_virt * scale)
```

**Pelvis in camera space:**

```
J_pelvis_cam = J_pelvis_body(transl=0) + cam_t_real
```

**Converting to world space** (report equation: `p_world = R_cw (p_cam - t)`):

```
transl_world = R_wc.T @ (J_pelvis_cam - t_wc)
```

**Rotating global orientation to world frame** (report equation: `R_root_world = R_cw R_root_cam`):

```
R_go_world = R_wc.T @ R_go_cam
go_world   = log(R_go_world)
```

---

## Step 1: Global Position Correction via Head-rig Snap

This is the primary translation correction. The Meta Aria glasses provide precise world-frame head position. We snap the SMPL mesh so that SMPL head joint 15 aligns with the Aria optical centre. See report Section 3.3 (Optimizations).

This correction is a pure rigid translation: pose and shape remain unchanged.

**Translation correction:**

```
J_head_current = SMPL(go, bp, betas, transl).joints[15]
dt             = p_aria - J_head_current       (p_aria = Aria optical centre in world)
transl_new     = transl + dt
```

**Orientation correction:** when TokenHMR's global orientation in world space is wrong (spine tilt), the spine-up direction `R_root[:, 1]` is realigned to world Z-up using a shortest-arc rotation:

```
k     = (spine_up x world_up) / ||.||
theta = arccos(spine_up . world_up)
K     = skew_symmetric(k)
R_correction = I + sin(theta) K + (1 - cos(theta)) K^2
R_root_new   = R_correction @ R_root
go_new       = log(R_root_new)
```

After rotating, a second translation correction re-anchors the head joint to `p_aria`.

---

## Step 2: Pose Optimization

After snapping, SMPL parameters are refined by minimising a loss across all available cameras. The loss function implements Equation 1 from the report:

```
L_pose = w_kp2d   * L_kp2d
       + w_tok    * L_tokenhmr
       + w_prior  * L_pose_prior
       + w_shape  * L_shape
       + w_angle  * L_angle_limit
```

Weights used in the report evaluation (`w_kp2d=1.0`, `w_tok=10.0`, `w_prior=1.0`, `w_shape=1.0`, `w_angle=0.5`).

### L_kp2d (2D projection loss)

Geman-McClure robust kernel comparing projected SMPL joints to ViTPose 2D keypoints:

```
r_cj      = ||uv_pred_cj - uv_gt_cj||_2          (pixel distance)
rho(r; s) = r^2 / (s^2 + r^2)                     (s = 100 px; outliers capped at 1)
L_kp2d_c  = sum_j [w_cj * rho(r_cj)] / sum_j w_cj
L_kp2d    = (1/C) sum_c L_kp2d_c
```

`w_cj = conf_cj * mask_j`. Face joints (COCO 0-4) are zeroed by `COCO17_WEIGHT_MASK`.

### L_tokenhmr (TokenHMR regularization)

MSE term anchoring the optimised pose near the snapped TokenHMR prediction (kept fixed during optimization). Prevents the single-camera 2D loss from collapsing the pose, as discussed in report Section 3.3.

```
L_tokenhmr = ||body_pose - body_pose_ref||^2 + 0.1 * ||beta - beta_ref||^2
```

### L_pose_prior, L_shape, L_angle_limit

```
L_pose_prior  = GMM prior from smpl_prior/gmm_08.pkl, or L2 fallback
L_shape       = ||beta||^2
L_angle_limit = sum_{j in {3,4,16,17}} (bp[j*3+1]^2 + bp[j*3+2]^2)   (elbow/knee hinge)
```

### Staged optimisation

Four sequential stages as described in report Section 3.3, unlocking parameters progressively:

| Stage | Parameters | Max iters |
|-------|-----------|-----------|
| Translation | translation only | 30 |
| Rigid | translation + global rotation | 30 |
| Body pose | translation + rotation + all joints | 50 |
| Full | all including shape betas | 30 |

Optimiser: L-BFGS with strong Wolfe line search. Early stopping when relative loss change falls below `tolerance=1e-4`.

---

## Camera models

### Pinhole (exo camera)

```
x_cam = R_wc @ X_world + t_wc
u     = fx * (x_cam[0] / x_cam[2]) + cx
v     = fy * (x_cam[1] / x_cam[2]) + cy
```

### Fisheye: radtanthinprsim (Aria cameras)

15-parameter fisheye model loaded from per-frame `ego/<aria>/calib/` txt files. See report Section 3.4 (Camera Distortion).

Parameters: `[f, cx, cy, k0..k5, p0, p1, s0..s3]`.

```
(a, b)  = (x_cam[0]/x_cam[2], x_cam[1]/x_cam[2])
r       = sqrt(a^2 + b^2)
theta   = arctan(r)
theta_d = theta * (1 + k0*theta^2 + k1*theta^4 + k2*theta^6 + k3*theta^8 + k4*theta^10 + k5*theta^12)
(xr,yr) = (a, b) * (theta_d / r)                    [theta_d/r -> 1 as r -> 0]
          + tangential correction (p0, p1)
          + thin-prism correction (s0..s3)
u_px    = f * xr_final + cx
```

---

## Track-to-Aria matching (`match.py`)

Before snapping, each PHALP track must be associated with a known Aria wearer.

| Method | `--matching_method` | Description |
|--------|--------------------|----|
| Stable | `stable` | Majority-vote sequence-level assignment with per-frame 2 m threshold validation |
| Trajectory | `trajectory` | Velocity-correlation between track and Aria head displacements |
| Greedy | `greedy` | Per-frame nearest-neighbour by world-space pelvis distance |

---

## Output files

| Directory | Content |
|-----------|---------|
| `processed_data/smpl_snapped/` | vertices after snap only |
| `processed_data/smpl_refined/` | vertices after snap and optimiser |
| `processed_data/smpl_refined/params/` | full SMPL params dict |
| `processed_data/track_mapping/` | cached matching JSON |

```python
data = np.load(path, allow_pickle=True).item()
# -> {'aria01': {'vertices': np.ndarray(6890, 3)}, 'aria02': ...}
```

---

## Quick start

```bash
conda activate eh
cd /home/aloha/eth/digital_humans

python -m smplify_multiview.run \
  --sub_seq_path /media/aloha/.../01_tagging/001_tagging \
  --cam cam01 \
  --matching_method stable \
  --device cuda \
  --verbose \
  2>&1 | tee /tmp/smplify_run.log
```

Useful diagnostic greps:

```bash
grep "raw=.*snap=.*opt=" /tmp/smplify_run.log       # MPJPE at each stage
grep "camera(s) available" /tmp/smplify_run.log      # camera coverage per frame
grep -E "invalidated|Fallback" /tmp/smplify_run.log  # matching fallback events
```

---

## Ablation study

See `ablation_results.md` for gradient stability results on lego and basketball sequences. The ablation runner:

```bash
python -m smplify_multiview.run_ablations \
  --sub_seq_path /media/aloha/.../01_tagging/001_tagging \
  --cam cam01 --frames 1 50 --device cuda
```

Results are written to `processed_data/ablation_analysis/`.
