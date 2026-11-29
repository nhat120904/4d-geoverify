# 4D-GeoVerify v2: Research Proposal & Engineering Blueprint

> **Working Title:** *4D-GeoVerify: Self-Supervised 4D Geometric Grounding for Action-Conditioned Latent World Models in End-to-End Autonomous Driving*

---

## 1. Problem Statement & Research Questions

Pretrained video Latent World Models (such as **V-JEPA 2**) learn strong semantic and motion priors, yet their feature space remains **2D and metrically uncalibrated**. When applied to end-to-end autonomous driving trajectory verification, pure 2D latent scorers suffer from two failure modes: (1) blind spots on tight 3D metric clearances, and (2) severe degradation on interactive out-of-distribution (`NAVHARD`, `nuScenes-C`) scenes where agents move across the future horizon.

On the other hand, naive simulator-supervised scorers (e.g., regressing NAVSIM's privileged `NC, DAC, TTC, EP, Comfort` sub-metrics) overfit to a single benchmark and cannot transfer to `nuScenes`, `Bench2Drive`, or `WOD-E2E` where candidate-level simulator sub-scores do not exist.

This project answers three research questions:
* **RQ1 (Self-Supervised 4D Grounding without 3D Labels):** Can we lift a frozen 2D video world model (`V-JEPA 2`) into calibrated 4D height-stratified occupancy forecasting using only continuous monocular metric depth and ego-odometry—without 3D bounding boxes or simulator labels?
* **RQ2 (Benchmark-Agnostic Verification):** Can a factorized 4D physical clearance energy paired with counterfactual contrastive ranking (`PC-Latent`) replace simulator-privileged EPDMS regression while avoiding standstill collapse?
* **RQ3 (Cross-Benchmark & OOD Generalization):** Does decoupling *4D geometric safety* from *action-conditioned latent semantics* improve zero-shot transfer from real driving videos (`nuScenes`) to interactive benchmarks (`NAVSIM v2 / navhard`, `nuScenes-C`, `Bench2Drive`)?

---

## 2. 2025–2026 SOTA Positioning & Novelty Niche

| Method (2025–2026) | Core Approach | Gap Left Open (Our Contribution) |
| --- | --- | --- |
| **Drive-JEPA** (01/2026), **WA-JEPA** (08/2026) | Driving-pretrained V-JEPA + flow matching / trajectory distillation (`~91.7` EPDMS on NAVSIM v2). | Purely 2D latent space; relies on heavy driving pretraining & target planning supervision. |
| **ActWorld-JEPA** (2026) | Plan-Conditioned JEPA (`PC-JEPA`) + Relational Residual Reranker (`R^3`), evaluated on NAVSIM & nuScenes. | Reranker `R^3` still relies on planning/simulator supervision and lacks explicit 4D metric clearance constraints. |
| **WoTE** (2025) | Lightweight BEV world model + reward model for online trajectory evaluation on NAVSIM & Bench2Drive. | Trains BEV world & reward models from scratch using 3D/BEV labels; does not leverage video foundation priors. |
| **JEPA4R** (11/2026), **Depth-Reg JEPA** (07/2026) | Injects depth / 4D point clouds into JEPA world models. | Focuses on robotic manipulation / outdoor odometry, not multimodal candidate trajectory verification in dynamic traffic. |
| **4D-GeoVerify v2 (Ours)** | **Frozen `V-JEPA 2` + `Depth Anything V2 Metric` → Self-supervised 4D height-stratified BEV forecaster + Factorized counterfactual energy verifier (~4.3M trainable params).** | **Zero 3D box labels, zero simulator privileged labels during pretraining; plug-and-play reranker with explicit TTC-weighted 4D clearance & zero-shot transfer.** |

---

## 3. Architectural Evolution: 5 Critical Fixes (v1 → v2) + 2 Empirical Fixes

During literature review, data inspection, and prototyping on local MPS & Google Colab CUDA, we identified and fixed 7 concrete failure modes:

### A. 5 Architectural Fixes (v1 → v2)
1. **Frozen Encoders Only (`V-JEPA 2` + `Depth Anything V2 Metric`):** V-JEPA 2 is passive (and V-JEPA 2-AC is trained for fixed-camera DROID robot arms, not moving vehicles). Only the visual and metric depth backbones are frozen and cached offline (`geoverify4d/encoders/backbones.py`); lightweight 4D BEV dynamics (`GeoForecaster4D`) and action-conditioned residual (`GeoEnergyVerifier4D`) are trained (~`3.8–4.3M` params).
2. **Continuous Multi-Frame Self-Supervision (`nuScenes` instead of `navtrain`):** Standard NAVSIM `navtrain` strips future camera files (`num_future_frames` only keeps vector states/trajectories). We therefore self-supervise 4D geometry on continuous 2Hz camera sequences (`nuScenes v1.0-trainval`), then transfer zero-shot / 3-param calibrated to `NAVSIM v2`.
3. **3-Front-Camera Lifting + Center-Rig Ground-Plane Calibration + Radial Occlusion Culling (`geoverify4d/geometry/lifting.py`):**
   * Uses all 3 front cameras (`~180°` FOV) to avoid blind spots on unprotected turns/cut-ins.
   * Calibrates Depth Anything V2 Metric scale online via road-plane height geometry (`d_geom = -t_z / r_ego_z`) using the **center camera** shared across the rig (`mean scale ≈ 0.755` on nuScenes, preventing side-car skew on left/right cameras).
   * Height-stratified 2-channel BEV (`80×80`, `[-5, 35] × [-20, 20] m`, `0.5 m` res): **Obstacle** (`z ∈ [0.40, 2.50] m`) and **Ground** (`z ∈ [-0.45, 0.35] m`), separating road asphalt from obstacles.
   * Radial occlusion culling (`180` azimuth bins + neighbor dilation) prevents occluded cells behind cars from being penalized as empty.
4. **Action-Agnostic 4D BEV + Footprint Sweeping (Curing Action Collapse):** Feeding candidate `a^{(m)}` into `t=0`-frame BEV prediction causes action collapse because GT future observations only follow `a^{expert}`. We separate:
   * `GeoForecaster4D`: action-agnostic ego-`t=0` 4D occupancy forecast $\hat{O}_{1:H}$.
   * `GeoEnergyVerifier4D`: sweeps the candidate ego bounding box across $\hat{O}_{1:H}$ via differentiable `F.grid_sample` (`ego_footprint_sample_points`).
5. **Counterfactual Hard Negatives Preventing Standstill Collapse (`geoverify4d/data/counterfactuals.py`):** Balances 4 negative families: (i) dynamic collision-seeking, (ii) off-road lateral shifts, (iii) **standstill traps** (`0.0–0.25×` speed collapse), and (iv) **violating base-planner proposals** (aligning train/test distributions).

### B. 2 Empirical Calibration Fixes (Discovered via Colab Output Analysis)
6. **Sparse BEV Prior & Unobserved Background Regularization (`geoverify4d/models/forecaster_4d.py`):** Initial Colab runs showed uniform red background haze (`~0.4–0.5` probability behind ego `x < 0` and outside FOV) due to `pos_weight = 5.0` and zero supervision where `vis == 0`. Fixed via:
   * Decoder final bias init: `-2.0` (obstacle) / `-1.0` (ground),
   * Reduced `pos_weight = 2.0`,
   * Unobserved-region background prior `0.08 * BCE(logits_obs, 0)` where `vis == 0`.
7. **Excess-Risk Thresholding in `E_obs` (`geoverify4d/models/verifier.py`):** Replaced raw `logsumexp(s_obs)` with zero-floor excess risk `F.relu(s_obs - 0.35) / 0.65`, eliminating premature braking on clear roads and dropping `nuScenes-mini` val collision from `11.29%` (`1.61%` on standalone val run).

---

## 4. Mathematical Formulation & Code Mapping

* **Module A — 4D Height-Stratified BEV Forecaster (`GeoForecaster4D`, `geoverify4d/models/forecaster_4d.py`):**
  * Inputs: Frozen visual tokens $z_{t-H_{\text{past}}:t} \in \mathbb{R}^{N_{\text{cam}} \times T_{\text{tok}} \times 8 \times 8 \times D}$, lifted $t=0$ BEV + visibility $[O_0, G_0, V_0] \in \mathbb{R}^{3 \times 80 \times 80}$, ego kinematics.
  * Outputs: $\hat{O}_{1:H} \in [0, 1]^{H \times 2 \times 80 \times 80}$ (Channel 0: Obstacle, Channel 1: Ground).
  * Loss (`compute_4d_geo_loss`): Visibility-masked, radially weighted Focal BCE + Soft Dice + unobserved background prior.

* **Module B — Factorized Physics + Semantic Verifier (`GeoEnergyVerifier4D`, `geoverify4d/models/verifier.py`):**
  $$S(m) = S_{\text{base}}(m) - \lambda_{\text{obs}} E_{\text{obs}}(a^{(m)}, \hat{O}) - \lambda_{\text{road}} E_{\text{road}}(a^{(m)}, \hat{O}) + \lambda_{\text{sem}} \Delta S_{\text{sem}}(z_t, a^{(m)})$$
  * $E_{\text{obs}}$: TTC-weighted (`w_ttc = 1 / (tau + 0.5)`) combination of max + mean excess obstacle occupancy (`> 0.35`) over 15 ego-footprint sample points.
  * $E_{\text{road}}$: Ground-support deficit (`relu(0.35 - s_gnd)`) inside the camera-visible forward zone (`x ∈ [3, 30] m`).
  * $\Delta S_{\text{sem}} = \text{sem\_bound} \cdot \tanh(\cdot)$: Action-conditioned cross-attention (`PC-Latent`) trained via Counterfactual Margin Ranking + InfoNCE + JEPA cosine future latent consistency (`L_jepa`), requiring zero simulator labels.

---

## 5. Multi-Stage Training & Evaluation Roadmap (Why `nuScenes-mini` Is Only Stage 0)

> **Important Scientific Note:** Training on `nuScenes-mini` (only **8 train scenes / 252 windows**, `horizon=6`) and evaluating directly on `navhard_two_stage` is **not scientifically meaningful** — 8 scenes cannot teach diverse traffic interaction dynamics, and `nuScenes-mini` val scenes are too easy (`Base Only = 0.00%` collision) to differentiate safety verifiers. `nuScenes-mini` is strictly **Stage 0 (engineering & pipeline verification)**.

| Stage | Dataset & Scale | Purpose & Scientific Role | Target Metrics |
| --- | --- | --- | --- |
| **Stage 0 (Done)** | Synthetic Dynamic Traffic (`240/80`) + `nuScenes-mini` (`10 scenes / 314 windows`) | Verify code, gradients, calibration, BEV cleanliness, and latency (`2.74 ms/frame` on CUDA). | Unit tests (`8/8`), `4D_Obs_IoU`, no standstill collapse. |
| **Stage 1 (Core Self-Supervised Pretrain + Open-Loop / OOD)** | **Full `nuScenes v1.0-trainval`** (`700 train` / `150 val` scenes $\approx 21\text{k}$ continuous windows @ `horizon=8`, 4.0s) + **`nuScenes-C`** (rain/night/fog OOD) | Main self-supervised 4D pretraining; plug-in reranking atop frozen `VAD` / `MomAD` / `DiffusionDrive`. | `L2@1-3s`, `Collision@1-3s` (SAT OBB), `Progress`, OOD delta. |
| **Stage 2 (Main Pseudo-Closed-Loop Benchmark)** | **`NAVSIM v2` (`navtest` + `navhard_two_stage` ~40 GB)** | Evaluate **Zero-Shot Transfer** from Stage-1 full-nuScenes checkpoint + **3-Param Calibrated Mode** (`scripts/calibrate_navsim.py`) atop `DiffusionDrive` / `TransFuser` / `ActWorld-JEPA` proposals (`geoverify4d/adapters/navsim_agent.py`). | `EPDMS`, `NC`, `DAC`, `TTC`, `EP`, `Comf` (focus on Stage-2 reactive `NAVHARD`). |
| **Stage 3 (True Closed-Loop Final Validation)** | **`Bench2Drive` (CARLA v2, 220 routes)** | Plug-in reranking inference on frozen `VAD` / `DriveTransformer` across 5 driving skills (*Overtaking*, *Emergency Brake*, *Merging*, *Give Way*, *Traffic Sign*). | `Driving Score (DS)`, `Success Rate (SR)`, `Efficiency`. |

### Mandatory Paper Ablation Table
1. **Base Planner Only** (no verifier)
2. **+ V-JEPA 2D Semantic Only** (`vjepa_only / semantic_2d_only`)
3. **+ Static 3D Lifting (`t=0` only)** (`static_3d / physics_only`) — proves static depth fails on dynamic agents
4. **+ 4D-GeoVerify v2 (Zero-Shot)** (`full_4d / full_factorized`, trained only on `nuScenes trainval`, zero NAVSIM labels)
5. **+ 4D-GeoVerify v2 (3-Param Calibrated)** (optional 3 positive scalar weights `lambda_obs, lambda_road, lambda_sem` on NAVSIM) vs. **EPDMS-Supervised Regressor** (demonstrating superior cross-domain transfer to `nuScenes-C` / `Bench2Drive`).

---

## 6. Verified Baseline Results Logged So Far (Stage 0)

* **Test Suite (`pytest -v tests/`):** **8/8 PASSED** (`test_pipeline.py` + `test_navsim_adapter.py`).
* **Synthetic Dynamic-Traffic Ablation (`15 epochs`, post-fix `mps`):**
  * `Base Only`: `L2=2.992 m`, `Coll_any=77.50%`, `Progress=1.117`, `4D_Obs_IoU=0.120`
  * `+ Static 3D (t=0)`: `L2=3.585 m`, `Coll_any=81.25%`, `Progress=1.017`, `4D_Obs_IoU=0.120`
  * **`4D-GeoVerify v2 (Full)`**: `L2=2.777 m`, **`Coll_any=66.25%`**, `Progress=1.150`, **`4D_Obs_IoU=0.310`** (`2.6×` Static 3D)
* **Full `nuScenes-mini` (`314 windows`, `25 epochs`, post-fix `mps` vs Colab pre-fix):**
  * `4D_Obs_IoU` improved `0.210 → 0.264`; `Coll_any` dropped `11.29% → 8.06%` (`1.61%` on standalone val run); `Progress=1.164`; latency **`2.74 ms/frame`** on Colab CUDA (`4.32M` trainable params).

---

## 7. Workspace & Two-Way Colab Sync Architecture

* **Code (`GitHub`):** `nhat120904/4d-geoverify` (`main` branch).
* **Two-Way Google Drive Sync (`Colab ↔ Mac`):**
  * Local folder: `/Users/nhatcuong/Google Drive/My Drive/4D-GeoVerify/` (symlinked at `colab_drive/`).
  * Open `My Drive/4D-GeoVerify/wm_ad.ipynb` in Google Colab: Cell 1 pulls latest code from GitHub and symlinks `outputs/`, `checkpoints/`, and `data/cache/` directly to Drive so all artifacts and notebook outputs sync to the Mac automatically.
