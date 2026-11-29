# 4D-GeoVerify: Self-Supervised 4D Geometric Grounding for Action-Conditioned Latent World Models in End-to-End Autonomous Driving

## Abstract
Pretrained video Joint-Embedding Predictive Architectures (such as **V-JEPA 2**) capture rich spatiotemporal motion and semantic priors from passive video, yet their latent space remains **2D and metrically uncalibrated**. When deployed for trajectory verification in end-to-end autonomous driving, pure 2D latent scorers struggle on tight 3D clearances and interactive out-of-distribution (`NAVHARD`, `nuScenes-C`) scenes. Conversely, scorers trained by regressing simulator-specific sub-metrics (e.g., NAVSIM's `NC, DAC, TTC, EP, Comfort`) overfit to privileged simulator signals and cannot generalize across datasets.

**4D-GeoVerify** bridges frozen video foundation representations and physically grounded trajectory verification without 3D bounding-box labels or simulator supervision. Using only continuous multi-view driving video and ego-odometry, we lift frozen `V-JEPA 2` spatiotemporal tokens and online ground-calibrated monocular metric depth (`Depth Anything V2 Metric`) into a **height-stratified 4D BEV occupancy forecast**, and verify multimodal candidate trajectories via a **factorized physics + action-conditioned semantic energy function** trained with counterfactual hard negatives.

---

## 1. Problem Statement & Research Questions

* **RQ1 (Self-Supervised 4D Grounding without 3D Labels):** Can we upgrade the 2D latent representations of a frozen video world model (`V-JEPA 2`) into calibrated 4D height-stratified occupancy forecasting using only continuous monocular metric depth and ego-motion?
* **RQ2 (Benchmark-Agnostic Trajectory Verification):** Can a factorized 4D physical clearance energy coupled with counterfactual contrastive ranking replace simulator-privileged EPDMS regression while avoiding standstill collapse?
* **RQ3 (Cross-Domain & OOD Generalization):** Does decoupling *4D metric geometric safety* from *action-conditioned latent semantics* improve zero-shot transfer across benchmarks (`nuScenes` $\to$ `NAVSIM v2 / navhard`) and robustness under weather/sensor corruptions (`nuScenes-C`)?

---

## 2. Related Work & Positioning (2025–2026)

| Method | Core Mechanism | Positioning of 4D-GeoVerify |
| --- | --- | --- |
| **Drive-JEPA / WA-JEPA** (2026) | Driving-pretrained V-JEPA + trajectory distillation / latent flow matching. | Operates in 2D latent space; requires heavy driving pretraining and planning supervision. |
| **ActWorld-JEPA** (2026) | Plan-Conditioned JEPA (`PC-JEPA`) + Relational Residual Reranker (`R^3`). | `R^3` remains supervised by target planning/simulator signals without explicit 4D metric clearance. |
| **WoTE** (2025) | Lightweight BEV world model + learned reward model for online trajectory evaluation. | Trains BEV world & reward models from scratch with 3D/BEV labels; does not leverage pretrained video world models. |
| **JEPA4R / Depth-Reg JEPA** (2026) | Incorporates depth/point clouds into robotic JEPA world models. | Targets robotic manipulation / outdoor odometry rather than multimodal traffic trajectory verification. |
| **4D-GeoVerify (Ours)** | **Frozen `V-JEPA 2` + `Metric Depth` $\to$ Self-Supervised 4D Height-Stratified BEV Forecaster + Factorized Counterfactual Verifier (`~4.3M` trainable params).** | **Zero 3D box labels and zero simulator labels during pretraining; explicit TTC-weighted 4D clearance; plug-and-play across planners & benchmarks.** |

---

## 3. Methodology

### 3.1 Frozen Multi-View Perception & Ground-Plane Scale Calibration
Given $N_{\text{cam}} = 3$ front-facing cameras (`~180°` field of view: `CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT` on nuScenes; `CAM_L0, CAM_F0, CAM_R0` on NAVSIM) over $T_{\text{hist}} = 4$ history frames at $2\text{ Hz}$:
1. **Frozen Spatiotemporal Tokens:** `facebook/vjepa2-vitl-fpc64-256` extracts spatiotemporal patch tokens $z_t \in \mathbb{R}^{N_{\text{cam}} \times T_{\text{tok}} \times 8 \times 8 \times 1024}$ offline.
2. **Online Camera-Height Scale Calibration:** `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` predicts monocular metric depth $D_t$. On the center front camera, rays in the lower-center road trapezoid ($v \in [0.70H, 0.90H], u \in [0.30W, 0.70W]$) with downward ego direction $r_{\text{ego}, z} < -0.06$ intersect the $z=0$ ground plane at $d_{\text{geom}} = -t_z / r_{\text{ego}, z}$. The robust median ratio $\alpha = \text{clip}(\text{median}(d_{\text{geom}} / D_{\text{raw}}), 0.65, 1.35)$ calibrates all 3 cameras consistently without skew from close side obstacles.
3. **Height-Stratified 2-Channel BEV Lifting:** Calibrated 3D points within $d \in [1.5, 35.0]\text{ m}$ are splatted into an ego-centric $80 \times 80$ grid ($x \in [-5, 35]\text{ m}, y \in [-20, 20]\text{ m}$, resolution $0.5\text{ m}$):
   * **Channel 0 (Obstacle):** $z \in [0.40, 2.50]\text{ m}$ (vehicles, pedestrians, curbs/barriers), $1 - \exp(-c_0 / 4.5)$.
   * **Channel 1 (Ground):** $z \in [-0.45, 0.35]\text{ m}$ (drivable asphalt surface), $1 - \exp(-c_1 / 2.5)$.
4. **Radial Occlusion Visibility Mask:** Every BEV cell is projected into future cameras at $t + \tau$ (`180` azimuth bins with 1-bin neighborhood dilation) to mask out regions behind foreground obstacles or outside camera FOV so occluded space is never falsely supervised as empty.

### 3.2 Module A: Self-Supervised 4D BEV Forecaster (`GeoForecaster4D`)
To avoid action collapse (where future observations in real logs only follow $a^{\text{expert}}$), **4D occupancy forecasting is formulated in the action-agnostic $t=0$ ego frame**:
* A lightweight residual BEV stem encodes $[O_0, G_0, V_0] \in \mathbb{R}^{3 \times 80 \times 80}$ into $20 \times 20$ spatial queries conditioned on ego kinematics.
* Two multi-head cross-attention layers fuse BEV queries with multi-view `V-JEPA 2` tokens (augmented with camera, temporal, and 2D patch positional embeddings).
* A learned horizon-indexed ConvGRU decoder rolls out future 4D occupancy probabilities $\hat{O}_{1:H} \in [0, 1]^{H \times 2 \times 80 \times 80}$ over horizon $H \in \{6, 8\}$ (`3.0s–4.0s @ 2Hz`).
* **Self-Supervised Loss ($\mathcal{L}_{\text{4D-geo}}$):** Visibility-masked, radially weighted Focal BCE (`pos_weight = 2.0` for obstacle, `1.5` for ground) + Soft Dice + an unobserved-region background prior ($0.08 \cdot \text{BCE}(l_{\text{obs}}, 0)$ where $V=0$) with sparse decoder bias initialization (`-2.0` obstacle, `-1.0` ground). Future depth maps $D_{t+\tau}$ from continuous video logs are transformed to the $t=0$ ego frame via odometry $T_{t+\tau \to t}$.

### 3.3 Module B: Factorized Physics + Counterfactual Verifier (`GeoEnergyVerifier4D`)
Given $M$ multimodal candidate trajectories $a^{(m)} \in \mathbb{R}^{H \times 3}$ (from `Latent TransFuser`, `DiffusionDrive`, `VAD`, or local quintic S-curve + speed corridors) with base planner scores $S_{\text{base}}(m)$:

$$S(m) = S_{\text{base}}(m) - \lambda_{\text{obs}} E_{\text{obs}}\big(a^{(m)}, \hat{O}\big) - \lambda_{\text{road}} E_{\text{road}}\big(a^{(m)}, \hat{O}\big) + \lambda_{\text{sem}} \Delta S_{\text{sem}}\big(z_t, a^{(m)}\big)$$

1. **Explicit 4D Clearance Energy ($E_{\text{obs}}, E_{\text{road}}$):**
   * Differentiable footprint sampling (`15` points covering ego length/width + `0.35 m` safety margin) via `F.grid_sample` over $\hat{O}_{1:H}$.
   * **Excess-Risk Obstacle Energy:** $\tilde{o} = \text{ReLU}(s_{\text{obs}} - 0.35) / 0.65$, ensuring background probabilities $\le 0.35$ yield strictly zero penalty, aggregated as $0.7 \max + 0.3 \text{mean}$ with TTC weights $w_{\text{ttc}}(\tau) = (\tau + 0.5)^{-1}$.
   * **Forward-Zone Off-Road Energy:** Evaluates ground-support deficit $\text{ReLU}(0.35 - s_{\text{gnd}})$ inside the camera-visible forward zone $x \in [3, 30]\text{ m}$.
2. **Action-Conditioned Latent Residual (`PC-Latent`):**
   * Encodes step-wise trajectory kinematics + high-level command and cross-attends to frozen `V-JEPA 2` tokens, producing a bounded semantic residual $\Delta S_{\text{sem}} = \text{sem\_bound} \cdot \tanh(\cdot)$ (`±2.0`) and a predicted future latent summary $\hat{z}_{\text{fut}}$.
3. **Counterfactual Self-Supervised Training:**
   * **4 Hard-Negative Families ($\mathcal{L}_{\text{cf}}$):** (i) dynamic collision-seeking perturbations toward future occupied cells, (ii) off-road lateral shifts, (iii) **standstill traps** (`0.0–0.25×` velocity scaling to prevent braking collapse), and (iv) high-violation base proposals. Trained with severity-weighted Margin Ranking + InfoNCE.
   * **JEPA Future Latent Consistency ($\mathcal{L}_{\text{jepa}}$):** Cosine alignment between $\hat{z}_{\text{fut}}(a^{\text{expert}})$ and pooled frozen future `V-JEPA 2` tokens.
4. **Universal Zero-Shot vs. Optional 3-Param Calibrated Mode:** Default weights $(\lambda_{\text{obs}}, \lambda_{\text{road}}, \lambda_{\text{sem}}) = (2.0, 1.0, 0.5)$ transfer zero-shot across benchmarks; an optional 3-scalar pairwise calibration (`scripts/calibrate_navsim.py`) adapts only the 3 scalar weights without touching learned representations.

---

## 4. Experimental Protocol & Scaling Roadmap

| Stage | Dataset & Scope | Role in Paper | Key Metrics |
| --- | --- | --- | --- |
| **Stage 0 (Smoke Test)** | Synthetic Dynamic Traffic (`240/80`) + `nuScenes-mini` (`10 scenes / 314 windows`) | Verify pipeline, dynamic vs. static separation, BEV calibration, and latency (`2.74 ms/frame` on CUDA). | Unit tests (`12/12`), `4D_Obs_IoU`, SAT `Coll_any`. |
| **Stage 1 (Main Pretrain & Open-Loop / OOD)** | **Full `nuScenes v1.0-trainval`** (`700 train / 150 val` scenes @ `horizon=8`, partial-blob streaming supported) + **`nuScenes-C`** (`rain, snow, fog, dark, motion_blur`) | Primary self-supervised 4D pretraining (`~4.3M` trainable params); evaluate OOD robustness & ground calibration impact. | `L2@1-3s`, `Collision@1-3s` (SAT OBB), `Progress`, OOD delta. |
| **Stage 2 (Pseudo-Closed-Loop Transfer)** | **`NAVSIM v2`** (`navhard_two_stage` & `navtest`) | Zero-shot transfer (and 3-param calibrated check) plugged onto camera-only **`Latent TransFuser (LTF)`** / `DiffusionDrive` via 3-phase submission bridge. | `EPDMS`, `NC`, `DAC`, `TTC`, `EP`, `HC`, `EC` (focus on Stage-2 reactive). |
| **Stage 3 (True Closed-Loop)** | **`Bench2Drive`** (`CARLA v2`, 220 routes) | Final plug-in inference on frozen `VAD` / `DriveTransformer` across 5 skills. | `Driving Score (DS)`, `Success Rate (SR)`, `Efficiency`. |

### Required Ablation Matrix
1. **Base Planner Only** (`LTF` / `DiffusionDrive` / `VAD`)
2. **+ V-JEPA 2D Semantic Only** (`vjepa_only / semantic_2d_only`)
3. **+ Static 3D Lifting (`t=0` only)** (`static_3d / physics_only`)
4. **+ 4D-GeoVerify (No Ground Calibration)** (on `nuScenes-C` OOD weather/night)
5. **+ 4D-GeoVerify (Full, Zero-Shot)** (`full_4d / full_factorized`)
6. **Overhead Analysis:** Trainable parameters (`4.32M`), inference latency (`2.74 ms/frame` on CUDA), and offline cache size.

---

## 5. Repository Map

* Geometry & Lifting: `geoverify4d/geometry/lifting.py`
* Frozen Backbones: `geoverify4d/encoders/backbones.py`
* Datasets & Counterfactuals: `geoverify4d/data/{nuscenes_dataset.py, synthetic.py, counterfactuals.py}`
* Models: `geoverify4d/models/{forecaster_4d.py, verifier.py}`
* Proposals & Base Scorer: `geoverify4d/planners/proposals.py`
* Evaluation & OOD Corruptions: `geoverify4d/eval/{metrics.py, corruptions.py}`
* NAVSIM v2 Adapter & 3-Phase Runner: `geoverify4d/adapters/navsim_agent.py`, `scripts/{setup_navsim_colab.sh, navsim_dump_inputs_and_ltf.py, rerank_navhard_with_geoverify4d.py, score_navhard_submissions.py, calibrate_navsim.py}`
* Training & OOD Scripts: `scripts/{extract_cache.py, train.py, run_ablations.py, eval_nuscenes_c.py}`
* Colab Pro L4 Master Notebook: `wm_ad_pro.ipynb`
