# Risk-Controlled Semantic-3D Test-Time Trajectory Recovery for End-to-End Autonomous Driving

*(Repository name: `4D-GeoVerify`.)*

> **Document state:** Re-scoped on **2026-12-02 / 2026-12-03** after falsifying height-only 3D BEV reranking on Drive-JEPA (`navhard` `-3.78`, `navtrain_dev` `NO-GO`) and verifying both the **Phase 0 Semantic-3D falsification gate (`819237f`)** and **Phase 1C real DrivoR/TOAD smoke benchmark (`2ad7799`)**. Every number below is tagged with its commit hash and scoring environment.
>
> **Core thesis in one sentence.** Even state-of-the-art simulator-supervised test-time optimizers (`TOAD` + `DrivoR CEM`) still fail Drivable Area Compliance (`DAC`) and collision (`NC`) under OOD pose shifts because learned 2D scorers lack explicit 3D semantic-geometric grounding — while unconditional 3D geometric overrides degrade ordinary driving (`EP`, `LK`, `Stage-1`). We introduce **Uncertainty-Modulated Split Conformal Risk Control (CRC)** over a **zero-shot Monocular Semantic-3D BEV** coupled with **Trust-Modulated Kinematic-Bicycle CEM Recovery**, providing finite-sample control over unnecessary interventions while strictly improving safety and overall EPDMS on top of strong planners (`Drive-JEPA` and `TOAD`).

---

## 0. Status at a Glance

| Milestone | Commit / Scope | Verified Evidence |
| --- | --- | --- |
| Legacy height-only static 3D BEV reranking on LTF vs Drive-JEPA | `v1.1` (`navhard` 5,912 tokens, Mac official scorer) | LTF `+6.46 [+3.68, +9.30]` (`25.12 -> 31.58`), **Drive-JEPA `-3.78 [-6.37, -1.30]` (`41.24 -> 37.46`)** -> falsified height-only BEV on strong planners |
| `navtrain_dev` controlled falsification gate | Shard 0 (6 disjoint logs) | `NO-GO` (`Scene-3D 70.14` vs `Base 70.24`, `Shuf-3D 74.23`); Drive-JEPA is saturated on ID `navtrain` (`NC=100%, DAC=100%`) |
| **Phase 0 Go/No-Go: Zero-shot Semantic-3D BEV** | `819237f` (`n=400` S2 + `100` S1) | Stage-2 `DAC<1` AUROC: old `E_road 0.465` → **`sem_e_offroad 0.712 (+0.248)`**; fused with `u_plan` → **`0.771 [0.708, 0.835]`**; `NC<1` **`0.704`** |
| **Phase 1B–1C Smoke: Real `DrivoR` / `TOAD` + Cross-Log OOF CRC** | `2ad7799` (`n=500`, 74 logs, official Mac 1f-EPDMS) | Semantic-3D detects **TOAD's own remaining DAC failures at `AUROC = 0.717`** (`51/400` still fail); **`TOAD + Ours CRC`** reaches **`59.32` (`+0.59` vs TOAD `58.73`, `+3.83` vs Drive-JEPA `55.49`)** on S2 while preserving S1 (`82.12`, `+0.00` at `alpha=0.08`) |
| **Next: Phase 1C Full `navhard_two_stage` (5,912 tokens)** | Ready (`bf16` + real Stage-2 `CAM_B0` + `TOAD->CRC->Ours`) | Full official two-stage EPDMS + 225-group & 76-log bootstrap 95% CIs |
| **Mandatory Held-Out Test: HUGSIM closed-loop** | Planned after full `navhard` | Zero-shot closed-loop transfer with fixed parameters (zero HUGSIM tuning) |

---

## 1. Motivation and Verified Scientific Gap

### Why Previous Approaches Fail Under OOD Pose Shifts
1. **End-to-end planners (`Drive-JEPA`) degrade sharply on NAVSIM v2 `navhard` Stage-2 (3DGS pose shifts):** Stage-1 EPDMS = `78.35` (`DAC=96.44, NC=95.33`), whereas Stage-2 drops to `54.11` (`DAC=85.41` [14.6% off-road], `DDC=90.05`, `LK=54.17`, `NC=91.90`, `32.0%` multiplicative failure rate).
2. **Height-only 3D BEV fails on flat road boundaries:** Ground-calibrated height bins (`z in [0.40, 2.50]m` vs `[-0.45, 0.35]m`) cannot distinguish flat drivable asphalt from flat sidewalks, curbs, or medians (`old_e_road` Stage-2 `DAC<1` AUROC = `0.465`, worse than random). Re-ranking strong `Drive-JEPA` proposals with height-only BEV drops EPDMS by `-3.78`.
3. **Learned test-time trajectory optimizers (`TOAD` + `DrivoR CEM`, arXiv 2606.07170) still leave substantial 3D safety failures:** Although `TOAD` strongly improves `Drive-JEPA` (`55.49 -> 58.73`, `+3.25` on `smoke500` Stage-2), it optimizes a 2D learned scorer trained on simulator PDM labels without explicit 3D physical constraints — leaving `12.8%` DAC failures (`51/400`) and `12.8%` NC failures (`51/400`) on Stage-2.
4. **Unconditional 3D geometric penalties over-intervene on safe frames:** Adding Semantic-3D costs unconditionally inside DrivoR CEM pushes Stage-2 DAC to `88.50` (`+1.25` above `TOAD`) and Stage-1 DAC to `100.00%`, yet degrades overall EPDMS (`-1.21` vs `TOAD` on S2, `-2.45` on S1) because monocular far-field noise causes unnecessary braking (`EP -2.99`) and lane deviations (`LK -2.25`) on frames that were already safe.

### Our Core Contribution
We formulate test-time safety recovery as **Risk-Controlled Selective Physical Refinement**:
1. **Zero-Shot Monocular Semantic-3D BEV:** Lifts 3 front cameras using frozen `Depth-Anything-V2-Metric-Outdoor-Small` + frozen `Mask2Former-Swin-L-Mapillary-Vistas` into a ground-plane-calibrated 5-channel BEV `[P_road, P_offroad, P_lane, P_obs, P_vis]` without LiDAR, HD maps, 3D labels, or target-domain training.
2. **Uncertainty-Modulated Split Conformal Risk Control (CRC) Gate:** Evaluates Semantic-3D violations directly on the base/TOAD trajectory and combines them with base planner uncertainty `u_plan = 1 - max(pdm_score)` via a monotone uncertainty-modulated risk score:
   $$r(x) = w_{\text{plan}} z_{\text{plan}} + \sigma\!\left(\frac{u_{\text{plan}} - u_0}{\tau}\right)\!\left(w_{\text{off}} [z_{\text{off}}]_+ + w_{\text{obs}} [z_{\text{obs}}]_+\right)$$
   Calibrated via **log-clustered Split Conformal Risk Control** (Angelopoulos et al., ICLR 2024) strictly on disjoint calibration logs, guaranteeing finite-sample control $\mathbb{E}[L_{\text{test}}(\hat{\lambda})] \le \alpha$ over unnecessary interventions on safe frames while blocking monocular 3D outliers on confident in-distribution frames (`u_plan << u_0`).
3. **Trust-Modulated Kinematic-Bicycle CEM Recovery:** Only on frames where $r(x) > \hat{\lambda}$, we initialize from `TOAD`'s trajectory and optimize inside the exact kinematic-bicycle control space `(a, omega)` with OOD-attenuated DrivoR trust weight $w_{\text{trust}}(u_{\text{plan}}) \in [w_{\min}, 1]$ minus Semantic-3D physical violation penalties (`e_sem_offroad`, `e_sem_obs`) plus closed-form comfort and anchor regularization, accepting only trajectories that improve the composite objective without regressing physical safety.

---

## 2. Research Questions and Experimental Matrix

| RQ | Question | Primary Evidence |
| --- | --- | --- |
| **RQ1 (Orthogonality)** | Does zero-shot monocular Semantic-3D BEV detect physical failures (`DAC`, `NC`) missed by both frozen `Drive-JEPA` and simulator-supervised `TOAD (DrivoR CEM)`? | Phase 0 AUROC/AP (`0.712` DAC, `0.771` fused) and Phase 1C AUROC on `TOAD`'s own remaining DAC failures (`0.717`) |
| **RQ2 (Selective Recovery vs Unconditional & TOAD)** | Does Risk-Controlled Trust-Modulated Semantic-3D Recovery outperform both `Drive-JEPA`, official `TOAD`, and unconditional Semantic-3D CEM on full `navhard_two_stage` without regressing Stage-1 or `EC`? | Full 5,912-token `navhard_two_stage` official two-stage EPDMS + 225-group & 76-log paired bootstrap 95% CIs across Risk-Coverage `alpha in {0.08, 0.12, 0.15}` |
| **RQ3 (Ablations & Modularity)** | What is the individual contribution of (a) Semantic-3D vs Height-Bin, (b) Uncertainty-Modulated Conformal Gating vs Unconditional, (c) OOD Trust Modulation, and (d) Standalone Semantic-3D CEM without DrivoR? | 4-way & 5-way ablations in `run_phase1c_navhard_recovery.py` sharing the exact same kinematic-bicycle CEM engine |
| **RQ4 (Zero-Shot Closed-Loop Transfer)** | Does the method transfer zero-shot to a held-out closed-loop simulator without tuning? | Mandatory held-out evaluation on **HUGSIM** (zero-shot, fixed parameters) |

---

## 3. Related Work Positioning

| Work | Paradigm | Key Difference from Ours |
| --- | --- | --- |
| **Drive-JEPA** (2601.22032) | V-JEPA camera planner with 32 proposals + learned scorer | Our frozen base planner; degrades under Stage-2 OOD pose shifts (`DAC=85.41`) |
| **DrivoR** (2601.05083, CVPR 2026) | Camera-only planner + PDM-supervised trajectory scorer | Frozen learned scorer inside TOAD and our hybrid recovery |
| **TOAD** (2606.07170) | Test-time kinematic-bicycle CEM using frozen DrivoR scorer | **Primary baseline.** Unconditional learned-scorer optimization; still misses 12.8% S2 DAC (`Sem3D AUROC = 0.717` on its errors) |
| **Seeing Is Not Steering** (2611.27638) | Frozen Drive-JEPA + learned scorer / rule-based geometric bound (+0.3 navhard, -2.0 navtest) | Rule-based bound lacks dense Semantic-3D BEV and conformal risk control |
| **Split Conformal Risk Control** (Angelopoulos et al., ICLR 2024) | Finite-sample distribution-free control of monotone expected risk | We adapt log-clustered CRC with an uncertainty-modulated perception-planner nonconformity score for autonomous driving test-time intervention |

---

## 4. Method Details (Implemented Architecture)

### 4.1 Zero-Shot Monocular Semantic-3D BEV (`geoverify4d/encoders/backbones.py`, `geoverify4d/geometry/lifting.py`)
- **Frozen models:** `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` + `facebook/mask2former-swin-large-mapillary-vistas-semantic` (configured in `configs/navsim_v2.yaml`).
- **Ground-plane depth calibration:** Downward rays on `CAM_F0` lower-center crop intersected with nominal camera height; median scale clipped to `[0.65, 1.35]` applied across `CAM_L0, CAM_F0, CAM_R0`.
- **5-channel ego-centric BEV (`80×80` at `0.5m`, `x ∈ [-5, 35]m`, `y ∈ [-20, 20]m`):** `[P_road, P_offroad, P_lane, P_obs, P_vis]` quantized to `uint8` for compact Drive caching (~300 MB for all 5,912 `navhard` tokens).

### 4.2 Uncertainty-Modulated Split Conformal Risk Control (`geoverify4d/models/conformal_gate.py`)
- **Nonconformity risk score:** Standardized on calibration split `(u_plan, e_sem_offroad, e_sem_obs)` with smooth sigmoid gating `g(u_plan) = sigmoid((u_plan - 0.20) / 0.05)` applied to positive perceptual excess `max(0, z_off)` and `max(0, z_obs)`. Strictly monotone in `(u_plan, e_off, e_obs)`.
- **Log-clustered finite-sample calibration:** Groups calibration samples by `log_name` (`G` disjoint driving logs) and selects the smallest threshold $\hat{\lambda}$ satisfying $\frac{1}{G+1}\left(\sum_{g=1}^G \bar{L}_g(\lambda) + B\right) \le \alpha$.

### 4.3 Trust-Modulated Kinematic-Bicycle CEM Recovery (`geoverify4d/models/drivor_bridge.py`, `geoverify4d/models/recovery_cem.py`)
- **Base + TOAD pass:** Encodes frozen `DrivoR` scene features once per frame (`[cam_f0, cam_b0, cam_l0, cam_r0]` + 11D ego status, `bfloat16` on CUDA) and runs TOAD's exact kinematic-bicycle CEM (`5` iterations, `64` samples, `8` elites, `comfort_weight=0.05`, `anchor_weight=0.50`).
- **Selective recovery pass (`TOAD -> CRC -> Ours`):** On frames triggered by the cross-log OOF CRC gate evaluated on `TOAD`'s trajectory, optimizes:
  $$J(\tau) = w_{\text{trust}}(u_{\text{plan}}) \cdot s_{\text{DrivoR}}(\tau) - \left(6.0\,E_{\text{off}}(\tau) + 6.0\,E_{\text{obs}}(\tau) + 0.25\,E_{\text{rdef}}(\tau) + 0.10\,E_{\text{lane}}(\tau)\right) - 0.05\,C_{\text{comfort}}(\tau) - 0.50\,C_{\text{anchor}}(\tau; \tau_{\text{TOAD}})$$
  with symmetric anchor voting and physical non-regression check (`phys_cand <= phys_anchor + 0.05`).
- **Standalone zero-DrivoR ablation (`ours_sem3d_only`):** Smoothly bounded 6D polynomial residual CEM (`max_lon_dev=4.5m`, `max_lat_dev=3.5m`) requiring no DrivoR vision backbone (`< 1 ms/tok` on CPU).

---

## 5. Verified Experimental History & Diagnostics

### 5.1 Historical Negative Results (Motivation for Pivot)
- **Height-only static 3D BEV v1.1 (`navhard` 5,912 tokens, Mac official scorer, 225-group & 76-log bootstrap):**
  - `LTF base -> v1.1`: `25.12 -> 31.58` (`+6.46 [+3.68, +9.30]` by group; `[+3.95, +9.16]` by 76 logs).
  - `Drive-JEPA base -> v1.1`: `41.24 -> 37.46` (`-3.78 [-6.37, -1.30]` by group; `[-6.22, -1.41]` by 76 logs).
- **Learned 4D occupancy forecasting (`full_4d`, `flow_4d`):** Negative (`19.91` EPDMS on LTF; `+1.1%` EPE reduction on nuScenes); privileged GT-velocity oracle on height-bin BEV did not beat static geometry (`28.92` vs `30.02`).
- **`navtrain_dev` Shard 0 falsification gate:** `NO-GO` (`Scene-3D 70.14` vs `Base 70.24`, `Shuf-3D 74.23`) — Drive-JEPA is saturated on ID `navtrain` (`NC=100%, DAC=100%`).

### 5.2 Phase 0 Semantic-3D Falsification Gate (`819237f`, `n=400` S2 + `100` S1)
- Stage-2 `DAC<1` AUROC: `old_e_road = 0.465` → **`sem_e_offroad = 0.712 [0.631, 0.791]` (`+0.248`)**, `dj_low_max_score = 0.659`, 5-fold OOF **`fusion_dac = 0.771 [0.708, 0.835]`** (`+0.306` vs old, `+0.112` vs Drive-JEPA alone).
- Stage-2 `NC<1` AUROC: `dj_low_max_score = 0.593` → **`sem_e_obs = 0.704 [0.594, 0.794]`**.
- Stage-2 Recall@FPR for `DAC=0`: at `5% FPR`, `sem_e_offroad` catches **`32.8%`** vs Drive-JEPA `6.2%` (`5.3×`); at `10% FPR`, **`48.4%`** vs `18.8%`.

### 5.3 Phase 1C `smoke500` Official Mac NAVSIM v2 Benchmark (`2ad7799`, `n=500`, 74 logs cross-log OOF)
- **Stage-2 (`n=400`):** `drivejepa_base = 55.49` | `ours_sem3d_only_a15 = 56.51 (+1.02)` | `toad_drivor = 58.73 (+3.25)` | `uncond_sem3d_drivor = 57.52 (+2.03; DAC 88.50, EP 76.65)` | **`TOAD + Ours CRC (a08/a12/a15) = 58.98 / 58.96 / 59.32 (+0.24 / +0.23 / +0.59 vs TOAD; +3.83 vs Drive-JEPA)`**.
- **Stage-1 (`n=100`):** `drivejepa_base = 78.18` | `toad_drivor = 82.12` | `uncond_sem3d_drivor = 79.67 (-2.45 vs TOAD)` | **`TOAD + Ours CRC (a08/a12) = 82.12 (+0.00) / 82.07 (-0.05)`**.
- **Diagnosis applied for full 5,912-token run:** (1) Fixed `build_stage2_cam_b0_map` to read NAVSIM's `frames[num_history-1]["camera_dict"]` for 100% real Stage-2 `CAM_B0`, (2) Reduced `w_road_deficit` (`2.0 -> 0.25`) and `w_lane` (`0.8 -> 0.10`) to eliminate braking/LK noise on clean roads, (3) Added `bfloat16` autocast + async image prefetch for ~3–4× faster L4 GPU throughput.

---

## 6. Anti-Leakage Protocol & Next Milestones

1. **Zero same-log leakage:** All Conformal Risk Control gates on `navhard_two_stage` are calibrated strictly out-of-fold across disjoint driving logs (5-fold cross-log OOF over 76 logs). `warmup_two_stage` and `navmini` are never used.
2. **Milestone 1 (Immediate):** Run `PHASE1C_MODE = 'full5912'` on Colab L4 GPU (`scripts/build_navhard_sem3d_cache.py` + `scripts/run_phase1c_navhard_recovery.py`) and score all 5,912 tokens on the official two-stage NAVSIM v2 evaluator (including exact `two_frame_extended_comfort`, 225-group & 76-log paired bootstrap 95% CIs).
3. **Milestone 2 (Cross-Planner Generalization):** Evaluate the identical plug-in module on a second base planner (`LTF` or `GTRS`/`DrivoR` standalone) to confirm planner-agnostic gains.
4. **Milestone 3 (Mandatory Held-Out Test):** Run zero-shot closed-loop evaluation on **HUGSIM** with frozen hyperparameters and calibration thresholds transferred from NAVSIM (zero HUGSIM tuning).
