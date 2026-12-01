# GeoVerify: Label-Free Dense Camera Geometry as a Plug-in Trajectory Verifier for Frozen End-to-End Planners

*(Repository name: 4D-GeoVerify.)*

> **Document state:** re-scoped on 2026-12-01 after the navhard oracle analysis (Section 6.3); describes the code at commit `e7105af` and all results up to that commit. Numbers are tagged with the commit and scoring environment that produced them.
>
> **Re-scope in one sentence.** The original goal was *self-supervised 4D grounding of frozen V-JEPA features* for trajectory verification. A privileged oracle showed that adding even ground-truth object motion to the dense camera BEV does not beat static t=0 geometry on navhard, while the static-geometry verifier gives a significant gain. The paper is therefore re-scoped to **a training-free, label-free dense camera-geometry verifier for frozen planners, plus an analysis of what geometry such a verifier needs**. JEPA enters through the base planner (Drive-JEPA), not through the verifier. The learned 4D forecasters are kept as negative / analysis results.

---

## 0. Status at a glance

| Component | State | Evidence |
| --- | --- | --- |
| **Main method:** dense static-geometry verifier (`static_3d` BEV + `physics_only` energies, fixed defaults, no training) on frozen LTF | navhard, current candidate set (Mac scoring, `e7105af`) | **30.02 EPDMS, +4.90 vs base, 95% CI [+2.12, +7.63]** |
| Same verifier, old candidate set (`afc16ac`) | Superseded | 27.72, +2.60, CI [−0.06, +5.28] |
| Oracle analysis (privileged, diagnostic) | GT-velocity flow and GT-box variants scored | Section 6.3 |
| Learned 4D forecasters (`full_4d`, `flow_4d`) | Negative results; no further work for navhard | Sections 6.1, 6.2 |
| Stage-1 comfort loss (two-frame extended comfort −12) | Open; to be fixed on a navtrain dev split | Section 6.3 |
| Frozen verifier on Drive-JEPA | **Next experiment**, not started | — |
| DrivoR base, HUGSIM held-out test, navtest | Planned (HUGSIM mandatory) | — |

---

## 1. Problem, research gap and motivation

**Setting.** A frozen, camera-only end-to-end planner proposes candidate trajectories. A verifier re-ranks them using *metric 3D geometry recovered from the cameras with a frozen monocular metric-depth model*, without 3D box labels, LiDAR, simulator-derived labels, or any training.

**Gap (verified, see Section 3):**

1. The strongest trajectory scorers on NAVSIM (GTRS, DriveSuprim, DrivoR, DriveZero, DA-WAM, World4Scorer, Auto-JEPA) are trained on **simulator-derived labels** (PDM sub-scores), which require a simulator with privileged maps and object states. JEPA / latent-world-model scorers additionally score in **2D, metrically uncalibrated latent space**.
2. The only attempt to add explicit geometry to a frozen Driving JEPA planner (*Seeing Is Not Steering*, arXiv 2611.27638) used **rule-based** checks: the free-distance bound gave +0.3 EPDMS on navhard (within noise) and −2.0 on navtest.
3. No verified work evaluates a **label-free, dense camera-geometry verifier** on a frozen planner under NAVSIM v2 navhard two-stage pseudo-simulation.
4. It is unknown **what geometry** such a verifier needs: object boxes vs dense geometry, static vs motion-aware occupancy, calibrated vs uncalibrated depth.

**What the literature does *not* show.** It is not established that simulator-label scorers generalize poorly: they hold the strongest navhard results (DriveZero 57.1, GTRS-E 49.4, DrivoR 48.3 → 54.6 with extra data), the PDM-label scorer gave the largest gain (+9.5) in *Seeing Is Not Steering*, and several transfer zero-shot to HUGSIM. Demonstrated problems are metric-level (arXiv 2609.34440: optimizing a predicted PDMS while driving the wrong way; arXiv 2608.04896: an "ignore-all" planner outranks human replay under EPDMS v2.2).

**Positioning.** The verifier **complements** simulator-supervised scorers rather than replacing them:

* **Label-free and training-free physical evidence:** metric clearance from camera geometry, independent of the PDM metric definition.
* **Plug-in:** applies to any frozen planner that outputs a trajectory (current: a local corridor around the planner output; next: the planner's own proposals).
* **Analysis:** oracle experiments that separate the value of dense geometry, object boxes and object motion.

---

## 2. Research questions and the experiment that answers each

| RQ | Question | Answered by |
| --- | --- | --- |
| **RQ1** | Does a training-free, label-free dense camera-geometry verifier with fixed defaults improve frozen planners on navhard two-stage, from a weak planner (LTF) to strong ones, including planners that already use a simulator-supervised scorer? | navhard EPDMS (stage 1 / stage 2 / combined), 225-group paired bootstrap; bases: LTF (done), Drive-JEPA (next; head-to-head with the rule-based bound of *Seeing Is Not Steering* on the same frozen base), DrivoR |
| **RQ2** | What geometry does the verifier need? | Oracles on the same verifier: dense camera BEV vs GT boxes (corrected: camera geometry kept, vehicle cells replaced by GT future boxes), static vs GT-velocity motion; ground-plane calibration vs none |
| **RQ3** | Does it transfer to a held-out closed-loop benchmark without tuning, and does it avoid regressions on ordinary driving? | HUGSIM (zero-shot, held-out); navtest (single-stage); stage-1 comfort fixed using a navtrain dev split only |

Ablations that are part of the core claim: same-candidate-set comparison against the base, the corrected box oracle, the motion oracle, and calibration on/off. The learned-4D results are reported as negative evidence (Sections 6.1–6.2).

---

## 3. Related work and positioning

| Work | What it does | Relation to this work |
| --- | --- | --- |
| DA-WAM (2608.19085), World4Scorer (2609.36438), Auto-JEPA (2607.29031), ActWorld-JEPA (2611.16579) | JEPA / latent world-model scorers on NAVSIM; per-candidate future latents; hard negatives (DA-WAM) | Learned, 2D latent, simulator-label supervision (ActWorld-JEPA: ADE-supervised selector, navtest-calibrated) |
| Drive-JEPA (2601.22032) | V-JEPA-pretrained planner, 32 proposals + scorer | **Next base planner**; same frozen base as *Seeing Is Not Steering* |
| Seeing Is Not Steering (2611.27638) | Frozen Drive-JEPA on navhard; scorer + plan memory 41.2 → 51.8; rule-based geometric bound +0.3 | Direct comparison target for RQ1 |
| DrivoR (2601.05083, CVPR 2026) | Camera-only, 64 proposals, PDM-label scorer; HUGSIM zero-shot | Planned strong base; HUGSIM reference |
| TOAD (2606.07170) | Test-time plug-in search on 7 frozen planners; 56.3 EPDMS navhard; HUGSIM with DrivoR | Closest plug-in competitor (simulator-supervised scorer) |
| DriveZero (2609.06055), GTRS (2506.06664), ZTRS (2510.24108) | Strong scorers/planners with simulator-derived supervision | Absolute-SOTA context (navhard ~57) |
| AD-R1 (2511.20325), Drive-OccWorld (2408.14197) | Occupancy world models that score candidates (supervised) | Learned occupancy verifiers; ours is training-free dense geometry |
| Occupancy Flow Fields (2203.03875), RiskWorld (2609.18442) | Flow-warped occupancy; RiskWorld re-scores candidates (supervised, nuScenes) | Motion-aware occupancy; our oracle finds no headroom from motion for this verifier on navhard |
| Let Occ Flow (2407.07587), SelfOccFlow (2602.23894), Cam4DOcc (2311.17663), Neural Voxel Dynamics (2606.26410) | Self-supervised camera occupancy flow; 4D occupancy protocol; V-JEPA features + depth + advection | Background for the negative learned-4D analysis |
| TriO (2609.32013, ECCV 2026) | Unsupervised 4D occupancy (camera + LiDAR + RADAR), no planning | Multi-sensor; not a camera-only competitor |

---

## 4. Method (as implemented at `e7105af`)

**Main method** = Sections 4.1 (depth only), 4.2 and 4.5 with the `static_3d` BEV and `physics_only` scoring. It has **no learned parameters**: the only networks are the frozen depth model (and the frozen planner). Sections 4.3, 4.4 and 4.6 describe the learned 4D forecasters and the semantic branch, kept for the analysis and ablations.

### 4.1 Inputs and frozen encoders

* **Cameras:** 3 front cameras (`CAM_L0, CAM_F0, CAM_R0` on NAVSIM; `CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT` on nuScenes), 4 history frames at 2 Hz (the main method uses only t=0).
* **Metric depth:** `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`.
* **V-JEPA 2** (learned-4D analysis and semantic branch only): `facebook/vjepa2-vitl-fpc64-256`, native-resolution input through `AutoVideoProcessor`, fp16 on CUDA, tokens pooled to 8×8 per camera and temporal token.
* **Ego kinematics:** `ego_kin = [vx, vy, ax, ay, yaw_rate]`; on NAVSIM `yaw_rate` comes from wrapped differences of `EgoStatus.ego_pose` headings and manifests store `ego_poses`. Phase 2 refuses legacy manifests without `ego_poses`.

### 4.2 Ground-calibrated, height-stratified BEV lifting (t = 0)

* **Scale calibration:** on the centre camera, downward rays in the lower-centre image region (rows 0.70–0.90 H, columns 0.30–0.70 W) are intersected with the ground plane from the camera height; the median ratio to raw depth, clipped to [0.65, 1.35], rescales all three cameras.
* **Grid:** ego-centred 80×80 at 0.5 m (x ∈ [−5, 35] m, y ∈ [−20, 20] m), depth range [1.5, 35] m.
* **Channels:** obstacle (z ∈ [0.40, 2.50] m, `1 − exp(−c/4.5)`) and ground (z ∈ [−0.45, 0.35] m, `1 − exp(−c/2.5)`). The obstacle channel contains everything above the ground band (vehicles, curbs, barriers, vegetation), not only objects.
* **Visibility:** each BEV cell is projected into the cameras (180 azimuth bins) to mask cells outside the field of view or behind foreground obstacles.

### 4.3 Learned 4D forecasters (analysis only)

| Mode | Role | Description |
| --- | --- | --- |
| `static_3d` | **Used by the main method** | Repeats the t=0 BEV over the horizon |
| `full_4d` | Negative result | Free-form decoder: BEV stem to 20×20, cross-attention to V-JEPA tokens, ConvGRU, bilinear upsampling to 80×80 (structurally blurry) |
| `flow_4d` | Negative / pending | Full-resolution UNet over `[O₀, G₀, V₀]`, ego conditioning, two cross-attention blocks to V-JEPA tokens, per-cell velocity `20·tanh(·)` m/s, constant-velocity displacement, noisy-OR bilinear forward splatting of O₀; ground = G₀. Zero velocity reproduces `static_3d` |
| `flow_4d_no_vjepa`, `flow_4d_hist_bev` | Ablations | Without V-JEPA; `hist_bev` adds ego-registered BEVs at t−2, t−1 (nuScenes only: Phase 2 lifts only t=0, and the model silently falls back to repeating t=0) |

### 4.4 Self-supervised forecasting loss (analysis only)

Future lifted BEVs registered to t=0 by odometry; focal BCE (`pos_weight = 1.0`) + Dice on `bev_future ≥ 0.35` in visible cells with range and horizon weights; multi-scale pyramid (k = 5, 11); edge-aware smoothness and zero-divergence penalties; small empty-cell anchor. `res_disp` and the change-mask up-weighting were removed in `e7105af`.

### 4.5 Verifier (`GeoEnergyVerifier4D`)

**Candidates** (`generate_local_corridor_around_base`): the frozen planner's trajectory plus 32 S-curve variants: speed scales {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} × lateral end-offsets {0, ±1.0, ±1.8} m (excluding the identity), plus (0.10, 0) and (1.0, ±0.5). Prior: base = 0, others `−(mean asymmetric distance to base)/σ − tie-break`, σ = 2.5, lateral weight 2.0, longitudinal 0.6. No candidate is faster than the base planner. This candidate set was adopted after inspecting navhard round-1 diagnostics (Section 7).

**Energies** (5×3 footprint points per step, ego size + 0.35 m margin, TTC weights `w(τ) = 1/(τ + 0.5)`):

* `E_obs`: `ReLU(s_obs − 0.35)/0.65`, aggregated as 0.7·max + 0.3·mean per step.
* `E_road`: `ReLU(0.35 − s_gnd)` inside the visible forward zone x ∈ [3, 30] m.
* `ΔS_sem` (not in the main method): bounded semantic residual (±2) from V-JEPA tokens.

**Main-method score:** `S(m) = S_prior(m) − 2.0·E_obs − 1.0·E_road` (`physics_only`), argmax. Defaults are fixed; nothing is tuned on a test split. The full score adds `+ 0.5·ΔS_sem` (`full_factorized`).

**Implemented but off:** safety gate (`--use-safety-gate`) and `scripts/calibrate_navsim.py` (fits λ on candidate EPDMS, i.e. simulator labels; not allowed for reported numbers).

### 4.6 Semantic branch and verifier training (analysis only)

Trained jointly with the forecaster on nuScenes: counterfactual negatives (collision-seeking, off-road, standstill, violating base proposals) with margin ranking + InfoNCE, and JEPA future-latent consistency. Standard components (cf. DA-WAM); not claimed as contributions. On navhard stage-1 frames the semantic residual changes the choice on only 1.8–3.3% of frames.

### 4.7 Removed

Hand-crafted velocity advection (`fe94af9`, thresholds tuned on navhard scenes) was removed in `ccbd1d4`.

---

## 5. Experimental protocol

### 5.1 Data and leakage rules (verified)

| Split | Fact | Rule |
| --- | --- | --- |
| nuScenes cache `nuscenes_trainval_h8` | 170 scenes (blobs 01–02); scene-level split 139 / 31 (not the official val split); 1,997 train + 440 val windows | Learned-4D analysis only (the main method needs no training) |
| `navtrain` | 1,192 logs, 103,288 tokens; 0 log overlap with navhard and navtest | Only allowed source for a NAVSIM dev split (single-stage EPDMS; no synthetic stage-2 data exists for navtrain) |
| `navhard_two_stage` | 76 logs; 450 stage-1 + 5,462 stage-2 tokens (225 groups) | Test; every evaluation is logged |
| `warmup_two_stage` | 7/7 logs and 16/16 tokens inside navhard | Never used for tuning |
| `navmini` | 7/62 logs overlap navhard | Never used for training or tuning |
| `navtest` | Contains all 76 navhard logs | Reported once (in-distribution check); not a dev set |

Stage-2 synthetic scenes have their own rendered history frames; a visual check of 4-frame sequences showed temporally consistent agents.

### 5.2 navhard two-stage pipeline

* **Phase 1** (`scripts/navsim_dump_inputs_and_ltf.py`, NAVSIM env): official LTF checkpoint (`autonomousvision/navsim_baselines`, `ltf/ltf_seed_0.ckpt`); manifest with camera paths, intrinsics/extrinsics, `ego_kin`, `ego_poses`, command, LTF poses.
* **Phase 2** (`scripts/rerank_navhard_with_geoverify4d.py`): depth + lifting at t=0 (plus encoders for learned variants), BEV cache shards, re-ranking. Variants: `ltf_base`, `ltf_static3d` (main method), `ltf_vjepa2d`, `ltf_geoverify4d` (learned forecaster); `--variants` selects a subset.
* **Phase 3** (`scripts/score_navhard_submissions.py`): official `run_pdm_score_from_submission`. Colab clones NAVSIM `main`; local re-scoring used commit `0a380a9` (the head at the time).
* **Statistics:** 225-group paired bootstrap (group score = mean over the two stage-1 frames of stage-1 × weighted stage-2), `outputs/navhard_mac/scripts/bootstrap_groups.py` (local, not in the repository).
* **Oracles** (`scripts/eval_navhard_oracle4d.py`, privileged, diagnostic only): `ltf_oracle_flow` (camera t=0 obstacles splatted with MetricCache GT velocities) and `ltf_oracle_4d_gtbox` (GT future boxes only + camera ground).

### 5.3 Next steps, in order

1. **Frozen verifier on Drive-JEPA** (no design change): re-rank Drive-JEPA's own proposals and, separately, the local corridor; compare with the rule-based bound of *Seeing Is Not Steering* on the same base.
2. **Fix the stage-1 comfort loss on a navtrain dev split:** candidate remedies are multi-frame fusion of the ground and static parts of the BEV (moving objects must not leave trails) and an intervention margin; choose on navtrain only, then run navhard once.
3. **HUGSIM held-out test** (arXiv 2412.01718), zero-shot, same evaluator version and scenario set as the papers compared against. Mandatory, because navhard has been used for design.
4. **navtest** once; **calibration on/off** ablation; **corrected box oracle** (camera geometry kept, vehicle cells replaced by GT future boxes).
5. **DrivoR** as a third base.

---

## 6. Results so far

### 6.1 navhard round 1 (Phase 2 code `afc16ac`, LTF base, old candidate set, Colab scoring)

Old candidate set: speed scales {0.35, 0.65, 1.0, 1.15} × lateral {0, ±0.8, ±1.6, ±2.6, ±3.8} m, truncated to 33. `ltf_geoverify4d` used the free-form `full_4d` checkpoint. Local Mac re-scoring reproduced every Colab number to four decimals.

| Variant | EPDMS | Stage 1 | Stage 2 | Δ vs base (95% CI) | Groups + / − / = |
| --- | ---: | ---: | ---: | --- | --- |
| `ltf_base` | 25.12 | 68.92 | 37.46 | — (matches published LTF 25.1) | — |
| `ltf_vjepa2d` | 25.03 | 68.94 | 37.24 | −0.09 [−0.23, +0.01] | 18 / 8 / 199 |
| `ltf_static3d` | 27.72 | 65.01 | 41.90 | +2.60 [−0.06, +5.28] | 72 / 52 / 101 |
| `ltf_geoverify4d` (`full_4d`) | 19.91 | 58.70 | 32.68 | −5.21 [−8.07, −2.35] | 61 / 104 / 60 |

Diagnosis of `full_4d` (450 stage-1 frames; local replay of the scored code matches Colab choices 448/450 and 426/450): forecast ground probability on t=0 road cells 0.62 vs 0.88; `E_obs(base) > 0` on 91.8% of frames vs 52.7% for static; semantic residual changes the choice on 1.8% (4D) / 3.3% (static) of frames.

### 6.2 nuScenes learned-4D round 1 (`ccbd1d4`, `flow_4d` with `res_disp`)

| Variant | Dyn EPE (m/s) | EPE reduction | Static false motion | Dyn speed | Stat IoU | Dyn IoU@2s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Copy-forward | 4.680 [3.861, 5.396] | — | 0 | 0 | 0.721 | 0.0369 |
| `flow_4d` | 4.628 [3.812, 5.352] | +1.1% [0.4, 1.9] | 0.401 m/s | 0.30 m/s | 0.620 | 0.0380 |

The forecaster did not learn object motion. `e7105af` removes the unregularized `res_disp` branch; re-training is no longer on the critical path after the oracle result below.

### 6.3 navhard oracle analysis (`e7105af`, LTF base, current candidate set, Mac scoring with the patched evaluator)

| Variant | EPDMS | Stage 1 | Stage 2 | NC s2 | DAC s2 | EC s1 / s2 | Δ vs base (95% CI) | Δ vs static3d (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `ltf_base` | 25.12 | 68.92 | 37.46 | 77.76 | 70.21 | 79.11 / 75.98 | — | — |
| **`ltf_static3d`** | **30.02** | 68.09 | **43.86** | **86.58** | **73.58** | 67.11 / 64.10 | **+4.90 [+2.12, +7.63]** (89 / 49 / 87) | — |
| `ltf_oracle_flow` (GT velocity) | 28.92 | 68.12 | 42.36 | 85.02 | 73.11 | 68.44 / 63.37 | +3.79 [+1.38, +6.21] | −1.10 [−2.55, +0.19] (16 / 16 / 193) |
| `ltf_oracle_4d_gtbox` (GT boxes only) | 24.94 | 69.19 | 37.07 | 80.57 | 67.51 | 79.11 / 66.15 | −0.18 [−1.50, +1.23] | −5.08 [−7.88, −2.23] (44 / 95 / 86) |

Reading:

* **Static dense geometry helps significantly** on the weak base, mainly in stage 2 (NC +8.8, DAC +3.4).
* **Object motion adds no headroom** for this verifier: with ground-truth velocities on the same dense BEV, the result is not better than static (overall difference not significant; only 32 of 225 groups change). Candidate explanations, not yet tested: the static map acts as a conservative safety margin that EPDMS (NC/TTC-heavy) rewards; reactive IDM agents in pseudo-simulation do not follow constant-velocity forecasts.
* **The box oracle is confounded:** it removes every camera obstacle outside the GT boxes (curbs, barriers, vegetation), so its drop mainly reflects losing non-box geometry. A corrected oracle is planned (Section 5.3).
* **Open cost:** two-frame extended comfort falls by about 12 points in both stages. On one shard, almost all interventions were triggered by `E_obs`, and the verifier changed the trajectory on about 35% of stage-1 frames although the base collides on 3.8% (hypothesis: single-frame depth jitter plus the 0.35 m margin).

---

## 7. Known limitations and open risks

* **Test-set design adaptation.** The current candidate set was adopted after inspecting navhard round-1 diagnostics, and static3d has been scored on navhard three times. The +4.90 gain must be confirmed on HUGSIM (held-out) and both candidate sets disclosed.
* **Weak base.** LTF scores 25 EPDMS; gains must be shown on Drive-JEPA / DrivoR.
* **Comfort regression** (Section 6.3) must be fixed without navhard tuning.
* **Novelty.** The method is simple and training-free; the contribution rests on the plug-in gains on strong planners, the comparison with rule-based geometry, and the oracle analysis.
* **Monocular geometry quality** (depth noise at range, thin structures, night/weather) bounds what the verifier can see.
* **Learned 4D results** are negative on navhard/nuScenes with the current supervision; they are reported as analysis, not pursued further for navhard.

---

## 8. Reproducibility rules

* Record the commit hash with every result; freeze code before any navhard or HUGSIM run; one agent edits the repository at a time.
* Reference environment: Colab (x86_64), NAVSIM `main` (commit `0a380a9` at the time of round 1; pin for final runs), nuplan-devkit v1.2. Local Apple-Silicon scoring needs a patch for an IDM floating-point assertion (`outputs/navhard_mac/navsim_local_mac_patch.diff`); with it, round-1 Colab numbers were reproduced exactly.
* Log every navhard evaluation; final claims come from the held-out test (HUGSIM).
* Result locations: round 1 `outputs/navhard_mac/` (local) and Drive `outputs/navhard/`; oracle run Drive `outputs/navhard_oracle/` and `outputs/navhard_mac/oracle_bootstrap_*.json`.

---

## 9. Repository map

* Geometry and lifting: `geoverify4d/geometry/lifting.py`
* Frozen encoders: `geoverify4d/encoders/backbones.py`
* Verifier and energies: `geoverify4d/models/verifier.py`
* Candidates: `geoverify4d/planners/proposals.py`
* Learned 4D (analysis): `geoverify4d/models/forecaster_4d.py`, `scripts/train.py`, `scripts/extract_cache.py`, `scripts/eval_nuscenes_flow.py`, `geoverify4d/data/{nuscenes_dataset.py, counterfactuals.py}`
* NAVSIM adapter: `geoverify4d/adapters/navsim_agent.py`
* navhard pipeline: `scripts/setup_navsim_colab.sh`, `scripts/fetch_navhard_stage1_sensors.py`, `scripts/navsim_dump_inputs_and_ltf.py`, `scripts/rerank_navhard_with_geoverify4d.py`, `scripts/score_navhard_submissions.py`, `scripts/eval_navhard_oracle4d.py`
* Not used for reported numbers: `scripts/calibrate_navsim.py` (simulator labels), `scripts/run_ablations.py`, `scripts/eval_nuscenes_c.py` (self-generated corruptions, 40 windows)
* Colab notebook: `wm_ad_pro.ipynb`
