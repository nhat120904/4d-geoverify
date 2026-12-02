# Risk-Controlled Semantic-3D Test-Time Trajectory Recovery (repo: `4D-GeoVerify`)

**Training-free, zero-shot Semantic-3D test-time trajectory recovery with Split Conformal Risk Control for frozen end-to-end driving planners.**

Modern end-to-end planners (Drive-JEPA) and test-time trajectory optimizers (TOAD + DrivoR CEM) remain vulnerable to out-of-distribution (OOD) pose shifts on NAVSIM v2 `navhard_two_stage`, where flat sidewalks, curbs, and off-road boundaries cause Drivable Area Compliance (DAC) and collision (NC) failures. Meanwhile, applying geometric verification unconditionally hurts ordinary in-distribution driving (`Stage-1`, `EP`, `LK`, `EC`).

Our method combines three complementary ingredients:
1. **Zero-shot Monocular Semantic-3D BEV (`Depth-Anything-V2-Metric-Outdoor-Small` + `Mask2Former-Swin-L-Mapillary-Vistas`):** Lifts 3 front cameras into a ground-calibrated 5-channel ego-centric BEV `[P_road, P_offroad, P_lane, P_obs, P_vis]` without LiDAR, HD maps, 3D box labels, or simulator-label training.
2. **Uncertainty-Modulated Split Conformal Risk Control (CRC) Gate:** Combines planner uncertainty (`u_plan`) with Semantic-3D violation energies (`e_sem_offroad`, `e_sem_obs`) evaluated on the base/TOAD trajectory, calibrated strictly **cross-log out-of-fold** (log-clustered CRC, Angelopoulos et al. ICLR 2024) to bound unnecessary interventions on safe frames by `<= alpha` while suppressing monocular outliers on confident in-distribution frames.
3. **Trust-Modulated Kinematic-Bicycle CEM Recovery:** Triggered only when `gate == True`, attenuates the learned DrivoR scorer weight `w_trust(u_plan)` under OOD uncertainty and refines the trajectory with Semantic-3D physical constraints inside TOAD's kinematic-bicycle CEM loop (preserving `HC` and `EC`). Ungated frames return the unmodified base/TOAD trajectory.

> Full research proposal, negative results that motivated the pivot, experimental protocol, and roadmap: [docs/RESEARCH_PROPOSAL.md](docs/RESEARCH_PROPOSAL.md).

---

## Verified Key Findings (Official Local NAVSIM v2 Scorer)

### 1. Phase 0 Falsification Gate (`819237f`, `n = 400` Stage-2 + `100` Stage-1)
- Height-only static 3D BEV (`old_e_road`) is blind to flat road vs sidewalk/curb: Stage-2 `DAC<1` AUROC = **`0.465`**.
- Zero-shot **Semantic-3D BEV (`sem_e_offroad`)** jumps Stage-2 `DAC<1` AUROC to **`0.712 [0.631, 0.791]` (`+0.248`)**, fuses with Drive-JEPA uncertainty (`u_plan`) to **`0.771 [0.708, 0.835]`**, and detects collisions (`sem_e_obs`, `NC<1`) at **`0.704 [0.594, 0.794]`** (`5.3×` higher Recall@5%FPR on `DAC=0` than Drive-JEPA alone).

### 2. Phase 1C Smoke Benchmark (`2ad7799`, `n = 500`, 5-fold Cross-Log OOF across 74 logs, 1f-EPDMS)
- Even after official **TOAD (DrivoR CEM)** improves Drive-JEPA (`55.49 -> 58.73` on Stage-2), TOAD still fails `51/400 (12.8%)` DAC and `51/400 (12.8%)` NC. Zero-shot **Semantic-3D** detects **TOAD's own remaining DAC failures at `AUROC = 0.717`** (`NC`: `0.628`).
- Applying Semantic-3D **unconditionally** (`uncond_sem3d_drivor`) pushes Stage-2 DAC to **`88.50`** (`+1.25` vs TOAD) and Stage-1 DAC to **`100.00%`**, but loses overall EPDMS (`57.52`, `-1.21` vs TOAD) due to braking (`EP`) and lane drift (`LK`) on safe frames.
- **Ours (`TOAD -> Cross-Log OOF CRC -> Trust-Modulated Sem3D + DrivoR CEM`):**

| Variant | Stage-2 (`n=400`) NC / DAC / 1f-EPDMS | Δ vs TOAD (S2) | Stage-1 (`n=100`) 1f-EPDMS | Δ vs TOAD (S1) |
|---|---|---:|---:|---:|
| `drivejepa_base` | `87.38 / 84.00 / 55.49` | -3.25 | 78.18 | -3.94 |
| `ours_sem3d_only_a15` *(no DrivoR)* | `87.00 / 84.75 / 56.51` | -2.22 | 78.66 | -3.46 |
| `toad_drivor` *(official TOAD baseline)* | `87.50 / 87.25 / 58.73` | +0.00 | 82.12 | +0.00 |
| `uncond_sem3d_drivor` *(no gate)* | `87.50 / 88.50 / 57.52` | -1.21 | 79.67 | -2.45 |
| **`ours_toad_crc_a08`** | `87.50 / 88.25 / 58.98` | **+0.24** | **82.12** | **+0.00** |
| **`ours_toad_crc_a12`** | `87.75 / 88.50 / 58.96` | **+0.23** | **82.07** | **-0.05** |
| **`ours_toad_crc_a15`** | **`88.00 / 88.25 / 59.32`** | **+0.59** | 81.19 | -0.93 |

*Next milestone:* Full 5,912-token `navhard_two_stage` evaluation (with 225-group & 76-log bootstrap 95% CIs) followed by mandatory zero-shot closed-loop evaluation on **HUGSIM**.

---

## Quickstart & Pipeline

```bash
# 1. Unit tests (local venv)
.venv/bin/pytest -v tests/

# 2. Colab L4 setup for valeoai/TOAD (DrivoR portable bundle + Drive-persisted weights)
bash scripts/setup_drivor_toad_colab.sh

# 3. Build resumable sharded Semantic-3D BEV cache for navhard_two_stage (5,912 tokens)
python scripts/build_navhard_sem3d_cache.py \
  --config configs/navsim_v2.yaml \
  --manifest outputs/navhard/navhard_manifest.pt \
  --dataset-root /content/navsim_workspace/dataset \
  --output-dir outputs/phase1c_navhard/sem3d_cache \
  --seed-cache outputs/phase0_semantic3d/sem3d_bev_cache.pt \
  --scene-pickles-dir /content/navsim_workspace/dataset/navhard_two_stage/synthetic_scene_pickles \
  --resume --device auto

# 4. Run Phase 1C (Drive-JEPA, TOAD, Uncond Sem3D+DrivoR, Ours TOAD->CRC->Sem3D+DrivoR)
python scripts/run_phase1c_navhard_recovery.py \
  --config configs/navsim_v2.yaml \
  --manifest outputs/navhard/navhard_manifest.pt \
  --proposals-pkl outputs/navhard_drivejepa/drivejepa_proposals.pkl \
  --score-csv outputs/navhard_drivejepa/score_drivejepa_base.csv \
  --sem3d-cache outputs/phase1c_navhard/sem3d_cache \
  --dataset-root /content/navsim_workspace/dataset \
  --scene-pickles-dir /content/navsim_workspace/dataset/navhard_two_stage/synthetic_scene_pickles \
  --toad-root /content/navsim_workspace/TOAD \
  --ckpt-dir checkpoints/drivor \
  --output-dir outputs/phase1c_navhard \
  --alphas 0.08 0.12 0.15 --n-folds 5 --resume --device auto
```

Colab entry point: [wm_ad_pro.ipynb](wm_ad_pro.ipynb) (auto-pulls `origin/main` and syncs outputs/caches to Google Drive).

---

## Repository Map

- **Core models (`geoverify4d/models/`):**
  - `conformal_gate.py`: Uncertainty-modulated Split Conformal Risk Control gate (token & log-clustered CRC)
  - `drivor_bridge.py`: Isolated `valeoai/TOAD` (`drivor_cem_portable`) loader, Stage-2 `CAM_B0` indexer, and Trust-Modulated kinematic-bicycle CEM runner
  - `recovery_cem.py`: Standalone lightweight Trust-Modulated polynomial CEM recovery (no DrivoR backbone)
  - `verifier.py`: Semantic-3D BEV energies (`e_sem_offroad`, `e_sem_road_deficit`, `e_sem_obs`, `e_sem_lane`) & legacy height-bin verifier
- **Perception & geometry:**
  - `geoverify4d/encoders/backbones.py`: `MetricDepthWrapper` (`Depth-Anything-V2-Metric-Outdoor-Small`), `MapillarySemanticWrapper` (`Mask2Former-Swin-L-Mapillary-Vistas`)
  - `geoverify4d/geometry/lifting.py`: Ground-plane calibrated height-bin and 5-channel Semantic-3D BEV lifting
  - `geoverify4d/planners/proposals.py`: Local corridor & spline trajectory proposals
- **Scripts (`scripts/`):**
  - Phase 0 & 1C (main path): `diag_phase0_semantic3d.py`, `setup_drivor_toad_colab.sh`, `smoke_drivor_toad.py`, `build_navhard_sem3d_cache.py`, `run_phase1c_navhard_recovery.py`
  - NAVSIM data, baselines & official scoring: `setup_navsim_colab.sh`, `setup_drive_jepa_colab.sh`, `fetch_navhard_stage1_sensors.py`, `navsim_dump_inputs_and_ltf.py`, `navsim_dump_drive_jepa.py`, `score_navhard_submissions.py`
  - Historical negative-result baselines: `verify_navsim_3d.py`, `fetch_navtrain_dev.py`, `eval_navtrain_dev_proposals.py`

## Data Integrity Rules

Never tune hyperparameters or thresholds on `navhard_two_stage`, `navtest`, `warmup_two_stage`, or `navmini` (overlaps `navhard`). Conformal calibration on `navhard` must use strict **cross-log out-of-fold** splits (zero same-log overlap) and final zero-shot generalization must be validated on held-out closed-loop **HUGSIM**. Always record commit hashes with every reported result.
