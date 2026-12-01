# GeoVerify (repo: 4D-GeoVerify)

**Label-free dense camera geometry as a plug-in trajectory verifier for frozen end-to-end planners.** A frozen monocular metric-depth model lifts the front cameras into a ground-calibrated, height-stratified BEV; physics energies (obstacle clearance, drivable-ground support) re-rank the candidate trajectories of a frozen camera-only planner. No training, no 3D box labels, no LiDAR, no simulator-derived labels. The project also studies what geometry such a verifier needs (dense vs boxes, static vs motion-aware).

> Re-scoped on 2026-12-01 from "self-supervised 4D grounding of frozen V-JEPA features". Full scope, research questions, protocol and results: [docs/RESEARCH_PROPOSAL.md](docs/RESEARCH_PROPOSAL.md).

## Method (as implemented, main path)

1. **Frozen depth:** `Depth-Anything-V2-Metric-Outdoor-Small` on 3 front cameras at t=0.
2. **BEV lifting:** depth scale calibrated from the camera height on the ground plane; 80×80 grid at 0.5 m (x ∈ [−5, 35] m); obstacle channel z ∈ [0.40, 2.50] m (everything above the ground band, incl. curbs and barriers), ground channel z ∈ [−0.45, 0.35] m; camera-visibility mask.
3. **Candidates:** the frozen planner's trajectory + 32 corridor variants (never faster than the base), distance-based prior.
4. **Verifier (`static_3d` + `physics_only`):** `S = prior − 2.0·E_obs − 1.0·E_road` with fixed defaults; argmax.

Learned 4D forecasters (`full_4d`, `flow_4d` on frozen V-JEPA 2 tokens) and the semantic branch remain in the code for the analysis; they are not part of the main method.

## Results so far (navhard two-stage, frozen LTF base)

| Variant | EPDMS | Δ vs base (95% CI, 225 groups) |
| --- | ---: | --- |
| LTF base | 25.12 | — (matches published LTF) |
| **+ dense static geometry (current candidate set)** | **30.02** | **+4.90 [+2.12, +7.63]** |
| + GT-velocity oracle (privileged) | 28.92 | +3.79 [+1.38, +6.21]; vs static −1.10 [−2.55, +0.19] |
| + GT-box oracle (privileged, confounded) | 24.94 | −0.18 [−1.50, +1.23] |
| + learned free-form 4D (old candidate set) | 19.91 | −5.21 [−8.07, −2.35] |

Open: two-frame comfort drops ~12 points; the candidate set was chosen after inspecting navhard round 1, so gains must be confirmed on HUGSIM. Next: the frozen verifier on Drive-JEPA.

## Pipeline

```bash
# Tests
.venv/bin/pytest -q tests/

# navhard two-stage (Phase 1 and 3 run in the NAVSIM env from scripts/setup_navsim_colab.sh)
python scripts/navsim_dump_inputs_and_ltf.py --ltf-checkpoint checkpoints/ltf_seed_0.ckpt \
  --split navhard_two_stage --output-dir outputs/navhard_flow
python scripts/rerank_navhard_with_geoverify4d.py --config configs/navsim_v2.yaml \
  --checkpoint <any checkpoint, only needed for learned variants> --variants ltf_base ltf_static3d \
  --manifest outputs/navhard_flow/navhard_manifest.pt --bev-cache-dir outputs/navhard_flow/bev_cache --output-dir outputs/navhard_flow
python scripts/score_navhard_submissions.py --work-dir outputs/navhard_flow \
  --metric-cache-path <navhard_metric_cache> --split navhard_two_stage --variants ltf_base ltf_static3d

# Privileged oracle analysis (diagnostic only)
python scripts/eval_navhard_oracle4d.py --metric-cache-path <navhard_metric_cache> --output-dir outputs/navhard_oracle

# Learned-4D analysis on nuScenes (not part of the main method)
python scripts/train.py --config configs/default.yaml --dataset nuscenes_cache \
  --cache-dir data/cache/nuscenes_trainval_h8 --meta-dir /content/nuscenes_meta --version v1.0-trainval \
  --forecaster-mode flow_4d --epochs 30 --batch-size 32 --device auto --output-dir checkpoints/geoverify4d_flow_h8
python scripts/eval_nuscenes_flow.py --config configs/default.yaml --cache-dir data/cache/nuscenes_trainval_h8 \
  --meta-dir /content/nuscenes_meta --version v1.0-trainval --bootstrap-samples 1000 \
  --checkpoints Flow4D_VJEPA2=checkpoints/geoverify4d_flow_h8/checkpoint.pt --output outputs/nuscenes_flow_eval.json
```

Colab: [wm_ad_pro.ipynb](wm_ad_pro.ipynb) pulls code from GitHub, so commit and push before running.

## Data rules

Never tune on `navhard_two_stage`, `navtest`, `warmup_two_stage` (contained in navhard) or `navmini` (shares logs with navhard). `navtrain` is log-disjoint from both test splits and is the only NAVSIM source for a dev split. HUGSIM is the held-out test. Record the commit hash with every result.
