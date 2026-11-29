# 4D-GeoVerify v2

**Self-Supervised 4D Geometric Grounding for Action-Conditioned Latent World Models in End-to-End Autonomous Driving**

> 📄 **Full Research Proposal & Engineering Blueprint:** See [docs/RESEARCH_PROPOSAL.md](docs/RESEARCH_PROPOSAL.md) (SOTA positioning, math formulation, 7 architectural/calibration fixes, 4-stage dataset scaling roadmap, and ablation plan).

## Key Architectural Highlights (v2)
1. **Frozen Encoders Only (`V-JEPA 2` + `Depth Anything V2 Metric`):** Caches multi-view visual & depth features offline; trains only a lightweight 4D BEV Forecaster (`GeoForecaster4D`) + Factorized Verifier (`GeoEnergyVerifier4D`) (`~4.3M` trainable parameters, `2.74 ms/frame` on CUDA).
2. **Continuous Multi-Frame Self-Supervision:** Uses continuous 2Hz camera sequences (`nuScenes v1.0-trainval` for full pretraining; `nuScenes-mini` for Stage-0 smoke testing) so real future camera frames `t + tau` supervise 4D occupancy without 3D bounding-box labels or simulator privileged scores.
3. **3-Front-Camera Lifting + Center-Rig Calibration + Occlusion Masking:** Calibrates monocular depth scale online from camera mounting height (`center camera` shared across the rig), splats into a height-stratified 2-channel BEV grid (`Obstacle z ∈ [0.40, 2.50] m`, `Ground z ∈ [-0.45, 0.35] m`), and masks occluded rays behind foreground obstacles.
4. **Factorized Physics + Semantic Energy Verifier:** Separates ego-frame 4D occupancy forecasting from footprint sweeping (`E_obs` with excess-risk threshold `> 0.35`, `E_road`), paired with a bounded action-conditioned semantic residual (`PC-Latent`) trained via counterfactual hard negatives.

## Quickstart
```bash
# 1. Run full unit & NAVSIM adapter test suite
.venv/bin/pytest -v tests/

# 2. Stage 0 (Smoke Test): Synthetic dynamic-traffic & nuScenes-mini (10 scenes)
.venv/bin/python scripts/run_ablations.py --dataset synthetic --epochs 15 --device auto
.venv/bin/python scripts/download_nuscenes_mini.py --output-dir data/nuscenes-mini
.venv/bin/python scripts/extract_cache.py --dataroot data/nuscenes-mini --cache-dir data/cache/nuscenes_mini --val-scenes 2 --encoder vjepa2 --device auto
.venv/bin/python scripts/run_ablations.py --dataset nuscenes_cache --cache-dir data/cache/nuscenes_mini --epochs 25 --batch-size 16 --device auto

# 3. Stage 1 (Paper Pretraining): Full nuScenes v1.0-trainval (700 train / 150 val scenes)
#    Use --version v1.0-trainval after extracting full nuScenes blobs to data/nuscenes/
# .venv/bin/python scripts/extract_cache.py --dataroot data/nuscenes --version v1.0-trainval --cache-dir data/cache/nuscenes_full --encoder vjepa2 --device auto
# .venv/bin/python scripts/train.py --config configs/default.yaml --dataset nuscenes_cache --cache-dir data/cache/nuscenes_full --epochs 30 --batch-size 32 --output-dir checkpoints/nuscenes_full

# 4. Stage 2 (Main Pseudo-Closed-Loop Eval): NAVSIM v2 (navtest / navhard_two_stage)
# .venv/bin/python scripts/eval_navsim_v2.py --split navhard_two_stage --checkpoint checkpoints/nuscenes_full/checkpoint.pt
```

See [wm_ad.ipynb](wm_ad.ipynb) (synced with Google Drive at `My Drive/4D-GeoVerify/wm_ad.ipynb`) for 1-click Colab GPU execution.
