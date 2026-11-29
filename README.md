# 4D-GeoVerify v2

**Self-Supervised 4D Geometric Grounding for Action-Conditioned Latent World Models in End-to-End Autonomous Driving**

## Key Architectural Fixes (v2)
1. **Frozen Encoders Only (`V-JEPA 2` + `Depth Anything V2 Metric`)**: Extracts and caches multi-view visual and depth representations offline; trains only a lightweight 4D BEV Forecaster (`GeoForecaster4D`) + Factorized Verifier (`GeoEnergyVerifier4D`) (~4–10M trainable parameters).
2. **Continuous Multi-Frame Self-Supervision**: Uses continuous 2Hz camera sequences (`nuScenes-mini` / `nuScenes`) so real future camera frames `t + tau` supervise 4D occupancy without 3D bounding-box labels or simulator privileged scores.
3. **3-Front-Camera Lifting + Ground-Plane Scale Calibration + Occlusion Masking**: Calibrates monocular depth scale online from camera mounting height on the road plane, splats into a height-stratified 2-channel BEV grid (`Obstacle z ∈ [0.30, 2.50] m`, `Ground z ∈ [-0.30, 0.25] m`), and masks occluded rays behind foreground obstacles.
4. **Factorized Physics + Semantic Energy Verifier**: Separates ego-frame 4D occupancy forecasting from footprint sweeping (`E_obs`, `E_road`), paired with a bounded action-conditioned semantic residual (`PC-Latent`) trained via counterfactual hard negatives (collision, off-road, standstill-trap, and base proposals).

## Quickstart
```bash
# 1. Run unit & integration tests
.venv/bin/pytest -v tests/test_pipeline.py

# 2. Run 4-way synthetic dynamic-traffic ablation (MPS / CUDA / CPU)
.venv/bin/python scripts/run_ablations.py --dataset synthetic --epochs 12 --device auto

# 3. Download nuScenes-mini (~4.17 GB) and extract frozen V-JEPA 2 + Metric Depth cache
.venv/bin/python scripts/download_nuscenes_mini.py --output-dir data/nuscenes-mini
.venv/bin/python scripts/extract_cache.py --dataroot data/nuscenes-mini --cache-dir data/cache/nuscenes_mini --max-scenes 4 --encoder vjepa2 --device auto

# 4. Run 4-way ablation on real nuScenes-mini cache
.venv/bin/python scripts/run_ablations.py --dataset nuscenes_cache --cache-dir data/cache/nuscenes_mini --epochs 8 --device auto
```
