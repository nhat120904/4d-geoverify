"""Unit tests for Phase 0 Semantic-3D BEV lifting, semantic energies, and Go/No-Go diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from geoverify4d.config import BEVConfig, ModelConfig
from geoverify4d.encoders.backbones import (
    SEM_DRIVABLE_ROAD,
    SEM_DYNAMIC_AGENT,
    SEM_IGNORE,
    SEM_LANE_MARKING,
    SEM_OFFROAD_CURB,
    SEM_STATIC_OBSTACLE,
    build_mapillary_group_lut,
)
from geoverify4d.geometry.lifting import (
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
    splat_semantic_multiview_to_bev,
)
from geoverify4d.models.verifier import (
    GeoEnergyVerifier4D,
    compute_semantic_bev_energies,
)
from scripts.diag_phase0_semantic3d import (
    compute_phase0_verdict,
    evaluate_phase0_signals,
    format_phase0_markdown,
)


def test_build_mapillary_group_lut_taxonomy_mapping():
    id2label = {
        0: "Road",
        1: "Service Lane",
        2: "Curb",
        3: "Sidewalk",
        4: "Lane Marking - General",
        5: "Crosswalk - Plain",
        6: "Car",
        7: "Person",
        8: "Pole",
        9: "Building",
        10: "Ego Vehicle",
        11: "Sky",
    }
    lut, grouped = build_mapillary_group_lut(id2label)
    assert lut[0] == SEM_DRIVABLE_ROAD
    assert lut[1] == SEM_DRIVABLE_ROAD
    assert lut[2] == SEM_OFFROAD_CURB
    assert lut[3] == SEM_OFFROAD_CURB
    assert lut[4] == SEM_LANE_MARKING
    assert lut[5] == SEM_LANE_MARKING
    assert lut[6] == SEM_DYNAMIC_AGENT
    assert lut[7] == SEM_DYNAMIC_AGENT
    assert lut[8] == SEM_STATIC_OBSTACLE
    assert lut[9] == SEM_STATIC_OBSTACLE
    assert lut[10] == SEM_IGNORE
    assert lut[11] == SEM_IGNORE
    assert len(grouped["drivable_road"]) == 2

    with pytest.raises(ValueError, match="Mismatched taxonomy"):
        build_mapillary_group_lut({0: "Unlabeled", 1: "Sky"})


def test_semantic_3d_separates_flat_road_vs_sidewalk_where_height_bev_is_blind():
    bev_cfg = BEVConfig()
    H_img, W_img = 180, 480
    fx, fy = 160.0, 200.0
    cx, cy = W_img * 0.5, H_img * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_c2e = np.array(
        [
            [0.0, 0.0, 1.0, 1.6],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    # Synthesize flat z=0 ground plane seen from pinhole camera; y in [3.5, 9.0] is flat sidewalk at z=0
    uu, vv = np.meshgrid(np.arange(W_img, dtype=np.float32), np.arange(H_img, dtype=np.float32))
    rays_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    rays_ego = rays_cam @ T_c2e[:3, :3].T
    r_z = rays_ego[..., 2]
    below = r_z < -0.05
    d_ground = np.where(below, -T_c2e[2, 3] / np.minimum(r_z, -1e-4), 40.0)
    depth = np.clip(d_ground, 1.5, 40.0).astype(np.float32)

    pts_y = T_c2e[1, 3] + rays_ego[..., 1] * depth
    sem_map = np.full((H_img, W_img), SEM_IGNORE, dtype=np.int8)
    sem_map[below & (pts_y <= 3.0) & (pts_y >= -3.5)] = SEM_DRIVABLE_ROAD
    sem_map[below & (np.abs(pts_y - 2.2) < 0.30)] = SEM_LANE_MARKING
    sem_map[below & (pts_y > 3.0)] = SEM_OFFROAD_CURB

    # Verify old Height-Bin BEV is blind to flat z=0 sidewalk vs z=0 road inside visible FoV
    pts_ego, _ = lift_multiview_depth_to_ego_points([depth], [K], [T_c2e], min_depth=1.5, max_depth=35.0, stride=1)
    old_bev, _ = splat_points_to_height_stratified_bev(pts_ego, bev_cfg)
    old_verifier = GeoEnergyVerifier4D(bev_cfg, ModelConfig(), horizon=8)

    # 3 candidate trajectories well inside FoV (x in [8..26]): y=0 (road), y=4.4 (flat sidewalk), y=2.2 (lane marking)
    trajs = torch.zeros(1, 3, 8, 3)
    xs = torch.linspace(8.0, 26.0, 8)
    trajs[0, :, :, 0] = xs
    trajs[0, 0, :, 1] = 0.0
    trajs[0, 1, :, 1] = 4.4
    trajs[0, 2, :, 1] = 2.2

    with torch.inference_mode():
        _, old_e_road = old_verifier.compute_4d_physics_energy(
            trajs, torch.from_numpy(old_bev).unsqueeze(0).unsqueeze(0).expand(1, 8, 2, bev_cfg.nx, bev_cfg.ny)
        )
    assert abs(old_e_road[0, 1].item() - old_e_road[0, 0].item()) < 0.05

    # New Semantic-3D BEV strongly separates road vs flat sidewalk & detects lane straddling
    sem_bev, scales = splat_semantic_multiview_to_bev([depth], [sem_map], [K], [T_c2e], bev_cfg, stride=1)
    assert sem_bev.shape == (5, bev_cfg.nx, bev_cfg.ny)
    assert len(scales) == 1
    assert abs(scales[0] - 1.0) < 0.02

    sem_out = compute_semantic_bev_energies(trajs, torch.from_numpy(sem_bev).unsqueeze(0), bev_cfg, dt=0.5)
    assert sem_out["e_sem_offroad"][0, 0].item() < 0.05
    assert sem_out["e_sem_road_deficit"][0, 0].item() < 0.05
    assert sem_out["e_sem_offroad"][0, 1].item() > 0.30
    assert sem_out["e_sem_road_deficit"][0, 1].item() > 0.20
    assert sem_out["e_sem_lane"][0, 2].item() > sem_out["e_sem_lane"][0, 0].item() + 0.05


def test_phase0_diagnostics_and_verdict_gates():
    rng = np.random.default_rng(7)
    n = 200
    y_dac = (rng.random(n) < 0.25)
    y_nc = (rng.random(n) < 0.15)
    targets = {
        "NC<1": y_nc,
        "DAC<1": y_dac,
        "DDC<1": rng.random(n) < 0.15,
        "LK<1": rng.random(n) < 0.40,
        "NC|DAC": y_nc | y_dac,
        "AnyMult": y_nc | y_dac,
    }
    signals = {
        "old_e_road": rng.uniform(0, 1, size=n),
        "sem_e_offroad": y_dac.astype(np.float64) * 0.8 + rng.normal(0.0, 0.2, size=n),
        "sem_e_road_deficit": y_dac.astype(np.float64) * 0.6 + rng.normal(0.0, 0.25, size=n),
        "sem_e_dac_combo": y_dac.astype(np.float64) * 0.9 + rng.normal(0.0, 0.2, size=n),
        "sem_e_obs": y_nc.astype(np.float64) * 0.8 + rng.normal(0.0, 0.2, size=n),
    }
    res_go = evaluate_phase0_signals(signals, targets, n_boot=100, seed=0)
    gate_go = compute_phase0_verdict(res_go)
    assert gate_go["verdict"] == "GO"
    assert gate_go["best_sem_dac_auroc"] >= 0.85
    md = format_phase0_markdown({"n_stage2": n, "n_stage1": 50, "gate": gate_go, "stage2": res_go})
    assert "Phase 0 Go/No-Go Report" in md
    assert "GO" in md

    gate_border = compute_phase0_verdict(
        {
            "old_e_road": {"DAC<1": {"auroc": 0.46}},
            "sem_e_offroad": {"DAC<1": {"auroc": 0.67}},
            "sem_e_obs": {"NC<1": {"auroc": 0.72}},
        }
    )
    assert gate_border["verdict"] == "BORDERLINE"

    gate_nogo = compute_phase0_verdict(
        {
            "old_e_road": {"DAC<1": {"auroc": 0.50}},
            "sem_e_offroad": {"DAC<1": {"auroc": 0.58}},
            "sem_e_obs": {"NC<1": {"auroc": 0.70}},
        }
    )
    assert gate_nogo["verdict"] == "NO-GO"
