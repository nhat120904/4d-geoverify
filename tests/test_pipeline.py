"""Unit and integration tests for 4D-GeoVerify v2."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from geoverify4d.config import BEVConfig, GeoVerifyConfig
from geoverify4d.data.counterfactuals import generate_counterfactual_negatives
from geoverify4d.data.synthetic import SyntheticDynamicTrafficDataset
from geoverify4d.geometry.advection import advect_4d_bev_from_history
from geoverify4d.geometry.lifting import (
    calibrate_depth_from_ground_plane,
    check_obb_collision_sat,
    compute_multiview_visibility_mask,
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
)
from geoverify4d.models.forecaster_4d import (
    GeoForecaster4D,
    anchor_4d_probs_with_t0,
    compute_4d_geo_loss,
)
from geoverify4d.models.verifier import (
    GeoEnergyVerifier4D,
    compute_verifier_loss,
    select_safety_gated_trajectory,
)
from geoverify4d.planners.proposals import (
    BaseImitationScorer,
    KinematicLatticeProposalGenerator,
)


def _pinhole_camera(width: int = 320, height: int = 180, fx: float = 240.0, cam_z: float = 1.5):
    K = np.array(
        [[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    # Camera frame: +x right, +y down, +z forward -> Ego frame: +x forward, +y left, +z up
    T_cam_to_ego = np.array(
        [
            [0.0, 0.0, 1.0, 1.6],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, cam_z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return K, T_cam_to_ego, (height, width)


def test_ground_plane_depth_scale_calibration():
    K, T_c2e, (H, W) = _pinhole_camera()
    # Synthesize exact ground depth map at z_ego = 0 for lower pixels, perturbed by 1.35x drift
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    rays_cam = np.stack(
        [(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)],
        axis=-1,
    )
    rays_ego = rays_cam @ T_c2e[:3, :3].T
    r_z = rays_ego[..., 2]
    d_true = np.where(r_z < -0.05, -T_c2e[2, 3] / np.minimum(r_z, -1e-4), 20.0)
    d_true = np.clip(d_true, 1.0, 40.0).astype(np.float32)

    drift_factor = 1.35
    d_perturbed = d_true / drift_factor
    d_cal, est_scale = calibrate_depth_from_ground_plane(d_perturbed, K, T_c2e)

    assert abs(est_scale - drift_factor) / drift_factor < 0.02
    assert np.median(np.abs(d_cal[int(0.7 * H) :] - d_true[int(0.7 * H) :])) < 0.15


def test_height_stratified_bev_separates_ground_and_obstacle():
    bev_cfg = BEVConfig()
    # Dense ground points along x in [0, 28], y in [-3.5, 3.5], z = 0.0 (>= 2 pts per BEV cell)
    xs = np.linspace(0.0, 28.0, 140)
    ys = np.linspace(-3.5, 3.5, 35)
    gx, gy = np.meshgrid(xs, ys)
    gnd_pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1).astype(np.float32)

    # Obstacle box at (15.0, 5.0, 1.0)
    obs_pts = np.array([[15.0, 5.0, 1.0]] * 10, dtype=np.float32)
    pts = np.concatenate([gnd_pts, obs_pts], axis=0)

    bev, _ = splat_points_to_height_stratified_bev(pts, bev_cfg)
    assert bev.shape == (2, bev_cfg.nx, bev_cfg.ny)

    # Ground channel populated along corridor, obstacle channel empty on corridor
    ix_road = int((15.0 - bev_cfg.x_min) / bev_cfg.resolution)
    iy_road = int((0.0 - bev_cfg.y_min) / bev_cfg.resolution)
    iy_obs = int((5.0 - bev_cfg.y_min) / bev_cfg.resolution)
    assert bev[1, ix_road, iy_road] > 0.4
    assert bev[0, ix_road, iy_road] == 0.0
    assert bev[0, ix_road, iy_obs] > 0.8

    # Check differentiable physics energy: safe trajectory along y=0 has E_obs ~ 0, E_road ~ 0
    verifier = GeoEnergyVerifier4D(bev_cfg, GeoVerifyConfig().model, visual_dim=64, horizon=6)
    bev_probs = torch.from_numpy(bev).unsqueeze(0).unsqueeze(0).expand(1, 6, 2, bev_cfg.nx, bev_cfg.ny)
    safe_traj = torch.zeros(1, 1, 6, 3)
    for t in range(6):
        safe_traj[0, 0, t, 0] = 6.0 + 3.0 * t
    e_obs, e_road = verifier.compute_4d_physics_energy(safe_traj, bev_probs)
    assert e_obs.item() < 0.05
    assert e_road.item() < 0.05


def test_visibility_mask_culls_occluded_cells_behind_obstacle():
    bev_cfg = BEVConfig()
    K, T_c2e, hw = _pinhole_camera()

    obs_ref = np.zeros((bev_cfg.nx, bev_cfg.ny), dtype=np.float32)
    # Place an obstacle wall at x = 12m, y in [-2, 2]
    ix_wall = int((12.0 - bev_cfg.x_min) / bev_cfg.resolution)
    iy0 = int((-2.0 - bev_cfg.y_min) / bev_cfg.resolution)
    iy1 = int((2.0 - bev_cfg.y_min) / bev_cfg.resolution)
    obs_ref[ix_wall, iy0:iy1] = 1.0

    vis = compute_multiview_visibility_mask(bev_cfg, [K], [T_c2e], [hw], obs_bev_ref=obs_ref)
    ix_front = int((8.0 - bev_cfg.x_min) / bev_cfg.resolution)
    ix_behind = int((20.0 - bev_cfg.x_min) / bev_cfg.resolution)
    iy_center = int((0.0 - bev_cfg.y_min) / bev_cfg.resolution)

    assert vis[ix_front, iy_center] == 1.0
    assert vis[ix_behind, iy_center] == 0.0


def test_sat_obb_collision_exactness():
    ego_traj = np.array([[10.0, 0.0, 0.0], [15.0, 0.0, 0.3]], dtype=np.float32)
    # Step 0: overlapping rotated box; Step 1: separated parallel box
    gt_boxes = [
        [[11.5, 0.8, 0.4, 4.0, 1.8]],
        [[15.0, 4.5, 0.3, 4.0, 1.8]],
    ]
    coll = check_obb_collision_sat(ego_traj, gt_boxes, ego_length=4.5, ego_width=2.0)
    assert coll[0] == True
    assert coll[1] == False


def test_forecaster_verifier_gradients_and_modes():
    cfg = GeoVerifyConfig()
    cfg.model.d_model = 128
    cfg.model.num_heads = 4
    ds = SyntheticDynamicTrafficDataset(num_samples=4, split="train", bev_cfg=cfg.bev, horizon=6, visual_dim=128)
    batch = {
        "vis_tokens": torch.stack([ds[i]["vis_tokens"] for i in range(2)]),
        "z_fut_pooled": torch.stack([ds[i]["z_fut_pooled"] for i in range(2)]),
        "bev_t0": torch.stack([ds[i]["bev_t0"] for i in range(2)]),
        "vis_t0": torch.stack([ds[i]["vis_t0"] for i in range(2)]),
        "bev_future": torch.stack([ds[i]["bev_future"] for i in range(2)]),
        "vis_future": torch.stack([ds[i]["vis_future"] for i in range(2)]),
        "ego_kin": torch.stack([ds[i]["ego_kin"] for i in range(2)]),
        "expert_traj": torch.stack([ds[i]["expert_traj"] for i in range(2)]),
        "command": torch.tensor([ds[i]["command"] for i in range(2)], dtype=torch.long),
    }

    prop_gen = KinematicLatticeProposalGenerator(horizon=6, num_proposals=32)
    proposals = prop_gen.generate(batch["ego_kin"])
    neg_trajs, severity = generate_counterfactual_negatives(
        batch["expert_traj"], batch["bev_future"], batch["vis_future"], proposals, cfg.bev, num_neg=8
    )

    for mode in ("full_4d", "vjepa_only", "static_3d"):
        cfg.model.forecaster_mode = mode
        forecaster = GeoForecaster4D(cfg.bev, cfg.model, visual_dim=128, horizon=6)
        verifier = GeoEnergyVerifier4D(cfg.bev, cfg.model, visual_dim=128, horizon=6)
        base_scorer = BaseImitationScorer(d_model=cfg.model.d_model, horizon=6)

        f_out = forecaster(batch["vis_tokens"], batch["bev_t0"], batch["vis_t0"], batch["ego_kin"])
        assert f_out["probs"].shape == (2, 6, 2, cfg.bev.nx, cfg.bev.ny)
        assert torch.isfinite(f_out["probs"]).all()

        base_exp = base_scorer(batch["expert_traj"].unsqueeze(1), batch["ego_kin"], batch["command"]).squeeze(1)
        base_neg = base_scorer(neg_trajs, batch["ego_kin"], batch["command"])

        l_ver, _ = compute_verifier_loss(
            verifier,
            batch["expert_traj"],
            neg_trajs,
            severity,
            f_out["probs"],
            f_out["vis_flat"],
            batch["command"],
            batch["z_fut_pooled"],
            base_exp,
            base_neg,
        )
        if mode != "static_3d":
            l_geo, _ = compute_4d_geo_loss(
                f_out["logits"], f_out["probs"], batch["bev_future"], batch["vis_future"], cfg.bev
            )
            total = l_geo + l_ver
        else:
            total = l_ver

        total.backward()
        assert torch.isfinite(total)

        # Verify differentiable physics energy propagates gradient into forecaster logits
        if mode == "full_4d":
            has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in forecaster.parameters())
            assert has_grad

        n_params_m = (
            sum(p.numel() for p in forecaster.parameters())
            + sum(p.numel() for p in verifier.parameters())
        ) / 1e6
        assert 0.5 <= n_params_m <= 12.0


def test_anchor_4d_probs_with_t0_preserves_visible_road_and_denoises():
    B, H, Nx, Ny = 1, 8, 80, 80
    probs_4d = torch.zeros(B, H, 2, Nx, Ny)
    # Simulate domain shift: forecaster underpredicts visible road (0.05) and adds low background haze (0.10)
    probs_4d[:, :, 0] = 0.10
    probs_4d[:, :, 1] = 0.05
    # Dynamic obstacle predicted at future step t=6
    probs_4d[:, 6, 0, 45, 40] = 0.90

    bev_t0 = torch.zeros(B, 2, Nx, Ny)
    bev_t0[:, 1, 20:50, 35:45] = 0.92  # Observed drivable ground at t=0
    bev_t0[:, 0, 25, 40] = 0.85  # Near-field obstacle observed at t=0

    vis_t0 = torch.zeros(B, 1, Nx, Ny)
    vis_t0[:, 0, 20:50, 35:45] = 1.0  # Camera visible road

    fused = anchor_4d_probs_with_t0(probs_4d, bev_t0, vis_t0, obs_noise_floor=0.15)
    assert fused.shape == probs_4d.shape
    # Visible road restored from bev_t0 across future steps
    assert (fused[:, :, 1, 30, 40] > 0.90).all()
    # Low 0.10 haze completely suppressed on empty road
    assert fused[:, 2, 0, 30, 40].item() == 0.0
    # Near-field static obstacle preserved at t=0, dynamic future obstacle captured at t=6
    assert fused[:, 0, 0, 25, 40].item() > 0.75
    assert fused[:, 6, 0, 45, 40].item() > 0.70


def test_select_safety_gated_trajectory_protects_safe_base_and_allows_safe_override():
    # Sample 0: base is safe (e_obs=0.05 < 0.20) -> MUST keep index 0 even if cand 1 scores higher
    # Sample 1: base collides (e_obs=0.60); cand 1 reduces obs safely (e_obs=0.05, +0.02 road);
    #           cand 2 reduces obs safely too (e_obs=0.02) but goes off-road (+0.60 road > 0.25) -> pick cand 1
    v_out = {
        "total_scores": torch.tensor([[0.0, 0.5, 0.2], [-1.0, -0.3, -0.1]]),
        "e_obs": torch.tensor([[0.05, 0.01, 0.02], [0.60, 0.05, 0.02]]),
        "e_road": torch.tensor([[0.10, 0.10, 0.10], [0.10, 0.12, 0.70]]),
    }
    best_idx, triggered = select_safety_gated_trajectory(
        v_out, trigger_obs_thresh=0.20, min_obs_reduction=0.10, max_road_increase=0.25
    )
    assert best_idx.tolist() == [0, 1]
    assert triggered.tolist() == [False, True]


def _paint_box_bev(obs: np.ndarray, bev_cfg: BEVConfig, cx: float, cy: float, lx: float = 4.0, ly: float = 2.0) -> None:
    ix0 = max(0, int((cx - 0.5 * lx - bev_cfg.x_min) / bev_cfg.resolution))
    ix1 = min(bev_cfg.nx, int((cx + 0.5 * lx - bev_cfg.x_min) / bev_cfg.resolution) + 1)
    iy0 = max(0, int((cy - 0.5 * ly - bev_cfg.y_min) / bev_cfg.resolution))
    iy1 = min(bev_cfg.ny, int((cy + 0.5 * ly - bev_cfg.y_min) / bev_cfg.resolution) + 1)
    obs[ix0:ix1, iy0:iy1] = 0.9


def test_advect_4d_bev_moving_lead_static_wall_and_crossing():
    bev_cfg = BEVConfig()
    # 1. Moving lead car (10 m/s ahead of ego driving 10 m/s -> constant 14m relative distance)
    bev_hist = np.zeros((3, 2, bev_cfg.nx, bev_cfg.ny), dtype=np.float32)
    bev_hist[:, 1, 15:65, 32:48] = 0.9  # Road corridor
    for k in range(3):
        _paint_box_bev(bev_hist[k, 0], bev_cfg, cx=14.0, cy=0.0)
        # Also place a stationary parked car (world x=26m -> ego frame 26, 21, 16)
        _paint_box_bev(bev_hist[k, 0], bev_cfg, cx=26.0 - 5.0 * k, cy=5.0)

    ego_kin = np.tile(np.array([[10.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
    probs_adv, info = advect_4d_bev_from_history(bev_hist, ego_kin, bev_cfg, horizon=8, dt=0.5)
    assert info["num_dynamic"] == 1
    vx, vy = info["velocities_mps"][0]
    assert abs(vx - 10.0) <= 1.0 and abs(vy) <= 1.0

    # At h=2 (t=1.0s), moving lead car at x=14m must clear 14m and appear at x=24m
    ix_14 = int((14.0 - bev_cfg.x_min) / bev_cfg.resolution)
    ix_24 = int((24.0 - bev_cfg.x_min) / bev_cfg.resolution)
    iy_0 = int((0.0 - bev_cfg.y_min) / bev_cfg.resolution)
    assert probs_adv[1, 0, ix_14, iy_0] == 0.0
    assert probs_adv[1, 0, ix_24, iy_0] > 0.8

    # Stationary parked car at t=0 (cx=16.0, cy=5.0) stays crisp at cx=16.0, cy=5.0 across all steps
    ix_park = int((16.0 - bev_cfg.x_min) / bev_cfg.resolution)
    iy_park = int((5.0 - bev_cfg.y_min) / bev_cfg.resolution)
    assert (probs_adv[:, 0, ix_park, iy_park] > 0.8).all()
    assert (probs_adv[:, 1, 40, iy_0] > 0.8).all()

    # 2. Crossing vehicle moving laterally vy = -6.0 m/s across road ahead of stopped ego
    bev_cross = np.zeros((3, 2, bev_cfg.nx, bev_cfg.ny), dtype=np.float32)
    bev_cross[:, 1, 15:65, 20:60] = 0.9  # Road support
    for k, cy in enumerate((9.0, 6.0, 3.0)):
        _paint_box_bev(bev_cross[k, 0], bev_cfg, cx=15.0, cy=cy, lx=2.0, ly=3.5)
    ego_stop = np.zeros((4, 5), dtype=np.float32)
    probs_cross, info_cross = advect_4d_bev_from_history(bev_cross, ego_stop, bev_cfg, horizon=8, dt=0.5)
    assert info_cross["num_dynamic"] == 1
    ix_15 = int((15.0 - bev_cfg.x_min) / bev_cfg.resolution)
    # At h=1 (t=0.5s), crossing vehicle moves from y=3.0 -> y=0.0!
    assert probs_cross[0, 0, ix_15, iy_0] > 0.8
