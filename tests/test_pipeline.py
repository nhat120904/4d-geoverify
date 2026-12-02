"""Core unit tests for 3D geometric lifting, BEV energy verification, and safety gating."""

from __future__ import annotations

import numpy as np
import torch

from geoverify4d.config import BEVConfig, GeoVerifyConfig
from geoverify4d.geometry.lifting import (
    calibrate_depth_from_ground_plane,
    check_obb_collision_sat,
    compute_multiview_visibility_mask,
    splat_points_to_height_stratified_bev,
)
from geoverify4d.models.verifier import (
    GeoEnergyVerifier4D,
    select_safety_gated_trajectory,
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
    verifier = GeoEnergyVerifier4D(bev_cfg, GeoVerifyConfig().model, horizon=6)
    bev_probs = torch.from_numpy(bev).unsqueeze(0).unsqueeze(0).expand(1, 6, 2, bev_cfg.nx, bev_cfg.ny)
    safe_traj = torch.zeros(1, 1, 6, 3)
    for t in range(6):
        safe_traj[0, 0, t, 0] = 6.0 + 3.0 * t
    out = verifier(safe_traj, torch.zeros(1, 1), bev_probs)
    assert out["e_obs"].item() < 0.05
    assert out["e_road"].item() < 0.05
    assert out["total_scores"].item() > -0.15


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
    gt_boxes = [
        [[11.5, 0.8, 0.4, 4.0, 1.8]],
        [[15.0, 4.5, 0.3, 4.0, 1.8]],
    ]
    coll = check_obb_collision_sat(ego_traj, gt_boxes, ego_length=4.5, ego_width=2.0)
    assert coll[0] == True
    assert coll[1] == False


def test_select_safety_gated_trajectory_protects_safe_base_and_allows_safe_override():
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
