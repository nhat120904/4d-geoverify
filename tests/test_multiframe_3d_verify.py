"""Unit and integration tests for Pacifica rear-axle footprint, multi-frame 3D BEV fusion, and verify_navsim_3d."""

from __future__ import annotations

import math
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence, Tuple

import numpy as np
import pytest
import torch

from geoverify4d.config import BEVConfig, ModelConfig
from geoverify4d.geometry.lifting import (
    ego_footprint_sample_points,
    fuse_multiframe_ego_bevs,
    relative_se2_transforms_to_last,
    se2_pose_to_matrix,
)
from geoverify4d.models.verifier import GeoEnergyVerifier4D


def _render_world_scene_depth(
    K: np.ndarray,
    T_c2e: np.ndarray,
    hw: Tuple[int, int],
    ego_pose_xyh: Sequence[float],
    world_boxes: Iterable[Tuple[float, float, float, float, float, float]],
    far: float = 60.0,
) -> np.ndarray:
    """Exact pinhole raycast depth map (meters) for a flat world road z=0 plus world AABBs."""
    H, W = hw
    T_w2e = np.linalg.inv(se2_pose_to_matrix(ego_pose_xyh)).astype(np.float32)
    T_w2c = (np.linalg.inv(T_c2e) @ T_w2e).astype(np.float32)
    T_c2w = np.linalg.inv(T_w2c).astype(np.float32)

    vs, us = np.meshgrid(
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing="ij",
    )
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    rays_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)  # (H, W, 3)

    R_cw = T_c2w[:3, :3]
    origin_w = T_c2w[:3, 3]
    dirs_w = rays_cam @ R_cw.T  # (H, W, 3)

    depth = np.full((H, W), far, dtype=np.float32)

    # Intersect with flat ground plane z_world = 0
    dz = dirs_w[..., 2]
    hit_gnd = dz < -1e-4
    t_gnd = np.where(hit_gnd, -origin_w[2] / np.where(hit_gnd, dz, -1.0), np.inf)
    valid_gnd = hit_gnd & (t_gnd > 0.2) & (t_gnd < depth)
    depth = np.where(valid_gnd, t_gnd, depth)

    # Intersect with axis-aligned world boxes (x0, x1, y0, y1, z0, z1)
    for x0, x1, y0, y1, z0, z1 in world_boxes:
        t_min = np.full((H, W), 0.2, dtype=np.float32)
        t_max = np.full((H, W), far, dtype=np.float32)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = dirs_w[..., ax]
            o_ax = float(origin_w[ax])
            safe_d = np.where(np.abs(d_ax) > 1e-6, d_ax, 1e-6)
            t1 = (b0 - o_ax) / safe_d
            t2 = (b1 - o_ax) / safe_d
            t_lo = np.where(np.abs(d_ax) > 1e-6, np.minimum(t1, t2), np.where((o_ax >= b0) & (o_ax <= b1), -np.inf, np.inf))
            t_hi = np.where(np.abs(d_ax) > 1e-6, np.maximum(t1, t2), np.where((o_ax >= b0) & (o_ax <= b1), np.inf, -np.inf))
            t_min = np.maximum(t_min, t_lo)
            t_max = np.minimum(t_max, t_hi)
        hit_box = t_max >= t_min
        depth = np.where(hit_box & (t_min < depth), t_min, depth)

    return depth.astype(np.float32)


def _synthetic_camera():
    hw = (120, 160)
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_c2e = np.eye(4, dtype=np.float32)
    # Standard forward camera in rear-axle ego frame (+x forward, +y left, +z up)
    T_c2e[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    T_c2e[:3, 3] = np.array([1.6, 0.0, 1.5], dtype=np.float32)
    return hw, K, T_c2e


def test_rear_axle_pacifica_footprint_and_energy():
    # Heading = 0 -> x spans [-1.127, 4.049], y spans [-1.1485, 1.1485]
    traj0 = torch.zeros(1, 1, 3)
    pts0 = ego_footprint_sample_points(
        traj0, ego_length=5.176, ego_width=2.297, safety_margin=0.0, center_offset_x=1.461
    )
    assert np.isclose(pts0[..., 0].min().item(), -1.127, atol=1e-4)
    assert np.isclose(pts0[..., 0].max().item(), 4.049, atol=1e-4)
    assert np.isclose(pts0[..., 1].min().item(), -1.1485, atol=1e-4)
    assert np.isclose(pts0[..., 1].max().item(), 1.1485, atol=1e-4)

    # Heading = +pi/2 -> local +x aligns with global +y
    traj90 = torch.tensor([[[0.0, 0.0, math.pi / 2.0]]], dtype=torch.float32)
    pts90 = ego_footprint_sample_points(
        traj90, ego_length=5.176, ego_width=2.297, safety_margin=0.0, center_offset_x=1.461
    )
    assert np.isclose(pts90[..., 1].min().item(), -1.127, atol=1e-4)
    assert np.isclose(pts90[..., 1].max().item(), 4.049, atol=1e-4)
    assert np.isclose(pts90[..., 0].min().item(), -1.1485, atol=1e-4)
    assert np.isclose(pts90[..., 0].max().item(), 1.1485, atol=1e-4)

    # An obstacle 3.8m ahead of rear axle hits the front bumper (x <= 4.049) when offset=1.461,
    # whereas offset=0.0 (max x = 2.588 + 0.25 = 2.838) completely misses it.
    bev_cfg_pacifica = BEVConfig(
        ego_length=5.176, ego_width=2.297, ego_center_offset_x=1.461, safety_margin=0.25
    )
    bev_cfg_centered = BEVConfig(
        ego_length=5.176, ego_width=2.297, ego_center_offset_x=0.0, safety_margin=0.25
    )
    v_pac = GeoEnergyVerifier4D(bev_cfg_pacifica, ModelConfig(), horizon=1)
    v_cen = GeoEnergyVerifier4D(bev_cfg_centered, ModelConfig(), horizon=1)

    bev_probs = torch.zeros(1, 1, 2, bev_cfg_pacifica.nx, bev_cfg_pacifica.ny)
    ix = int((3.8 - bev_cfg_pacifica.x_min) / bev_cfg_pacifica.resolution)
    iy = int((0.0 - bev_cfg_pacifica.y_min) / bev_cfg_pacifica.resolution)
    bev_probs[0, 0, 0, ix - 1 : ix + 2, iy - 1 : iy + 2] = 0.95

    static_traj = torch.zeros(1, 1, 1, 3)
    e_pac, _ = v_pac.compute_4d_physics_energy(static_traj, bev_probs)
    e_cen, _ = v_cen.compute_4d_physics_energy(static_traj, bev_probs)
    assert e_pac.item() > 0.3
    assert e_cen.item() == 0.0


def test_relative_se2_transforms_invariance():
    poses = np.array([[10.0, 5.0, 0.3], [12.0, 5.8, 0.45], [14.5, 6.7, 0.65]], dtype=np.float32)
    rel = relative_se2_transforms_to_last(poses)
    assert np.allclose(rel[-1], np.eye(4, dtype=np.float32), atol=1e-6)

    # Apply global rigid rotation + translation to poses; relative transforms must remain identical
    theta = 1.37
    R_g = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float32)
    shifted = np.zeros_like(poses)
    shifted[:, :2] = poses[:, :2] @ R_g.T + np.array([-42.0, 19.5], dtype=np.float32)
    shifted[:, 2] = poses[:, 2] + theta
    rel_shifted = relative_se2_transforms_to_last(shifted)
    for a, b in zip(rel, rel_shifted):
        assert np.allclose(a, b, atol=1e-5)

    # Check transforming a world point from frame 0 ego coords to last-frame ego coords
    p_world = np.array([21.3, 8.9, 1.2], dtype=np.float32)
    T0_inv = np.linalg.inv(se2_pose_to_matrix(poses[0]))
    Tlast_inv = np.linalg.inv(se2_pose_to_matrix(poses[-1]))
    p_in_0 = (T0_inv @ np.append(p_world, 1.0))[:3]
    p_in_last_expected = (Tlast_inv @ np.append(p_world, 1.0))[:3]
    p_in_last_via_rel = (rel[0] @ np.append(p_in_0, 1.0))[:3]
    assert np.allclose(p_in_last_via_rel, p_in_last_expected, atol=1e-5)


def test_multiframe_fusion_static_ghost_moving_and_invariance():
    cfg = BEVConfig()
    hw, K, T_c2e = _synthetic_camera()
    poses = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.05, 0.02],
            [4.0, 0.15, 0.05],
            [6.0, 0.30, 0.08],
        ],
        dtype=np.float32,
    )

    # Static obstacle box at world (22, 0.5) -> at t=0 ego pose (6, 0.30, 0.08), local x ~ 16m, y ~ 0m
    static_box = (21.5, 22.8, 0.0, 1.2, 0.5, 2.0)
    T_last_inv = np.linalg.inv(se2_pose_to_matrix(poses[-1]))
    p_ref = (T_last_inv @ np.array([22.15, 0.6, 1.0, 1.0], dtype=np.float32))[:3]
    ix_st = int((p_ref[0] - cfg.x_min) / cfg.resolution)
    iy_st = int((p_ref[1] - cfg.y_min) / cfg.resolution)

    # Case A: Static obstacle -> reinforced in t=0 cell + global-pose invariance
    frames_static = [
        [_render_world_scene_depth(K, T_c2e, hw, poses[k], [static_box])]
        for k in range(4)
    ]
    bev_mf, vis_mf, bev_t0 = fuse_multiframe_ego_bevs(
        frames_static, [K], [T_c2e], [hw], poses, cfg, decay=0.45, stride=1, calibrate_ground=True
    )
    assert bev_mf[0, ix_st - 1 : ix_st + 2, iy_st - 1 : iy_st + 2].max() > 0.65
    assert bev_t0[0, ix_st - 1 : ix_st + 2, iy_st - 1 : iy_st + 2].max() > 0.65
    assert bev_mf[1, 20:50, 38:43].mean() > 0.3  # calibrated ground ahead of car

    # Global pose shift+rotation invariance
    poses_global = poses.copy()
    ang = 1.15
    c, s = math.cos(ang), math.sin(ang)
    poses_global[:, :2] = poses[:, :2] @ np.array([[c, s], [-s, c]], dtype=np.float32) + np.array([50.0, -30.0], dtype=np.float32)
    poses_global[:, 2] += ang
    bev_mf_g, vis_mf_g, _ = fuse_multiframe_ego_bevs(
        frames_static, [K], [T_c2e], [hw], poses_global, cfg, decay=0.45, stride=1, calibrate_ground=True
    )
    assert np.allclose(bev_mf, bev_mf_g, atol=1e-5)
    assert np.allclose(vis_mf, vis_mf_g, atol=1e-5)

    # Case B: Moving obstacle leaves no ghost behind and remains detected at its t=0 location.
    # At k=0..2 obstacle crosses right->left at (x=14, y=-1.5 .. 0.0); at k=3 it is at (14, +3.0).
    moving_boxes = [
        (13.5, 14.5, -2.5, -1.5, 0.5, 2.0),
        (13.5, 14.5, -1.2, -0.2, 0.5, 2.0),
        (13.5, 14.5, -0.4, 0.6, 0.5, 2.0),   # occupied center lane at t=-0.5s
        (13.5, 14.5, 3.0, 4.2, 0.5, 2.0),    # moved far left by t=0 -> (14, 0) now clear!
    ]
    straight_poses = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.float32)
    frames_moving = [
        [_render_world_scene_depth(K, T_c2e, hw, straight_poses[k], [moving_boxes[k]])]
        for k in range(4)
    ]
    bev_mov, _, _ = fuse_multiframe_ego_bevs(
        frames_moving, [K], [T_c2e], [hw], straight_poses, cfg, decay=0.45, stride=1, calibrate_ground=False
    )
    # Ghost at k=2 world (14.0, 0.1) -> t=0 ref (11.0, 0.1) is cleared below 0.35 threshold
    ix_old = int((11.0 - cfg.x_min) / cfg.resolution)
    iy_old = int((0.1 - cfg.y_min) / cfg.resolution)
    assert bev_mov[0, ix_old, iy_old] < 0.35
    # Current k=3 obstacle at world (14.0, 3.6) -> t=0 ref (11.0, 3.6) stays above 0.35 threshold
    ix_cur = int((11.0 - cfg.x_min) / cfg.resolution)
    iy_cur = int((3.6 - cfg.y_min) / cfg.resolution)
    assert bev_mov[0, ix_cur - 1 : ix_cur + 2, iy_cur - 1 : iy_cur + 2].max() > 0.35

    # Case C: Blind-spot filling (box at world (5.0..6.2, -1.5..-0.5) visible at k=0..1, behind t=0 camera at x=6.6)
    near_side_box = (5.0, 6.2, -1.5, -0.5, 0.5, 2.0)
    blind_poses = np.array([[0, 0, 0], [1.5, 0, 0], [3.5, 0, 0], [5.0, 0, 0]], dtype=np.float32)
    frames_blind = [
        [_render_world_scene_depth(K, T_c2e, hw, blind_poses[k], [near_side_box])]
        for k in range(4)
    ]
    bev_blind, vis_blind, bev_t0_blind = fuse_multiframe_ego_bevs(
        frames_blind, [K], [T_c2e], [hw], blind_poses, cfg, decay=0.45, stride=1, calibrate_ground=False
    )
    # At t=0 (ego_x=5.0), box is at x_ref = 0.6 < camera x=1.6 -> invisible at t=0, visible at k=0..1!
    ix_b = int((0.6 - cfg.x_min) / cfg.resolution)
    iy_b = int((-1.0 - cfg.y_min) / cfg.resolution)
    assert bev_t0_blind[0, ix_b, iy_b] == 0.0
    assert bev_blind[0, ix_b - 1 : ix_b + 2, iy_b - 1 : iy_b + 2].max() > 0.6
    assert vis_blind[ix_b, iy_b] > 0.5


def test_multiframe_suppresses_weak_t0_jitter():
    # Synthetic check that a weak single-frame blip in k=3 (0.45) over 3 empty frames drops < 0.35
    # Test directly via verify math ratio w3 / sum(w) = 1.0 / 1.7436 = 0.5735 -> 0.50 * 0.5735 < 0.35.
    cfg = BEVConfig()
    hw, K, T_c2e = _synthetic_camera()
    poses = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.float32)
    empty_depth = _render_world_scene_depth(K, T_c2e, hw, poses[0], [])
    # Tiny sparse obstacle blip ONLY at t=0 frame affecting just 1-2 pixels at x=12, y=0 -> low soft count
    noisy_t0 = empty_depth.copy()
    noisy_t0[52, 80] = 7.4  # sparse 1-pixel outlier (~8m ahead, z ~ 0.6m)
    frames = [[empty_depth], [empty_depth], [empty_depth], [noisy_t0]]
    bev_mf, _, bev_t0 = fuse_multiframe_ego_bevs(
        frames, [K], [T_c2e], [hw], poses, cfg, decay=0.45, stride=1, calibrate_ground=False
    )
    # Any 1-pixel noise must decay to < 0.58 * single_frame in multi-frame fusion
    assert bev_mf[0].max() <= 0.60 * max(bev_t0[0].max(), 1e-6)


def test_verify_navsim_3d_cli_smoke(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    manifest = []
    override_poses = {"first_stage": {}, "second_stage": {}}
    rng = np.random.default_rng(7)
    for st, n_tok in (("first_stage", 2), ("second_stage", 2)):
        for j in range(n_tok):
            tok = f"{st}_{j}"
            base = np.stack(
                [
                    np.linspace(2.0, 16.0, 8, dtype=np.float32),
                    np.zeros(8, dtype=np.float32),
                    np.zeros(8, dtype=np.float32),
                ],
                axis=-1,
            )
            manifest.append(
                {
                    "token": tok,
                    "stage": st,
                    "cam_paths": {"cam_l0": ["a"] * 4, "cam_f0": ["b"] * 4, "cam_r0": ["c"] * 4},
                    "Ks": [np.eye(3, dtype=np.float32)] * 3,
                    "T_c2es": [np.eye(4, dtype=np.float32)] * 3,
                    "ego_kin": np.zeros((4, 5), dtype=np.float32),
                    "ego_poses": np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.float32),
                    "command": 0,
                    "ltf_poses": base,
                }
            )
            override_poses[st][tok] = base + rng.normal(0.0, 0.05, size=base.shape).astype(np.float32)

    manifest_p = tmp_path / "manifest.pt"
    torch.save(manifest, manifest_p)
    out_ltf = tmp_path / "out_ltf"
    cache_dir = tmp_path / "shared_cache"

    # Run default LTF mode with mock encoders
    res1 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "verify_navsim_3d.py"),
            "--config", str(repo_root / "configs" / "navsim_v2.yaml"),
            "--manifest", str(manifest_p),
            "--output-dir", str(out_ltf),
            "--bev-cache-dir", str(cache_dir),
            "--use-mock-encoders",
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Verify3D-MF Intervention Summary" in res1.stdout
    for v in (
        "ltf_base",
        "ltf_3d_single_nocalib",
        "ltf_3d_single_calib",
        "ltf_3d_multiframe",
        "ltf_3d_multiframe_smooth",
    ):
        p = out_ltf / f"poses_{v}.pkl"
        assert p.is_file()
        loaded = pickle.loads(p.read_bytes())
        assert set(loaded.keys()) == {"first_stage", "second_stage"}
        assert len(loaded["first_stage"]) == 2 and len(loaded["second_stage"]) == 2

    assert (cache_dir / "shard_000.pt").is_file()

    # Reuse the exact same BEV cache with external planner override (--base-poses-pkl)
    ext_pkl = tmp_path / "drivejepa_base.pkl"
    ext_pkl.write_bytes(pickle.dumps(override_poses))
    out_dj = tmp_path / "out_dj"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "verify_navsim_3d.py"),
            "--config", str(repo_root / "configs" / "navsim_v2.yaml"),
            "--manifest", str(manifest_p),
            "--output-dir", str(out_dj),
            "--bev-cache-dir", str(cache_dir),
            "--planner-name", "drivejepa",
            "--base-poses-pkl", str(ext_pkl),
            "--use-mock-encoders",
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dj_base_loaded = pickle.loads((out_dj / "poses_drivejepa_base.pkl").read_bytes())
    assert np.allclose(dj_base_loaded["first_stage"]["first_stage_0"], override_poses["first_stage"]["first_stage_0"])

    # Verify stale manifest without ego_poses is rejected loudly when mock encoders are off
    stale = [{k: v for k, v in it.items() if k != "ego_poses"} for it in manifest]
    stale_p = tmp_path / "stale_manifest.pt"
    torch.save(stale, stale_p)
    res_fail = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "verify_navsim_3d.py"),
            "--config", str(repo_root / "configs" / "navsim_v2.yaml"),
            "--manifest", str(stale_p),
            "--output-dir", str(tmp_path / "out_fail"),
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
    )
    assert res_fail.returncode != 0
    assert "missing 'ego_poses'" in res_fail.stderr
