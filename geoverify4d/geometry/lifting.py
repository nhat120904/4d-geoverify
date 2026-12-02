"""3D/4D geometric lifting, camera-height scale calibration, visibility masking, and SAT OBB checks."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

from geoverify4d.config import BEVConfig
from geoverify4d.encoders.backbones import (
    SEM_DRIVABLE_ROAD,
    SEM_DYNAMIC_AGENT,
    SEM_IGNORE,
    SEM_LANE_MARKING,
    SEM_OFFROAD_CURB,
    SEM_STATIC_OBSTACLE,
)


def calibrate_depth_from_ground_plane(
    depth_map: np.ndarray,
    K: np.ndarray,
    T_cam_to_ego: np.ndarray,
    min_scale: float = 0.6,
    max_scale: float = 1.5,
    road_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Calibrate monocular metric depth scale using camera mounting height above the z=0 road plane.

    Samples rays in the lower-center road trapezoid (v in [0.70H, 0.90H], u in [0.30W, 0.70W]),
    optionally restricted to road_mask pixels, intersects downward-pointing rays with z=0 to obtain
    d_geom = -t_z / r_ego_z, and rescales raw depth by the robust median ratio d_geom / depth_raw.
    """
    H, W = depth_map.shape
    v0, v1 = int(0.70 * H), int(0.90 * H)
    u0, u1 = int(0.30 * W), int(0.70 * W)

    vs = np.arange(v0, max(v0 + 1, v1), 2, dtype=np.float32)
    us = np.arange(u0, max(u0 + 1, u1), 2, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    u_flat = uu.reshape(-1)
    v_flat = vv.reshape(-1)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    x_cam = (u_flat - cx) / max(fx, 1e-6)
    y_cam = (v_flat - cy) / max(fy, 1e-6)
    rays_cam = np.stack([x_cam, y_cam, np.ones_like(x_cam)], axis=1)  # (N, 3)

    R = T_cam_to_ego[:3, :3].astype(np.float32)
    t_z = float(T_cam_to_ego[2, 3])
    rays_ego = rays_cam @ R.T
    r_z = rays_ego[:, 2]

    ui = u_flat.astype(np.int64)
    vi = v_flat.astype(np.int64)
    d_raw = depth_map[vi, ui].astype(np.float32)

    valid = (r_z < -0.06) & (d_raw > 0.5) & np.isfinite(d_raw)
    if road_mask is not None:
        road_valid = valid & road_mask[vi, ui].astype(bool)
        if np.any(road_valid):
            d_geom_test = -t_z / r_z[road_valid]
            if np.sum((d_geom_test >= 3.0) & (d_geom_test <= 25.0)) >= 16:
                valid = road_valid

    if not np.any(valid):
        return depth_map.astype(np.float32, copy=True), 1.0

    d_geom = -t_z / r_z[valid]
    d_raw_v = d_raw[valid]
    geom_ok = (d_geom >= 3.0) & (d_geom <= 25.0)
    if np.sum(geom_ok) < 16:
        return depth_map.astype(np.float32, copy=True), 1.0

    ratios = d_geom[geom_ok] / d_raw_v[geom_ok]
    scale = float(np.clip(np.median(ratios), min_scale, max_scale))
    return (depth_map * scale).astype(np.float32), scale


def lift_multiview_depth_to_ego_points(
    depth_maps: Sequence[np.ndarray],
    Ks: Sequence[np.ndarray],
    T_cam_to_egos: Sequence[np.ndarray],
    min_depth: float = 1.5,
    max_depth: float = 35.0,
    stride: int = 2,
    calibrate_ground: bool = True,
) -> Tuple[np.ndarray, list[float]]:
    """Back-project multi-view depth maps into a unified ego-frame 3D point cloud."""
    all_pts = []
    scales: list[float] = []

    shared_scale: Optional[float] = None
    if calibrate_ground and len(depth_maps) >= 2:
        center_idx = len(depth_maps) // 2
        _, shared_scale = calibrate_depth_from_ground_plane(
            depth_maps[center_idx], Ks[center_idx], T_cam_to_egos[center_idx], min_scale=0.65, max_scale=1.35
        )

    for depth_raw, K, T_c2e in zip(depth_maps, Ks, T_cam_to_egos):
        if calibrate_ground:
            if shared_scale is not None:
                sc = shared_scale
                depth = (depth_raw * sc).astype(np.float32)
            else:
                depth, sc = calibrate_depth_from_ground_plane(depth_raw, K, T_c2e, min_scale=0.65, max_scale=1.35)
        else:
            depth = depth_raw.astype(np.float32, copy=False)
            sc = 1.0
        scales.append(sc)

        H, W = depth.shape
        vs = np.arange(0, H, stride, dtype=np.float32)
        us = np.arange(0, W, stride, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        d_sub = depth[::stride, ::stride]

        mask = (d_sub >= min_depth) & (d_sub <= max_depth) & np.isfinite(d_sub)
        if not np.any(mask):
            continue

        z = d_sub[mask]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        x = (uu[mask] - cx) * z / max(fx, 1e-6)
        y = (vv[mask] - cy) * z / max(fy, 1e-6)

        pts_cam = np.stack([x, y, z], axis=1)
        R = T_c2e[:3, :3].astype(np.float32)
        t = T_c2e[:3, 3].astype(np.float32)
        pts_ego = pts_cam @ R.T + t[None, :]
        all_pts.append(pts_ego)

    if not all_pts:
        return np.zeros((0, 3), dtype=np.float32), scales
    return np.concatenate(all_pts, axis=0), scales


def splat_points_to_height_stratified_bev(
    points_ego: np.ndarray,
    bev_cfg: BEVConfig,
    T_src_to_ref: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Splat 3D points into a height-stratified 2-channel BEV grid.

    Channel 0 (Obstacle): z in [obs_z_min, obs_z_max]
    Channel 1 (Ground):   z in [ground_z_min, ground_z_max]
    Returns (soft_bev (2, Nx, Ny), counts (2, Nx, Ny)).
    """
    nx, ny = bev_cfg.nx, bev_cfg.ny
    counts = np.zeros((2, nx, ny), dtype=np.float32)

    if points_ego.shape[0] == 0:
        return np.zeros((2, nx, ny), dtype=np.float32), counts

    pts = points_ego.astype(np.float32, copy=False)
    if T_src_to_ref is not None:
        R = T_src_to_ref[:3, :3].astype(np.float32)
        t = T_src_to_ref[:3, 3].astype(np.float32)
        pts = pts @ R.T + t[None, :]

    ix = np.floor((pts[:, 0] - bev_cfg.x_min) / bev_cfg.resolution).astype(np.int64)
    iy = np.floor((pts[:, 1] - bev_cfg.y_min) / bev_cfg.resolution).astype(np.int64)
    in_bounds = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)

    if not np.any(in_bounds):
        return np.zeros((2, nx, ny), dtype=np.float32), counts

    ix = ix[in_bounds]
    iy = iy[in_bounds]
    z = pts[in_bounds, 2]

    obs_mask = (z >= bev_cfg.obs_z_min) & (z <= bev_cfg.obs_z_max)
    if np.any(obs_mask):
        np.add.at(counts[0], (ix[obs_mask], iy[obs_mask]), 1.0)

    gnd_mask = (z >= bev_cfg.ground_z_min) & (z <= bev_cfg.ground_z_max)
    if np.any(gnd_mask):
        np.add.at(counts[1], (ix[gnd_mask], iy[gnd_mask]), 1.0)

    soft_bev = np.zeros_like(counts)
    soft_bev[0] = 1.0 - np.exp(-counts[0] / 4.5)
    soft_bev[1] = 1.0 - np.exp(-counts[1] / 2.5)
    return soft_bev.astype(np.float32), counts


def splat_semantic_multiview_to_bev(
    depth_maps: Sequence[np.ndarray],
    sem_group_maps: Sequence[np.ndarray],
    Ks: Sequence[np.ndarray],
    T_cam_to_egos: Sequence[np.ndarray],
    bev_cfg: BEVConfig,
    stride: int = 2,
    calibrate_ground: bool = True,
) -> Tuple[np.ndarray, list[float]]:
    """Back-project multi-view depth + semantic group maps into a 5-channel ego BEV grid.

    Channels: [P_road, P_offroad, P_lane, P_obs, P_vis] in [0, 1].
    """
    nx, ny = bev_cfg.nx, bev_cfg.ny
    scales: list[float] = []
    if len(depth_maps) == 0:
        return np.zeros((5, nx, ny), dtype=np.float32), scales

    shared_scale: Optional[float] = None
    if calibrate_ground and len(depth_maps) >= 2:
        center_idx = len(depth_maps) // 2
        c_sem = sem_group_maps[center_idx]
        c_road = (c_sem == SEM_DRIVABLE_ROAD) | (c_sem == SEM_LANE_MARKING)
        _, shared_scale = calibrate_depth_from_ground_plane(
            depth_maps[center_idx],
            Ks[center_idx],
            T_cam_to_egos[center_idx],
            min_scale=0.65,
            max_scale=1.35,
            road_mask=c_road,
        )

    counts = np.zeros((4, nx, ny), dtype=np.float32)  # [c_road, c_offroad, c_lane, c_obs]
    for depth_raw, sem_map, K, T_c2e in zip(depth_maps, sem_group_maps, Ks, T_cam_to_egos):
        if calibrate_ground:
            if shared_scale is not None:
                sc = shared_scale
                depth = (depth_raw * sc).astype(np.float32)
            else:
                r_mask = (sem_map == SEM_DRIVABLE_ROAD) | (sem_map == SEM_LANE_MARKING)
                depth, sc = calibrate_depth_from_ground_plane(
                    depth_raw, K, T_c2e, min_scale=0.65, max_scale=1.35, road_mask=r_mask
                )
        else:
            depth = depth_raw.astype(np.float32, copy=False)
            sc = 1.0
        scales.append(sc)

        H, W = depth.shape
        vs = np.arange(0, H, stride, dtype=np.float32)
        us = np.arange(0, W, stride, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        d_sub = depth[::stride, ::stride]
        s_sub = sem_map[::stride, ::stride]

        mask = (d_sub >= bev_cfg.min_depth) & (d_sub <= bev_cfg.max_depth) & np.isfinite(d_sub)
        if not np.any(mask):
            continue

        z = d_sub[mask]
        sem = s_sub[mask]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        x = (uu[mask] - cx) * z / max(fx, 1e-6)
        y = (vv[mask] - cy) * z / max(fy, 1e-6)

        pts_cam = np.stack([x, y, z], axis=1)
        R = T_c2e[:3, :3].astype(np.float32)
        t = T_c2e[:3, 3].astype(np.float32)
        pts_ego = pts_cam @ R.T + t[None, :]

        ix = np.floor((pts_ego[:, 0] - bev_cfg.x_min) / bev_cfg.resolution).astype(np.int64)
        iy = np.floor((pts_ego[:, 1] - bev_cfg.y_min) / bev_cfg.resolution).astype(np.int64)
        in_bounds = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        if not np.any(in_bounds):
            continue

        ix = ix[in_bounds]
        iy = iy[in_bounds]
        pz = pts_ego[in_bounds, 2]
        psem = sem[in_bounds]

        flat_road = (pz >= bev_cfg.ground_z_min) & (pz <= bev_cfg.ground_z_max + 0.25)
        road_m = ((psem == SEM_DRIVABLE_ROAD) | (psem == SEM_LANE_MARKING)) & flat_road
        offroad_m = (psem == SEM_OFFROAD_CURB) & (pz >= bev_cfg.ground_z_min) & (pz <= bev_cfg.obs_z_max)
        lane_m = (psem == SEM_LANE_MARKING) & flat_road
        obs_m = (
            (psem == SEM_DYNAMIC_AGENT)
            | (psem == SEM_STATIC_OBSTACLE)
            | ((pz >= bev_cfg.obs_z_min) & (pz <= bev_cfg.obs_z_max) & (psem != SEM_IGNORE))
        )

        for ch_idx, m in enumerate((road_m, offroad_m, lane_m, obs_m)):
            if np.any(m):
                np.add.at(counts[ch_idx], (ix[m], iy[m]), 1.0)

    c_road, c_offroad, c_lane, c_obs = counts[0], counts[1], counts[2], counts[3]
    c_surf = c_road + c_offroad
    vis_surf = 1.0 - np.exp(-c_surf / 2.5)

    sem_bev = np.zeros((5, nx, ny), dtype=np.float32)
    sem_bev[0] = vis_surf * (c_road / np.maximum(c_surf, 1e-4))
    sem_bev[1] = vis_surf * (c_offroad / np.maximum(c_surf, 1e-4))
    sem_bev[2] = 1.0 - np.exp(-c_lane / 1.5)
    sem_bev[3] = 1.0 - np.exp(-c_obs / 3.5)
    sem_bev[4] = vis_surf
    return sem_bev.astype(np.float32), scales


def compute_multiview_visibility_mask(
    bev_cfg: BEVConfig,
    Ks: Sequence[np.ndarray],
    T_cam_to_egos: Sequence[np.ndarray],
    img_hws: Sequence[Tuple[int, int]],
    T_cam_ego_to_ref: Optional[np.ndarray] = None,
    obs_bev_ref: Optional[np.ndarray] = None,
    occlusion_margin_m: float = 1.5,
) -> np.ndarray:
    """Compute a 2D BEV visibility mask in the reference ego frame (t=0).

    Projects every reference BEV cell center into each camera at time t+tau,
    then performs radial occlusion culling in the camera's ego frame so cells
    strictly behind high-confidence obstacle hits are masked out (0).
    """
    nx, ny = bev_cfg.nx, bev_cfg.ny
    xs = bev_cfg.x_min + (np.arange(nx, dtype=np.float32) + 0.5) * bev_cfg.resolution
    ys = bev_cfg.y_min + (np.arange(ny, dtype=np.float32) + 0.5) * bev_cfg.resolution
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = np.full_like(gx, 0.5)
    pts_ref = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)  # (Nx*Ny, 3)

    if T_cam_ego_to_ref is not None:
        T_ref_to_cam_ego = np.linalg.inv(T_cam_ego_to_ref).astype(np.float32)
        pts_cam_ego = pts_ref @ T_ref_to_cam_ego[:3, :3].T + T_ref_to_cam_ego[:3, 3][None, :]
    else:
        pts_cam_ego = pts_ref

    in_fov = np.zeros(pts_ref.shape[0], dtype=bool)
    for K, T_c2e, (img_h, img_w) in zip(Ks, T_cam_to_egos, img_hws):
        T_e2c = np.linalg.inv(T_c2e).astype(np.float32)
        pts_cam = pts_cam_ego @ T_e2c[:3, :3].T + T_e2c[:3, 3][None, :]
        zc = pts_cam[:, 2]
        valid_z = (zc >= bev_cfg.min_depth) & (zc <= bev_cfg.max_depth)
        if not np.any(valid_z):
            continue

        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        u = pts_cam[:, 0] * fx / np.maximum(zc, 1e-4) + cx
        v = pts_cam[:, 1] * fy / np.maximum(zc, 1e-4) + cy
        cam_vis = valid_z & (u >= 0.0) & (u < img_w) & (v >= 0.0) & (v < img_h)
        in_fov |= cam_vis

    vis = in_fov.reshape(nx, ny).astype(np.float32)

    if obs_bev_ref is not None and np.any(obs_bev_ref >= 0.35):
        pts_ego_2d = pts_cam_ego[:, :2].reshape(nx, ny, 2)
        r = np.linalg.norm(pts_ego_2d, axis=-1)
        theta = np.arctan2(pts_ego_2d[..., 1], pts_ego_2d[..., 0])
        num_bins = 180
        bin_idx = np.clip(
            ((theta + np.pi) / (2.0 * np.pi) * num_bins).astype(np.int64),
            0,
            num_bins - 1,
        )
        obs_hit = (obs_bev_ref >= 0.35) & (vis > 0.5)
        if np.any(obs_hit):
            min_hit_r = np.full(num_bins, np.inf, dtype=np.float32)
            np.minimum.at(min_hit_r, bin_idx[obs_hit], r[obs_hit])
            # 1-bin angular neighborhood prevents sub-cell ray leaks through thin obstacle walls
            min_hit_r = np.minimum(min_hit_r, np.minimum(np.roll(min_hit_r, 1), np.roll(min_hit_r, -1)))
            occluded = (vis > 0.5) & (r > min_hit_r[bin_idx] + occlusion_margin_m)
            vis[occluded] = 0.0

    return vis


def se2_pose_to_matrix(pose_xyh: Sequence[float]) -> np.ndarray:
    """Convert an SE(2) pose [x, y, heading_rad] into a 4x4 float32 rigid transform matrix."""
    x, y, yaw = float(pose_xyh[0]), float(pose_xyh[1]), float(pose_xyh[2])
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    T = np.eye(4, dtype=np.float32)
    T[0, 0], T[0, 1], T[0, 3] = c, -s, x
    T[1, 0], T[1, 1], T[1, 3] = s, c, y
    return T


def relative_se2_transforms_to_last(ego_poses: np.ndarray) -> list[np.ndarray]:
    """Compute rigid transforms mapping each frame's ego coordinates into the last frame (t=0).

    Invariant to any global SE(2) offset or rotation applied uniformly to `ego_poses`.
    """
    poses = np.asarray(ego_poses, dtype=np.float32)
    if poses.ndim != 2 or poses.shape[0] < 1 or poses.shape[1] < 3:
        raise ValueError(f"Expected ego_poses of shape (T, >=3), got {poses.shape}")
    T_ref_inv = np.linalg.inv(se2_pose_to_matrix(poses[-1])).astype(np.float32)
    transforms: list[np.ndarray] = []
    for idx in range(len(poses)):
        if idx == len(poses) - 1:
            transforms.append(np.eye(4, dtype=np.float32))
        else:
            transforms.append((T_ref_inv @ se2_pose_to_matrix(poses[idx])).astype(np.float32))
    return transforms


def fuse_multiframe_ego_bevs(
    depth_frames: Sequence[Sequence[np.ndarray]],
    Ks: Sequence[np.ndarray],
    T_c2es: Sequence[np.ndarray],
    img_hws: Sequence[Tuple[int, int]],
    ego_poses: np.ndarray,
    bev_cfg: BEVConfig,
    decay: float = 0.45,
    stride: int = 3,
    calibrate_ground: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse chronological multi-frame calibrated 3D depth BEVs into the current (t=0) ego frame.

    Each frame k is lifted into its own ego frame, splatted directly into t=0 BEV coordinates
    via exact SE(2) rigid alignment (no bilinear grid blur), and combined using visibility-weighted
    recency averaging so static structures denoise, moving ghosts clear, and blind spots fill.

    Returns:
        bev_fused: (2, Nx, Ny) fused [obs, gnd] probabilities in [0, 1].
        vis_union: (Nx, Ny) union of multi-frame BEV visibility masks in [0, 1].
        bev_t0:    (2, Nx, Ny) single-frame calibrated BEV at t=0.
    """
    n_frames = len(depth_frames)
    if n_frames < 1:
        raise ValueError("depth_frames must contain at least 1 chronological frame")
    poses_arr = np.asarray(ego_poses, dtype=np.float32)
    if len(poses_arr) != n_frames:
        raise ValueError(
            f"Length mismatch: len(ego_poses)={len(poses_arr)} != len(depth_frames)={n_frames}"
        )

    transforms = relative_se2_transforms_to_last(poses_arr)
    nx, ny = bev_cfg.nx, bev_cfg.ny
    num = np.zeros((2, nx, ny), dtype=np.float32)
    den = np.zeros((nx, ny), dtype=np.float32)
    vis_union = np.zeros((nx, ny), dtype=np.float32)
    vis_t0 = np.zeros((nx, ny), dtype=np.float32)
    bev_t0 = np.zeros((2, nx, ny), dtype=np.float32)

    for k in range(n_frames):
        w_k = float(decay) ** (n_frames - 1 - k)
        T_k = transforms[k]
        pts_k, _ = lift_multiview_depth_to_ego_points(
            depth_frames[k],
            Ks,
            T_c2es,
            min_depth=bev_cfg.min_depth,
            max_depth=bev_cfg.max_depth,
            stride=stride,
            calibrate_ground=calibrate_ground,
        )
        bev_k, _ = splat_points_to_height_stratified_bev(pts_k, bev_cfg, T_src_to_ref=T_k)
        vis_k = compute_multiview_visibility_mask(
            bev_cfg,
            Ks,
            T_c2es,
            img_hws,
            T_cam_ego_to_ref=None if k == n_frames - 1 else T_k,
            obs_bev_ref=bev_k[0],
        )
        num += (w_k * vis_k)[None, :, :] * bev_k
        den += w_k * vis_k
        vis_union = np.maximum(vis_union, vis_k)
        if k == n_frames - 1:
            bev_t0 = bev_k
            vis_t0 = vis_k

    bev_hist_avg = np.where(den[None, :, :] > 1e-6, num / np.maximum(den[None, :, :], 1e-6), 0.0)
    # Safety invariant: preserve unattenuated t=0 obstacles everywhere t=0 is visible;
    # only fill t=0 blind spots/occlusions from historical frames.
    obs_fused = np.where(vis_t0 >= 0.5, bev_t0[0], bev_hist_avg[0])
    gnd_fused = bev_hist_avg[1]
    bev_fused = np.stack([obs_fused, gnd_fused], axis=0)
    return bev_fused.astype(np.float32), vis_union.astype(np.float32), bev_t0.astype(np.float32)


def ego_footprint_sample_points(
    trajectories: torch.Tensor,
    ego_length: float = 4.5,
    ego_width: float = 2.0,
    safety_margin: float = 0.35,
    n_l: int = 5,
    n_w: int = 3,
    center_offset_x: float = 0.0,
) -> torch.Tensor:
    """Return differentiable world-frame (x, y) sample points covering the ego bounding box.

    Args:
        trajectories: (..., H, 3) with [x, y, heading_rad]
        center_offset_x: longitudinal offset from trajectory origin (rear axle) to box center (m).
    Returns:
        sample_points: (..., H, n_l * n_w, 2)
    """
    device = trajectories.device
    dtype = trajectories.dtype

    half_l = 0.5 * ego_length + safety_margin
    half_w = 0.5 * ego_width + safety_margin

    ls = torch.linspace(-half_l + center_offset_x, half_l + center_offset_x, n_l, device=device, dtype=dtype)
    ws = torch.linspace(-half_w, half_w, n_w, device=device, dtype=dtype)
    gl, gw = torch.meshgrid(ls, ws, indexing="ij")
    local_pts = torch.stack([gl.reshape(-1), gw.reshape(-1)], dim=-1)  # (K, 2)

    cx = trajectories[..., 0:1]  # (..., H, 1)
    cy = trajectories[..., 1:2]
    yaw = trajectories[..., 2:3]
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)

    lx = local_pts[:, 0].view(*([1] * (trajectories.ndim - 1)), -1)
    ly = local_pts[:, 1].view(*([1] * (trajectories.ndim - 1)), -1)

    wx = cx + lx * cos_y - ly * sin_y
    wy = cy + lx * sin_y + ly * cos_y
    return torch.stack([wx, wy], dim=-1)


def _rect_corners(cx: float, cy: float, yaw: float, length: float, width: float) -> np.ndarray:
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return local @ rot.T + np.array([cx, cy], dtype=np.float32)


def _sat_intersect(c1: np.ndarray, c2: np.ndarray) -> bool:
    for poly in (c1, c2):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=np.float32)
            norm = np.linalg.norm(axis)
            if norm < 1e-8:
                continue
            axis /= norm
            p1 = c1 @ axis
            p2 = c2 @ axis
            if p1.max() < p2.min() or p2.max() < p1.min():
                return False
    return True


def check_obb_collision_sat(
    ego_traj: np.ndarray,
    gt_boxes_per_step: Sequence[Iterable[Sequence[float]]],
    ego_length: float = 4.5,
    ego_width: float = 2.0,
) -> np.ndarray:
    """Exact 2D Separating Axis Theorem (SAT) oriented-bounding-box collision check.

    Args:
        ego_traj: (H, 3) array [x, y, yaw] in reference ego frame.
        gt_boxes_per_step: length-H sequence where each element is an iterable of
            [cx, cy, yaw, length, width] obstacle boxes at that future step.
    Returns:
        collided: boolean array of shape (H,)
    """
    H = ego_traj.shape[0]
    collided = np.zeros(H, dtype=bool)
    for t in range(H):
        ex, ey, eyaw = float(ego_traj[t, 0]), float(ego_traj[t, 1]), float(ego_traj[t, 2])
        ego_c = _rect_corners(ex, ey, eyaw, ego_length, ego_width)
        for box in gt_boxes_per_step[t]:
            bx, by, byaw, bl, bw = map(float, box[:5])
            # Fast bounding-radius reject
            max_r = 0.5 * (np.hypot(ego_length, ego_width) + np.hypot(bl, bw))
            if np.hypot(ex - bx, ey - by) > max_r:
                continue
            obs_c = _rect_corners(bx, by, byaw, bl, bw)
            if _sat_intersect(ego_c, obs_c):
                collided[t] = True
                break
    return collided
