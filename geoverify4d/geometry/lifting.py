"""3D/4D geometric lifting, camera-height scale calibration, visibility masking, and SAT OBB checks."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

from geoverify4d.config import BEVConfig


def calibrate_depth_from_ground_plane(
    depth_map: np.ndarray,
    K: np.ndarray,
    T_cam_to_ego: np.ndarray,
    min_scale: float = 0.6,
    max_scale: float = 1.5,
) -> Tuple[np.ndarray, float]:
    """Calibrate monocular metric depth scale using camera mounting height above the z=0 road plane.

    Samples rays in the lower-center road trapezoid (v in [0.65H, 0.92H], u in [0.25W, 0.75W]),
    intersects downward-pointing rays with the ego ground plane z=0 to obtain d_geom = -t_z / r_ego_z,
    and rescales raw depth by the robust median ratio d_geom / depth_raw.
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

    d_raw = depth_map[v_flat.astype(np.int64), u_flat.astype(np.int64)].astype(np.float32)

    valid = (r_z < -0.06) & (d_raw > 0.5) & np.isfinite(d_raw)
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


def ego_footprint_sample_points(
    trajectories: torch.Tensor,
    ego_length: float = 4.5,
    ego_width: float = 2.0,
    safety_margin: float = 0.35,
    n_l: int = 5,
    n_w: int = 3,
) -> torch.Tensor:
    """Return differentiable world-frame (x, y) sample points covering the ego bounding box.

    Args:
        trajectories: (..., H, 3) with [x, y, heading_rad]
    Returns:
        sample_points: (..., H, n_l * n_w, 2)
    """
    device = trajectories.device
    dtype = trajectories.dtype

    half_l = 0.5 * ego_length + safety_margin
    half_w = 0.5 * ego_width + safety_margin

    ls = torch.linspace(-half_l, half_l, n_l, device=device, dtype=dtype)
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
