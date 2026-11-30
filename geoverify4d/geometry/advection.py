"""4D velocity-advected BEV forecasting from ego-compensated multi-frame lifted geometry."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from geoverify4d.config import BEVConfig


def _grid_coords(bev_cfg: BEVConfig) -> Tuple[np.ndarray, np.ndarray]:
    xs = bev_cfg.x_min + (np.arange(bev_cfg.nx, dtype=np.float32) + 0.5) * bev_cfg.resolution
    ys = bev_cfg.y_min + (np.arange(bev_cfg.ny, dtype=np.float32) + 0.5) * bev_cfg.resolution
    return np.meshgrid(xs, ys, indexing="ij")


def warp_bev_rigid(
    bev_map: np.ndarray,
    dx: float,
    dy: float,
    d_theta: float,
    bev_cfg: BEVConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp a BEV grid from `ego(t_src)` into `ego(t_dst)`.

    `ego(t_dst)` moved by `(dx, dy)` and rotated by `d_theta` expressed in `ego(t_src)`.
    Returns `(warped_bev, valid_mask)` where `valid_mask` indicates cells within `src` bounds.
    """
    single_channel = bev_map.ndim == 2
    arr = bev_map[None, ...] if single_channel else bev_map
    c_num, nx, ny = arr.shape

    gx_dst, gy_dst = _grid_coords(bev_cfg)
    cos_t = float(np.cos(d_theta))
    sin_t = float(np.sin(d_theta))

    # p_src = R(d_theta) @ p_dst + [dx, dy]
    x_src = cos_t * gx_dst - sin_t * gy_dst + float(dx)
    y_src = sin_t * gx_dst + cos_t * gy_dst + float(dy)

    ix_src = (x_src - bev_cfg.x_min) / bev_cfg.resolution - 0.5
    iy_src = (y_src - bev_cfg.y_min) / bev_cfg.resolution - 0.5
    valid = (ix_src >= 0.0) & (ix_src <= nx - 1.0) & (iy_src >= 0.0) & (iy_src <= ny - 1.0)

    out = np.zeros_like(arr, dtype=np.float32)
    coords = np.stack([ix_src, iy_src], axis=0)
    for c in range(c_num):
        out[c] = ndimage.map_coordinates(arr[c].astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    out = np.clip(out, 0.0, 1.0)
    return (out[0] if single_channel else out), valid.astype(np.float32)


def _estimate_pairwise_motion(
    bev_prev: np.ndarray,
    bev_curr: np.ndarray,
    kin_prev: np.ndarray,
    kin_curr: np.ndarray,
    bev_cfg: BEVConfig,
    dt: float,
) -> Tuple[float, float, float]:
    """Estimate ego `(dx, dy, d_theta)` from `t_prev` to `t_curr` expressed in `ego(t_prev)`."""
    vx = 0.5 * (float(kin_prev[0]) + float(kin_curr[0]))
    vy = 0.5 * (float(kin_prev[1]) + float(kin_curr[1]))
    dx = vx * dt
    dy = vy * dt

    yaw_rate = 0.5 * (float(kin_prev[4]) + float(kin_curr[4]))
    if abs(yaw_rate) > 1e-4:
        return dx, dy, yaw_rate * dt

    # Bicycle-model bound: ego cannot yaw significantly when moving slowly or stopped
    disp = float(np.hypot(dx, dy))
    max_theta = min(0.18, 0.22 * disp)
    obs_prev, gnd_prev = bev_prev[0], bev_prev[1]
    obs_curr, gnd_curr = bev_curr[0], bev_curr[1]
    if max_theta < 0.015 or np.count_nonzero(obs_curr >= 0.35) < 8 or np.count_nonzero(obs_prev >= 0.35) < 8:
        return dx, dy, 0.0

    best_theta = 0.0
    best_score = -1.0
    for theta in np.linspace(-max_theta, max_theta, 15, dtype=np.float32):
        warped, valid = warp_bev_rigid(bev_prev, dx, dy, float(theta), bev_cfg)
        denom = float(valid.sum()) + 1e-4
        obs_align = float((warped[0] * obs_curr * valid).sum()) / denom
        gnd_align = float((warped[1] * gnd_curr * valid).sum()) / denom
        # Combined static road + obstacle alignment with mild straight-motion prior
        score = obs_align + 0.5 * gnd_align - 5e-4 * abs(float(theta))
        if score > best_score:
            best_score = score
            best_theta = float(theta)
    return dx, dy, best_theta


def compensate_history_bevs_to_t0(
    bev_history: np.ndarray,
    ego_kin: np.ndarray,
    bev_cfg: BEVConfig,
    dt: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Register chronological history BEVs `(K, 2, Nx, Ny)` into the fixed `ego(t=0)` frame.

    Returns `(registered_bevs (K, 2, Nx, Ny), valid_masks (K, Nx, Ny))`.
    """
    k_frames, _, nx, ny = bev_history.shape
    kin_tail = ego_kin[-k_frames:]
    reg = np.zeros_like(bev_history, dtype=np.float32)
    valids = np.zeros((k_frames, nx, ny), dtype=np.float32)

    reg[-1] = np.clip(bev_history[-1].astype(np.float32), 0.0, 1.0)
    valids[-1] = 1.0
    if k_frames == 1:
        return reg, valids

    # Compose cumulative rigid transforms backward from t=0 -> t_k
    # T_k_to_0 stores transform where p_src = R(theta_cum) @ p_0 + [dx_cum, dy_cum]
    dx_cum = 0.0
    dy_cum = 0.0
    th_cum = 0.0
    for k in range(k_frames - 2, -1, -1):
        dx_step, dy_step, th_step = _estimate_pairwise_motion(
            bev_history[k],
            bev_history[k + 1],
            kin_tail[k],
            kin_tail[k + 1],
            bev_cfg,
            dt=dt,
        )
        # Compose T_{k<-k+1} o T_{k+1<-0}: p_k = R(th_step) @ (R(th_cum) @ p_0 + t_cum) + t_step
        c = float(np.cos(th_step))
        s = float(np.sin(th_step))
        new_dx = c * dx_cum - s * dy_cum + dx_step
        new_dy = s * dx_cum + c * dy_cum + dy_step
        th_cum = th_cum + th_step
        dx_cum, dy_cum = new_dx, new_dy

        reg[k], valids[k] = warp_bev_rigid(bev_history[k], dx_cum, dy_cum, th_cum, bev_cfg)
    return reg, valids


def _match_component_displacement(
    obs_t0: np.ndarray,
    obs_prev: np.ndarray,
    valid_prev: np.ndarray,
    obs_prev2: Optional[np.ndarray],
    valid_prev2: Optional[np.ndarray],
    comp_mask: np.ndarray,
    bev_cfg: BEVConfig,
    max_lat_cells: int = 3,
    dt: float = 0.5,
) -> Optional[Tuple[int, int]]:
    """Find grid displacement `(ds_x, ds_y)` from `t=-1` to `t=0` for one obstacle cluster.

    Returns `None` if the cluster is stationary or matches ambiguously.
    """
    ixs, iys = np.where(comp_mask)
    nx, ny = obs_t0.shape
    area = len(ixs)

    # Require component location to be mostly inside t=-1's FOV/bounds
    if float(valid_prev[ixs, iys].mean()) < 0.65:
        return None

    vals = obs_t0[ixs, iys]
    mass_sum = float(vals.sum()) + 1e-4

    # Search plausible vehicle motion per dt=0.5s: vx in [-12, +18] m/s, vy bounded by max_lat_cells
    max_neg_x = -int(round(12.0 * dt / bev_cfg.resolution))
    max_pos_x = int(round(18.0 * dt / bev_cfg.resolution))

    zero_overlap = float(np.minimum(vals, obs_prev[ixs, iys]).sum()) / mass_sum
    if zero_overlap >= 0.52:
        return None

    best_score = -1.0
    best_shift = (0, 0)
    min_cell_disp = max(2, int(round(2.0 * dt / bev_cfg.resolution)))  # >= 2.0 m/s

    for sx in range(max_neg_x, max_pos_x + 1):
        for sy in range(-max_lat_cells, max_lat_cells + 1):
            if math_hypot(sx, sy) < min_cell_disp:
                continue
            rx = ixs - sx
            ry = iys - sy
            inb = (rx >= 0) & (rx < nx) & (ry >= 0) & (ry < ny)
            if np.count_nonzero(inb) < max(3, int(0.65 * area)):
                continue
            if float(valid_prev[rx[inb], ry[inb]].mean()) < 0.65:
                continue
            ref_vals = obs_prev[rx[inb], ry[inb]]
            inter = float(np.minimum(vals[inb], ref_vals).sum())
            score = inter / (max(mass_sum, float(ref_vals.sum())) + 1e-4)
            if score > best_score:
                best_score = score
                best_shift = (sx, sy)

    if best_score < 0.42 or (best_score - zero_overlap) < 0.18:
        return None

    # 3-frame consistency check at t=-2 when visible; demand higher 2-frame confidence otherwise
    sx, sy = best_shift
    if obs_prev2 is not None and valid_prev2 is not None:
        rx2 = ixs - 2 * sx
        ry2 = iys - 2 * sy
        inb2 = (rx2 >= 0) & (rx2 < nx) & (ry2 >= 0) & (ry2 < ny)
        if np.count_nonzero(inb2) >= max(3, int(0.55 * area)) and float(valid_prev2[rx2[inb2], ry2[inb2]].mean()) >= 0.60:
            inter2 = float(np.minimum(vals[inb2], obs2_slice := obs_prev2[rx2[inb2], ry2[inb2]]).sum()) / mass_sum
            del obs2_slice
            if inter2 < 0.25:
                return None
        elif best_score < 0.55:
            return None
    elif best_score < 0.55:
        return None

    return best_shift


def math_hypot(a: int, b: int) -> float:
    return float(np.hypot(a, b))


def advect_4d_bev_from_history(
    bev_history: np.ndarray,
    ego_kin: np.ndarray,
    bev_cfg: BEVConfig,
    horizon: int = 8,
    dt: float = 0.5,
    tau_cap: float = 1.25,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Predict sharp future 4D BEV `(H, 2, Nx, Ny)` via ego-compensated cluster velocity advection.

    Static obstacles and drivable ground stay crisp (zero decoder blur); confirmed road-supported
    moving vehicles are advected forward over a bounded horizon (`tau_cap`) to eliminate
    car-following false alarms while staying conservative if a lead vehicle brakes.
    """
    reg_bevs, valid_masks = compensate_history_bevs_to_t0(bev_history, ego_kin, bev_cfg, dt=dt)
    obs_t0 = reg_bevs[-1, 0]
    gnd_t0 = reg_bevs[-1, 1]
    nx, ny = obs_t0.shape

    obs_prev = reg_bevs[-2, 0] if reg_bevs.shape[0] >= 2 else None
    valid_prev = valid_masks[-2] if reg_bevs.shape[0] >= 2 else None
    obs_prev2 = reg_bevs[-3, 0] if reg_bevs.shape[0] >= 3 else None
    valid_prev2 = valid_masks[-3] if reg_bevs.shape[0] >= 3 else None

    labeled, num_comp = ndimage.label(obs_t0 >= 0.35, structure=np.ones((3, 3), dtype=np.int32))
    static_obs = obs_t0.copy()
    dynamic_tracks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []

    if obs_prev is not None and valid_prev is not None and num_comp > 0:
        dil_struct = np.ones((5, 5), dtype=bool)
        for cid in range(1, num_comp + 1):
            comp_mask = labeled == cid
            area = int(np.count_nonzero(comp_mask))
            if area < 12 or area > 150:
                continue
            ixs, iys = np.where(comp_mask)
            cx = bev_cfg.x_min + (float(ixs.mean()) + 0.5) * bev_cfg.resolution
            cy = bev_cfg.y_min + (float(iys.mean()) + 0.5) * bev_cfg.resolution
            # Skip ego hood / L0-R0 camera frustum splice artifacts (x < 4.5m) & far woods
            if cx < 4.5 or abs(cy) > 10.0:
                continue
            road_support = float(gnd_t0[ndimage.binary_dilation(comp_mask, structure=dil_struct)].max())
            if road_support < 0.25:
                continue

            max_lat = 6 if (area >= 22 and road_support >= 0.35) else 3
            shift = _match_component_displacement(
                obs_t0=obs_t0,
                obs_prev=obs_prev,
                valid_prev=valid_prev,
                obs_prev2=obs_prev2,
                valid_prev2=valid_prev2,
                comp_mask=comp_mask,
                bev_cfg=bev_cfg,
                max_lat_cells=max_lat,
                dt=dt,
            )
            if shift is None:
                continue
            sx, sy = shift
            vx = sx * bev_cfg.resolution / dt
            vy = sy * bev_cfg.resolution / dt
            vals = obs_t0[ixs, iys]
            static_obs[ixs, iys] = 0.0
            dynamic_tracks.append((ixs, iys, vals, vx, vy))

    out = np.zeros((horizon, 2, nx, ny), dtype=np.float32)
    for h in range(horizon):
        tau_eff = min(float(h + 1) * dt, tau_cap)
        obs_h = static_obs.copy()
        for ixs, iys, vals, vx, vy in dynamic_tracks:
            dx_cells = int(round(vx * tau_eff / bev_cfg.resolution))
            dy_cells = int(round(vy * tau_eff / bev_cfg.resolution))
            nx_i = ixs + dx_cells
            ny_i = iys + dy_cells
            inb = (nx_i >= 0) & (nx_i < nx) & (ny_i >= 0) & (ny_i < ny)
            if np.any(inb):
                np.maximum.at(obs_h, (nx_i[inb], ny_i[inb]), vals[inb])
        out[h, 0] = np.clip(obs_h, 0.0, 1.0)
        out[h, 1] = gnd_t0

    info = {
        "num_components": int(num_comp),
        "num_dynamic": len(dynamic_tracks),
        "velocities_mps": [(round(t[3], 2), round(t[4], 2)) for t in dynamic_tracks],
    }
    return out, info
