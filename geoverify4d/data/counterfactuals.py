"""Self-supervised counterfactual hard-negative trajectory generator (zero simulator labels)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from geoverify4d.config import BEVConfig
from geoverify4d.geometry.lifting import ego_footprint_sample_points


def _recompute_headings(xy: torch.Tensor, fallback_yaw: torch.Tensor) -> torch.Tensor:
    """Recompute smooth heading angles from (x, y) waypoints."""
    B, K, H, _ = xy.shape
    diffs = torch.zeros_like(xy)
    if H > 1:
        diffs[:, :, 0] = xy[:, :, 1] - xy[:, :, 0]
        diffs[:, :, 1:] = xy[:, :, 1:] - xy[:, :, :-1]
    else:
        diffs[:, :, 0] = xy[:, :, 0]
    speed = torch.norm(diffs, dim=-1)
    yaw = torch.atan2(diffs[..., 1], diffs[..., 0].clamp(min=1e-4))
    yaw = torch.where(speed > 0.15, yaw, fallback_yaw)
    return torch.cat([xy, yaw.unsqueeze(-1)], dim=-1)


def _measure_geometric_severity(
    trajs: torch.Tensor,
    bev_future: torch.Tensor,
    vis_future: torch.Tensor,
    bev_cfg: BEVConfig,
) -> torch.Tensor:
    """Estimate geometric violation severity [0, +inf) on GT self-supervised 4D BEV."""
    B, K, H, _ = trajs.shape
    pts = ego_footprint_sample_points(
        trajs,
        ego_length=bev_cfg.ego_length,
        ego_width=bev_cfg.ego_width,
        safety_margin=bev_cfg.safety_margin,
    )  # (B, K, H, P, 2)
    P = pts.shape[-2]

    norm_x = 2.0 * (pts[..., 0] - bev_cfg.x_min) / (bev_cfg.x_max - bev_cfg.x_min) - 1.0
    norm_y = 2.0 * (pts[..., 1] - bev_cfg.y_min) / (bev_cfg.y_max - bev_cfg.y_min) - 1.0
    grid = torch.stack([norm_y, norm_x], dim=-1)  # (B, K, H, P, 2)

    obs_map = bev_future[:, :, 0].reshape(B * H, 1, bev_cfg.nx, bev_cfg.ny)
    gnd_map = bev_future[:, :, 1].reshape(B * H, 1, bev_cfg.nx, bev_cfg.ny)
    vis_map = vis_future[:, :, 0].reshape(B * H, 1, bev_cfg.nx, bev_cfg.ny)

    grid_flat = grid.permute(0, 2, 1, 3, 4).reshape(B * H, K, P, 2)
    s_obs = F.grid_sample(obs_map, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
    s_gnd = F.grid_sample(gnd_map, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
    s_vis = F.grid_sample(vis_map, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)

    s_obs = s_obs.squeeze(1).view(B, H, K, P).permute(0, 2, 1, 3)
    s_gnd = s_gnd.squeeze(1).view(B, H, K, P).permute(0, 2, 1, 3)
    s_vis = s_vis.squeeze(1).view(B, H, K, P).permute(0, 2, 1, 3)

    obs_pen = (s_obs * s_vis).amax(dim=-1).sum(dim=-1)  # (B, K)
    road_pen = (F.relu(0.45 - s_gnd) * s_vis).mean(dim=(-1, -2)) * H
    return obs_pen + 0.6 * road_pen


@torch.no_grad()
def generate_counterfactual_negatives(
    expert_traj: torch.Tensor,
    bev_future: torch.Tensor,
    vis_future: torch.Tensor,
    proposals: torch.Tensor,
    bev_cfg: BEVConfig,
    num_neg: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate 4 families of self-supervised counterfactual hard negatives.

    1. Dynamic collision-seeking negatives (bent toward occupied future BEV cells).
    2. Off-road lateral shift negatives (leaving high-ground support regions).
    3. Standstill-trap negatives (0.0x - 0.25x velocity collapse when expert moves > 3m).
    4. Violating base-planner proposals (aligning train & inference distributions).

    Returns:
        neg_trajs: (B, num_neg, H, 3)
        severity:  (B, num_neg) positive ranking margin weights
    """
    B, H, _ = expert_traj.shape
    device = expert_traj.device
    dtype = expert_traj.dtype

    n_coll = max(1, num_neg // 4)
    n_off = max(1, num_neg // 4)
    n_stop = max(1, num_neg // 4)
    n_prop = max(1, num_neg - n_coll - n_off - n_stop)

    taus = torch.linspace(1.0 / H, 1.0, H, device=device, dtype=dtype).view(1, 1, H, 1)
    exp_xy = expert_traj[:, None, :, :2]  # (B, 1, H, 2)
    exp_yaw = expert_traj[:, None, :, 2]  # (B, 1, H)

    # 1. Collision-seeking negatives: find centroid of highest obstacle cells in forward corridor
    obs_prob = bev_future[:, :, 0] * vis_future[:, :, 0]  # (B, H, Nx, Ny)
    xs = torch.linspace(
        bev_cfg.x_min + 0.5 * bev_cfg.resolution,
        bev_cfg.x_max - 0.5 * bev_cfg.resolution,
        bev_cfg.nx,
        device=device,
        dtype=dtype,
    )
    ys = torch.linspace(
        bev_cfg.y_min + 0.5 * bev_cfg.resolution,
        bev_cfg.y_max - 0.5 * bev_cfg.resolution,
        bev_cfg.ny,
        device=device,
        dtype=dtype,
    )
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    corridor = (gx >= 2.0) & (gx <= 32.0) & (torch.abs(gy) <= 10.0)
    obs_corr = obs_prob * corridor[None, None].to(dtype)

    flat_idx = obs_corr.sum(dim=1).view(B, -1).argmax(dim=-1)  # (B,)
    obs_ix = flat_idx // bev_cfg.ny
    obs_iy = flat_idx % bev_cfg.ny
    target_xy = torch.stack([xs[obs_ix], ys[obs_iy]], dim=-1).view(B, 1, 1, 2)

    alphas = torch.linspace(0.5, 1.15, n_coll, device=device, dtype=dtype).view(1, n_coll, 1, 1)
    jitter = torch.randn(B, n_coll, 1, 2, device=device, dtype=dtype) * 0.75
    coll_xy = exp_xy + alphas * taus * ((target_xy + jitter) - exp_xy[:, :, -1:, :])
    coll_trajs = _recompute_headings(coll_xy, exp_yaw.expand(B, n_coll, H))

    # 2. Off-road lateral shift negatives
    signs = torch.tensor([(-1.0) ** i for i in range(n_off)], device=device, dtype=dtype).view(1, n_off, 1)
    mags = torch.linspace(4.5, 8.0, n_off, device=device, dtype=dtype).view(1, n_off, 1)
    lat_shift = (signs * mags).unsqueeze(-1) * taus
    off_xy = exp_xy.expand(B, n_off, H, 2).clone()
    off_xy[..., 1:2] = off_xy[..., 1:2] + lat_shift
    off_trajs = _recompute_headings(off_xy, exp_yaw.expand(B, n_off, H))

    # 3. Standstill-trap negatives (prevent braking collapse)
    stop_scales = torch.linspace(0.0, 0.25, n_stop, device=device, dtype=dtype).view(1, n_stop, 1, 1)
    stop_xy = exp_xy * stop_scales
    stop_trajs = _recompute_headings(stop_xy, exp_yaw.expand(B, n_stop, H))

    # 4. Violating base-planner proposals (hardest realistic negatives)
    prop_sev = _measure_geometric_severity(proposals, bev_future, vis_future, bev_cfg)  # (B, M)
    prop_l2 = torch.norm(proposals[..., :2] - exp_xy, dim=-1).mean(dim=-1)  # (B, M)
    hard_score = prop_sev + 0.15 * prop_l2
    top_idx = hard_score.topk(k=min(n_prop, proposals.shape[1]), dim=-1).indices  # (B, n_prop)
    gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(B, top_idx.shape[1], H, 3)
    prop_negs = torch.gather(proposals, dim=1, index=gather_idx)

    neg_trajs = torch.cat([coll_trajs, off_trajs, stop_trajs, prop_negs], dim=1)  # (B, num_neg, H, 3)
    geom_sev = _measure_geometric_severity(neg_trajs, bev_future, vis_future, bev_cfg)

    # Ensure standstill traps receive an explicit progress-loss margin when expert moves significantly
    exp_disp = torch.norm(expert_traj[:, -1, :2], dim=-1, keepdim=True)  # (B, 1)
    neg_disp = torch.norm(neg_trajs[:, :, -1, :2], dim=-1)  # (B, num_neg)
    progress_gap = F.relu(0.55 * exp_disp - neg_disp) / torch.clamp(exp_disp, min=3.0)
    l2_gap = torch.norm(neg_trajs[..., :2] - exp_xy, dim=-1).mean(dim=-1)

    severity = torch.clamp(0.35 + geom_sev + 1.5 * progress_gap + 0.08 * l2_gap, min=0.25, max=4.0)
    return neg_trajs, severity
