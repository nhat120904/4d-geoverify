"""Geometric 3D physics energy verifier and safety-gated selector."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from geoverify4d.config import BEVConfig, ModelConfig
from geoverify4d.geometry.lifting import ego_footprint_sample_points


class GeoEnergyVerifier4D(nn.Module):
    """Differentiable BEV physics verifier: Score(m) = S_base(m) - lambda_obs * E_obs(m) - lambda_road * E_road(m)."""

    def __init__(
        self,
        bev_cfg: BEVConfig,
        model_cfg: ModelConfig,
        visual_dim: int = 1024,
        horizon: int = 8,
        dt: float = 0.5,
    ) -> None:
        super().__init__()
        self.bev_cfg = bev_cfg
        self.model_cfg = model_cfg
        self.visual_dim = visual_dim
        self.horizon = horizon
        self.dt = dt

        if model_cfg.calibrate_weights:
            self.raw_lambda_obs = nn.Parameter(torch.tensor(float(model_cfg.lambda_obs)))
            self.raw_lambda_road = nn.Parameter(torch.tensor(float(model_cfg.lambda_road)))
            self.raw_lambda_sem = nn.Parameter(torch.tensor(float(model_cfg.lambda_sem)))
        else:
            self.register_buffer("fixed_lambda_obs", torch.tensor(float(model_cfg.lambda_obs)))
            self.register_buffer("fixed_lambda_road", torch.tensor(float(model_cfg.lambda_road)))
            self.register_buffer("fixed_lambda_sem", torch.tensor(float(model_cfg.lambda_sem)))

    def get_lambdas(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.model_cfg.calibrate_weights:
            return (
                F.softplus(self.raw_lambda_obs),
                F.softplus(self.raw_lambda_road),
                F.softplus(self.raw_lambda_sem),
            )
        return self.fixed_lambda_obs, self.fixed_lambda_road, self.fixed_lambda_sem

    def compute_4d_physics_energy(
        self,
        trajectories: torch.Tensor,
        bev_probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable TTC-weighted obstacle energy E_obs and off-road energy E_road.

        Args:
            trajectories: (B, M, H, 3)
            bev_probs:    (B, H, 2, Nx, Ny)
        Returns:
            e_obs:  (B, M)
            e_road: (B, M)
        """
        B, M, H, _ = trajectories.shape
        pts = ego_footprint_sample_points(
            trajectories,
            ego_length=self.bev_cfg.ego_length,
            ego_width=self.bev_cfg.ego_width,
            safety_margin=self.bev_cfg.safety_margin,
            center_offset_x=self.bev_cfg.ego_center_offset_x,
        )  # (B, M, H, P, 2)
        P = pts.shape[-2]

        norm_x = 2.0 * (pts[..., 0] - self.bev_cfg.x_min) / (self.bev_cfg.x_max - self.bev_cfg.x_min) - 1.0
        norm_y = 2.0 * (pts[..., 1] - self.bev_cfg.y_min) / (self.bev_cfg.y_max - self.bev_cfg.y_min) - 1.0
        in_bounds = (norm_x >= -1.0) & (norm_x <= 1.0) & (norm_y >= -1.0) & (norm_y <= 1.0)

        grid = torch.stack([norm_y, norm_x], dim=-1)  # (B, M, H, P, 2)
        grid_flat = grid.permute(0, 2, 1, 3, 4).reshape(B * H, M, P, 2)

        obs_map = bev_probs[:, :, 0].reshape(B * H, 1, self.bev_cfg.nx, self.bev_cfg.ny)
        gnd_map = bev_probs[:, :, 1].reshape(B * H, 1, self.bev_cfg.nx, self.bev_cfg.ny)

        s_obs = F.grid_sample(obs_map, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
        s_gnd = F.grid_sample(gnd_map, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)

        s_obs = s_obs.squeeze(1).view(B, H, M, P).permute(0, 2, 1, 3)  # (B, M, H, P)
        s_gnd = s_gnd.squeeze(1).view(B, H, M, P).permute(0, 2, 1, 3)

        # Excess-risk thresholding: background probabilities <= 0.35 yield strictly zero obstacle penalty
        excess_obs = F.relu(s_obs - 0.35) / 0.65
        step_obs = 0.7 * excess_obs.amax(dim=-1) + 0.3 * excess_obs.mean(dim=-1)

        # TTC temporal weighting: nearer collisions carry stronger penalty
        taus = torch.arange(1, H + 1, device=trajectories.device, dtype=trajectories.dtype) * self.dt
        w_ttc = (1.0 / (taus + 0.5)).view(1, 1, H)
        e_obs = (step_obs * w_ttc).sum(dim=-1)

        # Off-road penalty: evaluate inside camera-visible forward zone [3m, 30m] (skip under-hood blind spot)
        road_mask = (in_bounds & (pts[..., 0] >= 3.0) & (pts[..., 0] <= 30.0)).to(trajectories.dtype)
        scene_gnd_support = (bev_probs[:, :, 1].mean(dim=(-1, -2, -3)) > 0.05).to(trajectories.dtype).view(B, 1)
        road_deficit = F.relu(0.35 - s_gnd) * road_mask
        e_road = (road_deficit.mean(dim=-1) * w_ttc).sum(dim=-1) * scene_gnd_support
        return e_obs, e_road

    def forward(
        self,
        trajectories: torch.Tensor,
        base_scores: torch.Tensor,
        bev_probs: torch.Tensor,
        vis_flat: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        mode_override: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Score candidate trajectories using explicit 3D BEV physics energies."""
        del vis_flat, command  # kept optional for call-site compatibility
        e_obs, e_road = self.compute_4d_physics_energy(trajectories, bev_probs)
        lam_obs, lam_road, _ = self.get_lambdas()
        total_scores = base_scores if mode_override == "base_only" else (base_scores - lam_obs * e_obs - lam_road * e_road)
        return {
            "total_scores": total_scores,
            "e_obs": e_obs,
            "e_road": e_road,
        }


def compute_semantic_bev_energies(
    trajectories: torch.Tensor,
    sem_bev: torch.Tensor,
    bev_cfg: BEVConfig,
    dt: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Compute TTC-weighted semantic-3D trajectory energies over [P_road, P_offroad, P_lane, P_obs, P_vis].

    Args:
        trajectories: (B, M, H, 3)
        sem_bev:      (B, 5, Nx, Ny) or (B, H, 5, Nx, Ny)
    Returns:
        Dict with keys 'e_sem_offroad', 'e_sem_road_deficit', 'e_sem_lane', 'e_sem_obs' of shape (B, M).
    """
    B, M, H, _ = trajectories.shape
    if sem_bev.ndim == 4:
        sem_seq = sem_bev.unsqueeze(1).expand(B, H, 5, bev_cfg.nx, bev_cfg.ny)
    elif sem_bev.ndim == 5:
        sem_seq = sem_bev
    else:
        raise ValueError(f"Expected 4D or 5D sem_bev, got shape {tuple(sem_bev.shape)}")

    pts = ego_footprint_sample_points(
        trajectories,
        ego_length=bev_cfg.ego_length,
        ego_width=bev_cfg.ego_width,
        safety_margin=bev_cfg.safety_margin,
        center_offset_x=bev_cfg.ego_center_offset_x,
    )  # (B, M, H, P, 2)
    P = pts.shape[-2]

    norm_x = 2.0 * (pts[..., 0] - bev_cfg.x_min) / (bev_cfg.x_max - bev_cfg.x_min) - 1.0
    norm_y = 2.0 * (pts[..., 1] - bev_cfg.y_min) / (bev_cfg.y_max - bev_cfg.y_min) - 1.0
    in_bounds = (norm_x >= -1.0) & (norm_x <= 1.0) & (norm_y >= -1.0) & (norm_y <= 1.0)

    grid_flat = torch.stack([norm_y, norm_x], dim=-1).permute(0, 2, 1, 3, 4).reshape(B * H, M, P, 2)
    sem_maps = sem_seq.reshape(B * H, 5, bev_cfg.nx, bev_cfg.ny)
    sampled = F.grid_sample(sem_maps, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
    sampled = sampled.view(B, H, 5, M, P).permute(0, 3, 1, 4, 2)  # (B, M, H, P, 5)

    p_road = sampled[..., 0]
    p_offroad = sampled[..., 1]
    p_lane = sampled[..., 2]
    p_obs = sampled[..., 3]
    p_vis = sampled[..., 4]

    fwd_mask = (in_bounds & (pts[..., 0] >= 1.5) & (pts[..., 0] <= 32.0)).to(trajectories.dtype)
    in_mask = in_bounds.to(trajectories.dtype)

    taus = torch.arange(1, H + 1, device=trajectories.device, dtype=trajectories.dtype) * dt
    w_ttc = (1.0 / (taus + 0.5)).view(1, 1, H)

    off_masked = p_offroad * fwd_mask
    step_off = 0.7 * off_masked.amax(dim=-1) + 0.3 * off_masked.mean(dim=-1)
    e_sem_offroad = (step_off * w_ttc).sum(dim=-1)

    deficit = p_vis * F.relu(0.5 - p_road) * fwd_mask
    e_sem_road_deficit = (deficit.mean(dim=-1) * w_ttc).sum(dim=-1)

    lane_masked = p_lane * fwd_mask
    e_sem_lane = (lane_masked.mean(dim=-1) * w_ttc).sum(dim=-1)

    excess_obs = (F.relu(p_obs - 0.35) / 0.65) * in_mask
    step_obs = 0.7 * excess_obs.amax(dim=-1) + 0.3 * excess_obs.mean(dim=-1)
    e_sem_obs = (step_obs * w_ttc).sum(dim=-1)

    return {
        "e_sem_offroad": e_sem_offroad,
        "e_sem_road_deficit": e_sem_road_deficit,
        "e_sem_lane": e_sem_lane,
        "e_sem_obs": e_sem_obs,
    }


def select_safety_gated_trajectory(
    v_out: Dict[str, torch.Tensor],
    trigger_obs_thresh: float = 0.20,
    min_obs_reduction: float = 0.10,
    max_road_increase: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select base trajectory (index 0) unless base violates safety AND a candidate reduces risk safely."""
    scores = v_out["total_scores"]
    e_obs = v_out["e_obs"]
    e_road = v_out["e_road"]
    B, M = scores.shape

    base_obs = e_obs[:, :1]
    base_road = e_road[:, :1]
    triggered = e_obs[:, 0] >= trigger_obs_thresh

    eligible = torch.ones((B, M), dtype=torch.bool, device=scores.device)
    if M > 1:
        eligible[:, 1:] = (e_obs[:, 1:] <= (base_obs - min_obs_reduction)) & (
            e_road[:, 1:] <= (base_road + max_road_increase)
        )

    masked_scores = torch.where(eligible, scores, torch.full_like(scores, -1e9))
    cand_best = masked_scores.argmax(dim=-1)
    best_idx = torch.where(triggered, cand_best, torch.zeros_like(cand_best))
    return best_idx, triggered
