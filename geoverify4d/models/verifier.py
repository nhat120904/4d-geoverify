"""Module B: Factorized 4D Physics + Action-Conditioned Semantic Energy Verifier."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from geoverify4d.config import BEVConfig, ModelConfig
from geoverify4d.geometry.lifting import ego_footprint_sample_points


class GeoEnergyVerifier4D(nn.Module):
    """Factorized trajectory verifier combining explicit 4D physics energy and bounded PC-Latent residual.

    Score(m) = S_base(m) - lambda_obs * E_obs(m) - lambda_road * E_road(m) + lambda_sem * dS_sem(m)
    """

    def __init__(
        self,
        bev_cfg: BEVConfig,
        model_cfg: ModelConfig,
        visual_dim: int = 1024,
        horizon: int = 6,
        dt: float = 0.5,
    ) -> None:
        super().__init__()
        self.bev_cfg = bev_cfg
        self.model_cfg = model_cfg
        self.horizon = horizon
        self.dt = dt
        self.d_model = model_cfg.d_model

        # Action-conditioned trajectory encoder: [x, y, cos(yaw), sin(yaw), vx, vy, speed, step_frac]
        self.traj_step_mlp = nn.Sequential(
            nn.Linear(8, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.cmd_emb = nn.Embedding(3, self.d_model)
        self.step_pos = nn.Parameter(torch.randn(1, 1, horizon, self.d_model) * 0.02)

        # Lightweight candidate-conditioned cross-attention to V-JEPA visual tokens (PC-Latent)
        self.pc_norm_q = nn.LayerNorm(self.d_model)
        self.pc_norm_kv = nn.LayerNorm(self.d_model)
        self.pc_xattn = nn.MultiheadAttention(
            self.d_model, model_cfg.num_heads, dropout=0.1, batch_first=True
        )
        self.pc_ffn = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )

        # Projection to match frozen future V-JEPA pooled features for self-supervised L_jepa
        self.jepa_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Linear(self.d_model * 2, visual_dim),
        )

        # Bounded semantic residual head
        self.sem_head = nn.Sequential(
            nn.LayerNorm(self.d_model * 2),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )

        if model_cfg.calibrate_weights:
            # Inverse softplus initialization near configured defaults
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
        road_mask = (
            in_bounds & (pts[..., 0] >= 3.0) & (pts[..., 0] <= 30.0)
        ).to(trajectories.dtype)
        scene_gnd_support = (bev_probs[:, :, 1].mean(dim=(-1, -2, -3)) > 0.05).to(trajectories.dtype).view(B, 1)
        road_deficit = F.relu(0.35 - s_gnd) * road_mask
        e_road = (road_deficit.mean(dim=-1) * w_ttc).sum(dim=-1) * scene_gnd_support
        return e_obs, e_road

    def encode_action_conditioned_latent(
        self,
        trajectories: torch.Tensor,
        vis_flat: torch.Tensor,
        command: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run lightweight PC-Latent cross-attention for M candidate trajectories.

        Args:
            trajectories: (B, M, H, 3)
            vis_flat:     (B, N_tok, d_model)
            command:      (B,) int64
        Returns:
            z_fut_pred_steps: (B, M, H, d_model)
            delta_s_sem:      (B, M)
        """
        B, M, H, _ = trajectories.shape
        xy = trajectories[..., :2]
        yaw = trajectories[..., 2]
        vel = torch.zeros_like(xy)
        vel[:, :, 0] = xy[:, :, 0] / self.dt
        if H > 1:
            vel[:, :, 1:] = (xy[:, :, 1:] - xy[:, :, :-1]) / self.dt
        speed = torch.norm(vel, dim=-1, keepdim=True) / 15.0
        step_frac = torch.linspace(
            1.0 / H, 1.0, H, device=trajectories.device, dtype=trajectories.dtype
        ).view(1, 1, H, 1).expand(B, M, H, 1)

        feat = torch.cat(
            [
                xy / 25.0,
                torch.cos(yaw).unsqueeze(-1),
                torch.sin(yaw).unsqueeze(-1),
                vel / 15.0,
                speed,
                step_frac,
            ],
            dim=-1,
        )  # (B, M, H, 8)

        traj_emb = self.traj_step_mlp(feat) + self.step_pos
        cmd_e = self.cmd_emb(command).view(B, 1, 1, self.d_model)
        q = (traj_emb + cmd_e).reshape(B, M * H, self.d_model)

        qn = self.pc_norm_q(q)
        kvn = self.pc_norm_kv(vis_flat)
        ctx, _ = self.pc_xattn(qn, kvn, kvn, need_weights=False)
        z_steps = q + ctx
        z_steps = z_steps + self.pc_ffn(z_steps)
        z_steps = z_steps.view(B, M, H, self.d_model)

        # Combine trajectory summary and predicted future latent for bounded semantic residual
        pooled_z = z_steps.mean(dim=2)
        pooled_traj = traj_emb.mean(dim=2)
        raw_sem = self.sem_head(torch.cat([pooled_z, pooled_traj], dim=-1)).squeeze(-1)
        delta_s_sem = self.model_cfg.sem_bound * torch.tanh(raw_sem)
        return z_steps, delta_s_sem

    def forward(
        self,
        trajectories: torch.Tensor,
        base_scores: torch.Tensor,
        bev_probs: torch.Tensor,
        vis_flat: torch.Tensor,
        command: torch.Tensor,
        mode_override: str | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Score candidate trajectories with factorized physics + semantic verification."""
        mode = mode_override or self.model_cfg.verifier_mode

        e_obs, e_road = self.compute_4d_physics_energy(trajectories, bev_probs)
        z_steps, delta_s_sem = self.encode_action_conditioned_latent(trajectories, vis_flat, command)
        lam_obs, lam_road, lam_sem = self.get_lambdas()

        if mode == "base_only":
            total_scores = base_scores
        elif mode == "semantic_2d_only":
            total_scores = base_scores + lam_sem * delta_s_sem
        elif mode == "physics_only":
            total_scores = base_scores - lam_obs * e_obs - lam_road * e_road
        else:  # "full_factorized"
            total_scores = base_scores - lam_obs * e_obs - lam_road * e_road + lam_sem * delta_s_sem

        return {
            "total_scores": total_scores,
            "e_obs": e_obs,
            "e_road": e_road,
            "delta_s_sem": delta_s_sem,
            "z_fut_steps": z_steps,
        }


def math_log_p(P: int, beta: float, ref: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.tensor(float(P), device=ref.device, dtype=ref.dtype)) / beta


def compute_verifier_loss(
    verifier: GeoEnergyVerifier4D,
    expert_traj: torch.Tensor,
    neg_trajs: torch.Tensor,
    severity: torch.Tensor,
    bev_probs: torch.Tensor,
    vis_flat: torch.Tensor,
    command: torch.Tensor,
    z_fut_pooled: torch.Tensor,
    base_expert_score: torch.Tensor,
    base_neg_scores: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Train verifier purely self-supervised using Counterfactual Ranking + JEPA Future Consistency."""
    B, K, H, _ = neg_trajs.shape
    all_trajs = torch.cat([expert_traj.unsqueeze(1), neg_trajs], dim=1)  # (B, 1+K, H, 3)
    all_base = torch.cat([base_expert_score.unsqueeze(1), base_neg_scores], dim=1)

    out = verifier(all_trajs, all_base, bev_probs, vis_flat, command)
    scores = out["total_scores"]
    pos_score = scores[:, :1]  # (B, 1)
    neg_scores = scores[:, 1:]  # (B, K)

    # 1. Counterfactual Margin Ranking Loss (margin scaled by geometric/progress severity)
    margin = 0.6 * severity
    l_margin = F.relu(margin - (pos_score - neg_scores)).mean()

    # 2. InfoNCE contrastive loss (temperature 0.5)
    logits_nce = (scores - scores.max(dim=-1, keepdim=True).values) / 0.5
    targets_nce = torch.zeros(B, dtype=torch.long, device=scores.device)
    l_infonce = F.cross_entropy(logits_nce, targets_nce)

    # 3. JEPA future latent consistency loss on expert trajectory (zero simulator labels)
    z_pred_exp = verifier.jepa_proj(out["z_fut_steps"][:, 0])  # (B, H, D_vis)
    # Match temporal length if z_fut_pooled has different frame count
    if z_fut_pooled.shape[1] != H:
        z_tgt = F.interpolate(
            z_fut_pooled.transpose(1, 2), size=H, mode="linear", align_corners=False
        ).transpose(1, 2)
    else:
        z_tgt = z_fut_pooled

    z_pred_norm = F.normalize(z_pred_exp, dim=-1)
    z_tgt_norm = F.normalize(z_tgt.detach(), dim=-1)
    l_jepa = (1.0 - (z_pred_norm * z_tgt_norm).sum(dim=-1)).mean()

    total = l_margin + 0.5 * l_infonce + 0.5 * l_jepa
    stats = {
        "loss_cf_margin": float(l_margin.detach().item()),
        "loss_cf_nce": float(l_infonce.detach().item()),
        "loss_jepa": float(l_jepa.detach().item()),
    }
    return total, stats


def select_safety_gated_trajectory(
    v_out: Dict[str, torch.Tensor],
    trigger_obs_thresh: float = 0.20,
    min_obs_reduction: float = 0.10,
    max_road_increase: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select base trajectory (index 0) unless base violates safety AND a candidate reduces risk safely.

    Args:
        v_out: output dict from `GeoEnergyVerifier4D.forward` containing `total_scores`,
               `e_obs`, and `e_road` of shape (B, M), where m=0 is the base trajectory.
    Returns:
        best_idx:  (B,) int64 selected candidate index per batch element.
        triggered: (B,) bool indicating whether safety intervention was triggered.
    """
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
