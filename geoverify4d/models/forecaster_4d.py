"""Module A: Self-Supervised 4D Height-Stratified BEV Forecaster."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from geoverify4d.config import BEVConfig, ModelConfig


def noisy_or_forward_splat(
    obs_t0: torch.Tensor,
    disp_m: torch.Tensor,
    bev_cfg: BEVConfig,
) -> torch.Tensor:
    """Differentiable Noisy-OR bilinear forward splatting from t=0 BEV cells along displacement field.

    Args:
        obs_t0: (B, Nx, Ny) or (B, 1, Nx, Ny) obstacle probability map at t=0 in [0, 1].
        disp_m: (B, H, 2, Nx, Ny) forward displacement [dx_m, dy_m] in meters per future step.
        bev_cfg: BEV grid config.
    Returns:
        obs_future: (B, H, Nx, Ny) obstacle probabilities in [1e-4, 1 - 1e-4].
    """
    if obs_t0.dim() == 4:
        obs_t0 = obs_t0[:, 0]
    B, H, _, Nx, Ny = disp_m.shape
    M = B * H
    res = float(bev_cfg.resolution)
    device = obs_t0.device

    obs_src = obs_t0.unsqueeze(1).expand(B, H, Nx, Ny).reshape(M, Nx * Ny).float().clamp(0.0, 1.0 - 1e-4)
    disp_flat = disp_m.reshape(M, 2, Nx, Ny).float()

    gi = torch.arange(Nx, device=device, dtype=torch.float32).view(1, Nx, 1).expand(M, Nx, Ny)
    gj = torch.arange(Ny, device=device, dtype=torch.float32).view(1, 1, Ny).expand(M, Nx, Ny)

    ti = gi + disp_flat[:, 0] / res
    tj = gj + disp_flat[:, 1] / res

    i0 = torch.floor(ti).to(torch.long)
    j0 = torch.floor(tj).to(torch.long)
    di = ti - i0.to(torch.float32)
    dj = tj - j0.to(torch.float32)
    i1 = i0 + 1
    j1 = j0 + 1

    w00 = (1.0 - di) * (1.0 - dj)
    w01 = (1.0 - di) * dj
    w10 = di * (1.0 - dj)
    w11 = di * dj

    log_surv = torch.zeros((M, Nx * Ny), device=device, dtype=torch.float32)
    for ii, jj, ww in ((i0, j0, w00), (i0, j1, w01), (i1, j0, w10), (i1, j1, w11)):
        valid = (ii >= 0) & (ii < Nx) & (jj >= 0) & (jj < Ny)
        ii_c = ii.clamp(0, Nx - 1)
        jj_c = jj.clamp(0, Ny - 1)
        flat_idx = (ii_c * Ny + jj_c).reshape(M, Nx * Ny)
        w_valid = torch.where(valid, ww, torch.zeros_like(ww)).reshape(M, Nx * Ny)
        contrib = torch.log1p(-(w_valid * obs_src).clamp(max=1.0 - 1e-4))
        log_surv = log_surv.scatter_add(1, flat_idx, contrib)

    obs_pred = (1.0 - torch.exp(log_surv)).view(B, H, Nx, Ny).to(dtype=obs_t0.dtype)
    return obs_pred


class _ResBlock2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class _BEVCrossAttnBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        q = q + out
        q = q + self.ffn(self.norm_ff(q))
        return q


class GeoForecaster4D(nn.Module):
    """Action-agnostic ego-frame 4D BEV occupancy & flow forecaster (~4-6M params).

    Fuses frozen V-JEPA 2 spatiotemporal patch tokens with t=0 3-camera lifted
    height-stratified BEV (Obstacle + Ground + Visibility) to forecast O_{1:H}.
    Supports ablation modes: 'full_4d', 'flow_4d', 'flow_4d_no_vjepa', 'vjepa_only', and 'static_3d'.
    """

    def __init__(
        self,
        bev_cfg: BEVConfig,
        model_cfg: ModelConfig,
        visual_dim: int = 1024,
        horizon: int = 6,
        num_cams: int = 3,
        max_t_tok: int = 4,
    ) -> None:
        super().__init__()
        self.bev_cfg = bev_cfg
        self.model_cfg = model_cfg
        self.horizon = horizon
        self.d_model = model_cfg.d_model

        # Downsampled BEV query grid: (nx//4, ny//4) -> (20, 20)
        self.qh = bev_cfg.nx // 4
        self.qw = bev_cfg.ny // 4

        # Visual token projection + camera/time embeddings
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, self.d_model),
            nn.GELU(),
        )
        self.cam_emb = nn.Parameter(torch.randn(1, num_cams, 1, 1, self.d_model) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, 1, max_t_tok, 1, self.d_model) * 0.02)
        self.patch_pos = nn.Parameter(torch.randn(1, 1, 1, 8, 8, self.d_model) * 0.02)

        # t=0 BEV stem (3 channels: obs_t0, gnd_t0, vis_t0) -> (d_model, 20, 20)
        self.bev_stem = nn.Sequential(
            nn.Conv2d(3, self.d_model // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, self.d_model // 2),
            nn.GELU(),
            nn.Conv2d(self.d_model // 2, self.d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, self.d_model),
            nn.GELU(),
            _ResBlock2d(self.d_model),
        )
        self.bev_pos = nn.Parameter(torch.randn(1, self.qh * self.qw, self.d_model) * 0.02)

        # Ego kinematic conditioning
        self.ego_mlp = nn.Sequential(
            nn.Linear(5, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.d_model),
        )

        # Cross-attention from BEV queries to multi-view V-JEPA tokens
        self.xattn_blocks = nn.ModuleList(
            [_BEVCrossAttnBlock(self.d_model, model_cfg.num_heads) for _ in range(2)]
        )

        # Temporal rollout over future horizon H using learned horizon embeddings + ConvGRU-style residual net
        self.horizon_emb = nn.Parameter(torch.randn(horizon, self.d_model, 1, 1) * 0.02)
        self.step_cell = nn.Sequential(
            nn.Conv2d(self.d_model * 2, self.d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, self.d_model),
            nn.GELU(),
            _ResBlock2d(self.d_model),
        )

        # Free-form occupancy decoder from (d_model, 20, 20) -> (2, 80, 80)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(self.d_model, self.d_model // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, self.d_model // 2),
            nn.GELU(),
            _ResBlock2d(self.d_model // 2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(self.d_model // 2, self.d_model // 4, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, self.d_model // 4),
            nn.GELU(),
            nn.Conv2d(self.d_model // 4, 2, kernel_size=1),
        )
        # Initialize sparse BEV priors (obstacle ~0.12, ground ~0.27) to avoid uniform red haze
        nn.init.constant_(self.decoder[-1].bias[0], -2.0)
        nn.init.constant_(self.decoder[-1].bias[1], -1.0)

        # Full-resolution UNet skip encoder & decoder for flow_4d / flow_4d_no_vjepa / flow_4d_hist_bev
        self.flow_enc1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            _ResBlock2d(32),
        )
        self.flow_hist_enc1 = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            _ResBlock2d(32),
        )
        self.flow_enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            _ResBlock2d(64),
        )
        self.flow_enc3 = nn.Sequential(
            nn.Conv2d(64, self.d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, self.d_model),
            nn.GELU(),
            _ResBlock2d(self.d_model),
        )
        self.flow_up1 = nn.Sequential(
            nn.Conv2d(self.d_model + 64, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            _ResBlock2d(64),
        )
        self.flow_up2 = nn.Sequential(
            nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            _ResBlock2d(32),
        )
        self.vel_head = nn.Conv2d(32, 2, kernel_size=3, padding=1)
        nn.init.normal_(self.vel_head.weight, std=1e-5)
        nn.init.zeros_(self.vel_head.bias)

        self.res_horizon_emb = nn.Parameter(torch.randn(horizon, 32, 1, 1) * 0.02)
        self.res_fuse = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.res_disp_head = nn.Conv2d(32, 2, kernel_size=3, padding=1)
        nn.init.normal_(self.res_disp_head.weight, std=1e-5)
        nn.init.zeros_(self.res_disp_head.bias)

    def encode_visual_tokens(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        """Project (B, N_cam, T_tok, Hp, Wp, D_vis) -> (B, N_tokens, d_model)."""
        B, N_cam, T_tok, Hp, Wp, _ = vis_tokens.shape
        x = self.vis_proj(vis_tokens)  # (B, N_cam, T_tok, Hp, Wp, d_model)
        if (Hp, Wp) != (8, 8):
            pp = F.interpolate(
                self.patch_pos.view(1, 8, 8, self.d_model).permute(0, 3, 1, 2),
                size=(Hp, Wp),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1).view(1, 1, 1, Hp * Wp, self.d_model)
        else:
            pp = self.patch_pos.view(1, 1, 1, Hp * Wp, self.d_model)
        x = x.view(B, N_cam, T_tok, Hp * Wp, self.d_model)
        x = x + self.cam_emb[:, :N_cam] + self.time_emb[:, :, :T_tok] + pp
        return x.reshape(B, N_cam * T_tok * Hp * Wp, self.d_model)

    def forward(
        self,
        vis_tokens: torch.Tensor,
        bev_t0: torch.Tensor,
        vis_t0: torch.Tensor,
        ego_kin: torch.Tensor,
        mode_override: str | None = None,
        bev_hist: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Predict future 4D height-stratified BEV occupancy logits & probabilities."""
        mode = mode_override or self.model_cfg.forecaster_mode
        B = vis_tokens.shape[0]

        if mode == "static_3d":
            # Exact Static 3D baseline: repeat t=0 lifted BEV across future horizon
            probs = bev_t0.unsqueeze(1).expand(B, self.horizon, 2, self.bev_cfg.nx, self.bev_cfg.ny)
            probs = probs.clamp(1e-4, 1.0 - 1e-4)
            logits = torch.log(probs / (1.0 - probs))
            return {
                "logits": logits,
                "probs": probs,
                "vis_flat": self.encode_visual_tokens(vis_tokens),
            }

        if mode in ("flow_4d", "flow_4d_no_vjepa", "flow_4d_hist_bev"):
            vis_flat = self.encode_visual_tokens(vis_tokens)
            if mode == "flow_4d_hist_bev":
                if bev_hist is None:
                    bev_hist = bev_t0.unsqueeze(1).expand(B, 2, 2, self.bev_cfg.nx, self.bev_cfg.ny)
                hist_in = torch.cat([bev_hist[:, 0], bev_hist[:, 1], bev_t0, vis_t0], dim=1)  # (B, 7, 80, 80)
                e1 = self.flow_hist_enc1(hist_in)  # (B, 32, 80, 80)
            else:
                bev_in = torch.cat([bev_t0, vis_t0], dim=1)  # (B, 3, 80, 80)
                e1 = self.flow_enc1(bev_in)  # (B, 32, 80, 80)
            e2 = self.flow_enc2(e1)  # (B, 64, 40, 40)
            e3 = self.flow_enc3(e2)  # (B, d_model, 20, 20)

            q = e3.flatten(2).transpose(1, 2) + self.bev_pos  # (B, 400, d_model)
            kin_cond = self.ego_mlp(ego_kin[:, -1, :]).unsqueeze(1)  # (B, 1, d_model)
            q = q + kin_cond
            if mode == "flow_4d":
                for blk in self.xattn_blocks:
                    q = blk(q, vis_flat)
            ctx_grid = q.transpose(1, 2).view(B, self.d_model, self.qh, self.qw)

            d2 = F.interpolate(ctx_grid, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.flow_up1(torch.cat([d2, e2], dim=1))
            d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            feat80 = self.flow_up2(torch.cat([d1, e1], dim=1))  # (B, 32, 80, 80)

            vel_bev = 20.0 * torch.tanh(self.vel_head(feat80))  # (B, 2, 80, 80) in m/s

            dt = 0.5
            disp_steps = []
            for t in range(self.horizon):
                h_emb = self.res_horizon_emb[t : t + 1].expand(B, -1, self.bev_cfg.nx, self.bev_cfg.ny)
                res_feat = self.res_fuse(torch.cat([feat80, h_emb], dim=1))
                res_t = 3.0 * torch.tanh(self.res_disp_head(res_feat))
                disp_steps.append(vel_bev * ((t + 1) * dt) + res_t)
            disp_bev = torch.stack(disp_steps, dim=1)  # (B, H, 2, 80, 80)

            obs_pred = noisy_or_forward_splat(bev_t0[:, 0], disp_bev, self.bev_cfg)
            gnd_pred = bev_t0[:, 1].unsqueeze(1).expand(
                B, self.horizon, self.bev_cfg.nx, self.bev_cfg.ny
            ).clamp(0.0, 1.0)
            probs = torch.stack([obs_pred, gnd_pred], dim=2)
            probs_safe = 1e-4 + (1.0 - 2e-4) * probs
            logits = torch.log(probs_safe / (1.0 - probs_safe))
            return {
                "logits": logits,
                "probs": probs,
                "vis_flat": vis_flat,
                "vel_bev": vel_bev,
                "disp_bev": disp_bev,
            }

        if mode == "vjepa_only":
            bev_in = torch.zeros(B, 3, self.bev_cfg.nx, self.bev_cfg.ny, device=vis_tokens.device, dtype=vis_tokens.dtype)
        else:
            bev_in = torch.cat([bev_t0, vis_t0], dim=1)  # (B, 3, 80, 80)

        vis_flat = self.encode_visual_tokens(vis_tokens)
        bev_feat = self.bev_stem(bev_in)  # (B, d_model, 20, 20)
        q = bev_feat.flatten(2).transpose(1, 2) + self.bev_pos  # (B, 400, d_model)

        kin_cond = self.ego_mlp(ego_kin[:, -1, :]).unsqueeze(1)  # (B, 1, d_model)
        q = q + kin_cond

        for blk in self.xattn_blocks:
            q = blk(q, vis_flat)

        ctx_grid = q.transpose(1, 2).view(B, self.d_model, self.qh, self.qw)

        state = ctx_grid
        step_feats = []
        for t in range(self.horizon):
            h_emb = self.horizon_emb[t : t + 1].expand(B, -1, self.qh, self.qw)
            state = state + self.step_cell(torch.cat([state, ctx_grid + h_emb], dim=1))
            step_feats.append(state)

        stacked = torch.stack(step_feats, dim=1)  # (B, H, d_model, qh, qw)
        logits = self.decoder(stacked.view(B * self.horizon, self.d_model, self.qh, self.qw))
        logits = logits.view(B, self.horizon, 2, self.bev_cfg.nx, self.bev_cfg.ny)
        probs = torch.sigmoid(logits)
        return {
            "logits": logits,
            "probs": probs,
            "vis_flat": vis_flat,
        }


def _focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    pos_weight: float = 4.0,
    gamma: float = 2.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal = (1.0 - pt).pow(gamma)
    pw = torch.where(targets > 0.35, pos_weight, 1.0)
    loss_map = bce * focal * pw * weights
    return loss_map.sum() / weights.sum().clamp(min=1.0)


def _soft_dice_loss(probs: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = probs * mask
    t = targets * mask
    inter = (p * t).sum(dim=(-1, -2))
    denom = p.sum(dim=(-1, -2)) + t.sum(dim=(-1, -2)) + 1e-4
    return (1.0 - (2.0 * inter + 1e-4) / denom).mean()


def compute_4d_geo_loss(
    logits: torch.Tensor,
    probs: torch.Tensor,
    bev_future: torch.Tensor,
    vis_future: torch.Tensor,
    bev_cfg: BEVConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Visibility-masked, range-weighted self-supervised 4D occupancy loss."""
    B, H, _, nx, ny = logits.shape
    device = logits.device
    dtype = logits.dtype

    xs = torch.linspace(
        bev_cfg.x_min + 0.5 * bev_cfg.resolution,
        bev_cfg.x_max - 0.5 * bev_cfg.resolution,
        nx,
        device=device,
        dtype=dtype,
    )
    ys = torch.linspace(
        bev_cfg.y_min + 0.5 * bev_cfg.resolution,
        bev_cfg.y_max - 0.5 * bev_cfg.resolution,
        ny,
        device=device,
        dtype=dtype,
    )
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    radius = torch.sqrt(gx.pow(2) + gy.pow(2))
    radial_w = torch.exp(-radius / 30.0).view(1, 1, nx, ny)
    time_w = torch.linspace(1.0, 0.75, H, device=device, dtype=dtype).view(1, H, 1, 1)

    vis = vis_future[:, :, 0]  # (B, H, nx, ny)
    w = vis * radial_w * time_w

    obs_tgt = (bev_future[:, :, 0] >= 0.35).to(dtype)
    gnd_tgt = (bev_future[:, :, 1] >= 0.35).to(dtype)

    loss_obs_bce = _focal_bce_with_logits(logits[:, :, 0], obs_tgt, w, pos_weight=2.0)
    loss_obs_dice = _soft_dice_loss(probs[:, :, 0], obs_tgt, vis)
    loss_gnd_bce = _focal_bce_with_logits(logits[:, :, 1], gnd_tgt, w, pos_weight=1.5)
    loss_gnd_dice = _soft_dice_loss(probs[:, :, 1], gnd_tgt, vis)

    # Light background prior in unobserved/out-of-FOV cells so logits stay anchored near 0
    unobs = 1.0 - vis
    loss_bg_prior = (
        F.binary_cross_entropy_with_logits(logits[:, :, 0], torch.zeros_like(obs_tgt), reduction="none") * unobs
    ).sum() / unobs.sum().clamp(min=1.0)

    total = loss_obs_bce + 0.75 * loss_obs_dice + 0.6 * loss_gnd_bce + 0.4 * loss_gnd_dice + 0.08 * loss_bg_prior
    stats = {
        "loss_4d_total": float(total.detach().item()),
        "loss_obs": float((loss_obs_bce + 0.75 * loss_obs_dice).detach().item()),
        "loss_gnd": float((loss_gnd_bce + 0.4 * loss_gnd_dice).detach().item()),
    }
    return total, stats


def anchor_4d_probs_with_t0(
    probs_4d: torch.Tensor,
    bev_t0: torch.Tensor,
    vis_t0: torch.Tensor,
    obs_noise_floor: float = 0.15,
) -> torch.Tensor:
    """Anchor 4D BEV forecasts with calibrated t=0 geometry to prevent cross-dataset domain shift.

    Ground/drivable surface is anchored to the observed camera-visible t=0 ground map where
    visible, relying on learned 4D prediction only in occluded cells. Obstacles combine a
    near-field static anchor with denoised temporally weighted 4D dynamic occupancy.

    Args:
        probs_4d: (B, H, 2, Nx, Ny) predicted future BEV probabilities.
        bev_t0:   (B, 2, Nx, Ny) calibrated t=0 lifted BEV [obs, ground].
        vis_t0:   (B, 1, Nx, Ny) t=0 multiview camera visibility mask.
    Returns:
        fused_probs: (B, H, 2, Nx, Ny) physics-anchored 4D BEV probabilities.
    """
    _, H, _, Nx, Ny = probs_4d.shape
    device = probs_4d.device
    dtype = probs_4d.dtype

    vis_m = vis_t0[:, 0].unsqueeze(1).expand(-1, H, Nx, Ny).to(dtype).clamp(0.0, 1.0)
    gnd_t0 = bev_t0[:, 1].unsqueeze(1).expand(-1, H, Nx, Ny).to(dtype)
    gnd_fused = vis_m * gnd_t0 + (1.0 - vis_m) * probs_4d[:, :, 1].to(dtype)

    w_static = torch.linspace(0.95, 0.55, H, device=device, dtype=dtype).view(1, H, 1, 1)
    w_dyn = torch.linspace(0.55, 0.90, H, device=device, dtype=dtype).view(1, H, 1, 1)
    obs_dyn_clean = F.relu(probs_4d[:, :, 0].to(dtype) - obs_noise_floor) / max(1.0 - obs_noise_floor, 1e-4)
    obs_t0 = bev_t0[:, 0].unsqueeze(1).expand(-1, H, Nx, Ny).to(dtype)
    obs_fused = torch.maximum(w_static * obs_t0, w_dyn * obs_dyn_clean).clamp(0.0, 1.0)
    return torch.stack([obs_fused, gnd_fused.clamp(0.0, 1.0)], dim=2)


def compute_4d_flow_loss(
    probs: torch.Tensor,
    vel_bev: torch.Tensor,
    bev_t0: torch.Tensor,
    vis_t0: torch.Tensor,
    bev_future: torch.Tensor,
    vis_future: torch.Tensor,
    bev_cfg: BEVConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Anti-collapse self-supervised loss for flow-warped 4D occupancy forecasting.

    Combines:
      1. Dynamic-change reweighted pixel Focal BCE + Soft Dice (`k=1`).
      2. Multi-scale spatial pyramid matching (`k=5` and `k=11` avg pooling) so
         objects shifting several BEV cells receive immediate non-zero spatial flow gradients.
      3. Edge-aware velocity smoothness + tiny empty-cell velocity anchor (without
         heavy shrinkage on occupied cells, preventing `flow -> 0` collapse).
    """
    B, H, _, nx, ny = probs.shape
    device = probs.device
    dtype = probs.dtype

    xs = torch.linspace(
        bev_cfg.x_min + 0.5 * bev_cfg.resolution,
        bev_cfg.x_max - 0.5 * bev_cfg.resolution,
        nx,
        device=device,
        dtype=dtype,
    )
    ys = torch.linspace(
        bev_cfg.y_min + 0.5 * bev_cfg.resolution,
        bev_cfg.y_max - 0.5 * bev_cfg.resolution,
        ny,
        device=device,
        dtype=dtype,
    )
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    radius = torch.sqrt(gx.pow(2) + gy.pow(2))
    radial_w = torch.exp(-radius / 30.0).view(1, 1, nx, ny)
    time_w = torch.linspace(1.0, 0.75, H, device=device, dtype=dtype).view(1, H, 1, 1)

    vis = (vis_future[:, :, 0] > 0.5).to(dtype)  # (B, H, nx, ny)
    vis0 = (vis_t0[:, 0:1] > 0.5).to(dtype)  # (B, 1, nx, ny)
    obs_pred = probs[:, :, 0]  # (B, H, nx, ny)
    obs_safe = 1e-4 + (1.0 - 2e-4) * obs_pred
    obs_logits = torch.log(obs_safe / (1.0 - obs_safe))
    obs_tgt = (bev_future[:, :, 0] >= 0.35).to(dtype)

    # Self-supervised dynamic-change reweighting (no box labels used!)
    change_mask = ((bev_future[:, :, 0] - bev_t0[:, 0:1]).abs() > 0.25).to(dtype) * vis * vis0
    w_dyn = vis * radial_w * time_w * (1.0 + 4.0 * change_mask)

    loss_bce = _focal_bce_with_logits(obs_logits, obs_tgt, w_dyn, pos_weight=2.0)
    loss_dice = _soft_dice_loss(obs_pred, obs_tgt, vis)

    # Multi-scale pyramid matching (k=5, k=11) prevents zero-gradient collapse across large shifts
    p_flat = (obs_pred * vis).reshape(B * H, 1, nx, ny)
    t_flat = (obs_tgt * vis).reshape(B * H, 1, nx, ny)
    m_flat = vis.reshape(B * H, 1, nx, ny)
    w_pyr = (radial_w * time_w).reshape(-1, 1, nx, ny) if B * H == 1 else (
        radial_w.expand(B, H, nx, ny) * time_w.expand(B, H, nx, ny)
    ).reshape(B * H, 1, nx, ny)

    loss_pyr = torch.tensor(0.0, device=device, dtype=dtype)
    for k, weight_k in ((5, 0.6), (11, 0.4)):
        pad = k // 2
        m_blur = F.avg_pool2d(m_flat, kernel_size=k, stride=1, padding=pad)
        p_blur = F.avg_pool2d(p_flat, kernel_size=k, stride=1, padding=pad) / m_blur.clamp(min=1e-4)
        t_blur = F.avg_pool2d(t_flat, kernel_size=k, stride=1, padding=pad) / m_blur.clamp(min=1e-4)
        valid_blur = (m_blur > 0.2).to(dtype) * w_pyr
        diff = F.smooth_l1_loss(p_blur, t_blur, beta=0.1, reduction="none") * valid_blur
        loss_pyr = loss_pyr + weight_k * (diff.sum() / valid_blur.sum().clamp(min=1.0))

    # Edge-aware velocity smoothness + tiny empty-cell velocity anchor
    obs_t0 = bev_t0[:, 0:1].to(dtype)  # (B, 1, nx, ny)
    gx_v = (vel_bev[:, :, 1:, :] - vel_bev[:, :, :-1, :]).abs()
    gy_v = (vel_bev[:, :, :, 1:] - vel_bev[:, :, :, :-1]).abs()
    gx_o = (obs_t0[:, :, 1:, :] - obs_t0[:, :, :-1, :]).abs()
    gy_o = (obs_t0[:, :, :, 1:] - obs_t0[:, :, :, :-1]).abs()
    loss_smooth = (gx_v * torch.exp(-4.0 * gx_o)).mean() + (gy_v * torch.exp(-4.0 * gy_o)).mean()

    empty_mask = (obs_t0 < 0.1).to(dtype)
    loss_empty = (vel_bev.pow(2) * empty_mask).mean()

    total = loss_bce + 0.75 * loss_dice + loss_pyr + 0.02 * loss_smooth + 1e-3 * loss_empty
    stats = {
        "loss_4d_total": float(total.detach().item()),
        "loss_obs": float((loss_bce + 0.75 * loss_dice).detach().item()),
        "loss_pyr": float(loss_pyr.detach().item()),
        "loss_gnd": 0.0,
    }
    return total, stats
