"""Trust-modulated continuous Cross-Entropy Method (CEM) trajectory recovery over Semantic-3D BEV."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F

from geoverify4d.config import BEVConfig
from geoverify4d.models.verifier import compute_semantic_bev_energies


@dataclass
class RecoveryCEMConfig:
    """Hyperparameters for Trust-Modulated Continuous Recovery CEM."""

    num_iterations: int = 5
    num_samples: int = 64
    num_elites: int = 12
    init_std_lon: float = 1.5
    init_std_lat: float = 1.0
    min_std: float = 0.08
    momentum: float = 0.30

    # Trust modulation: w_trust(u_plan) decays from 1.0 down to trust_w_min as u_plan exceeds trust_u0
    trust_u0: float = 0.15
    trust_gamma: float = 1.5
    trust_w_min: float = 0.15

    # Semantic-3D physical & temporal smoothness weights
    w_offroad: float = 3.0
    w_road_deficit: float = 1.5
    w_obs: float = 3.0
    w_lane: float = 0.4
    w_comfort: float = 0.35
    w_ec: float = 0.50
    w_anchor: float = 0.15
    max_lon_dev: float = 4.5
    max_lat_dev: float = 3.5

    # Kinematic comfort limits matching realistic passenger vehicle dynamics
    max_lon_accel: float = 4.0
    max_lat_accel: float = 3.5
    max_jerk: float = 4.0
    dt: float = 0.5
    vote: bool = True


def _polynomial_basis(horizon: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    s = torch.linspace(1.0 / horizon, 1.0, horizon, device=device, dtype=dtype)
    return torch.stack([s, s * s, s * s * s], dim=-1)  # (H, 3)


def _apply_smooth_residual_basis(
    anchor: torch.Tensor,
    z: torch.Tensor,
    max_lon_dev: float = 4.5,
    max_lat_dev: float = 3.5,
) -> torch.Tensor:
    """Apply smoothly bounded 6D polynomial residuals [lon(3), lat(3)] relative to anchor trajectory.

    Args:
        anchor: (B, H, 3)
        z:      (B, K, 6)
        max_lon_dev: Smooth tanh bound (meters) on longitudinal displacement.
        max_lat_dev: Smooth tanh bound (meters) on lateral displacement.
    Returns:
        trajs:  (B, K, H, 3) with kinematically consistent headings.
    """
    B, H, _ = anchor.shape
    K = z.shape[1]
    basis = _polynomial_basis(H, anchor.device, anchor.dtype)  # (H, 3)

    d_lon_raw = torch.einsum("bkd,hd->bkh", z[..., :3], basis)  # (B, K, H)
    d_lat_raw = torch.einsum("bkd,hd->bkh", z[..., 3:], basis)  # (B, K, H)
    lon_cap = max(float(max_lon_dev), 1e-4)
    lat_cap = max(float(max_lat_dev), 1e-4)
    d_lon = lon_cap * torch.tanh(d_lon_raw / lon_cap)
    d_lat = lat_cap * torch.tanh(d_lat_raw / lat_cap)

    anchor_xy = anchor[:, :, :2].unsqueeze(1).expand(B, K, H, 2)
    anchor_yaw = anchor[:, :, 2].unsqueeze(1).expand(B, K, H)
    cos_y = torch.cos(anchor_yaw)
    sin_y = torch.sin(anchor_yaw)

    new_x = anchor_xy[..., 0] + d_lon * cos_y - d_lat * sin_y
    new_y = anchor_xy[..., 1] + d_lon * sin_y + d_lat * cos_y
    new_xy = torch.stack([new_x, new_y], dim=-1)

    prev_xy = torch.cat([torch.zeros((B, K, 1, 2), device=anchor.device, dtype=anchor.dtype), new_xy[:, :, :-1]], dim=2)
    dxy = new_xy - prev_xy
    step_dist = torch.norm(dxy, dim=-1)
    tangent_yaw = torch.atan2(dxy[..., 1], dxy[..., 0])
    new_yaw = torch.where(step_dist >= 0.25, tangent_yaw, anchor_yaw)
    return torch.cat([new_xy, new_yaw.unsqueeze(-1)], dim=-1)


def compute_kinematic_comfort_cost(
    trajs: torch.Tensor,
    dt: float = 0.5,
    max_lon_accel: float = 4.0,
    max_lat_accel: float = 3.5,
    max_jerk: float = 4.0,
) -> torch.Tensor:
    """Compute closed-form acceleration and jerk penalty (B, K)."""
    B, K, H, _ = trajs.shape
    if H < 2:
        return torch.zeros((B, K), device=trajs.device, dtype=trajs.dtype)

    pos = torch.cat(
        [torch.zeros((B, K, 1, 2), device=trajs.device, dtype=trajs.dtype), trajs[..., :2]],
        dim=2,
    )  # (B, K, H+1, 2)
    vel = (pos[:, :, 1:] - pos[:, :, :-1]) / dt  # (B, K, H, 2)
    accel = (vel[:, :, 1:] - vel[:, :, :-1]) / dt  # (B, K, H-1, 2)

    yaw = trajs[:, :, 1:, 2]
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)
    a_lon = accel[..., 0] * cos_y + accel[..., 1] * sin_y
    a_lat = -accel[..., 0] * sin_y + accel[..., 1] * cos_y

    pen_lon = (F.relu(a_lon.abs() - max_lon_accel) ** 2).mean(dim=-1)
    pen_lat = (F.relu(a_lat.abs() - max_lat_accel) ** 2).mean(dim=-1)

    if H >= 3:
        jerk = torch.norm((accel[:, :, 1:] - accel[:, :, :-1]) / dt, dim=-1)
        pen_jerk = (F.relu(jerk - max_jerk) ** 2).mean(dim=-1)
    else:
        pen_jerk = torch.zeros_like(pen_lon)
    return pen_lon + pen_lat + 0.5 * pen_jerk


def compute_temporal_ec_cost(
    trajs: torch.Tensor,
    prev_traj_in_curr_ego: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compute overlapping-waypoint MSE against previous frame's plan in current ego frame."""
    B, K, H, _ = trajs.shape
    if prev_traj_in_curr_ego is None:
        return torch.zeros((B, K), device=trajs.device, dtype=trajs.dtype)
    L = min(H, prev_traj_in_curr_ego.shape[1])
    if L == 0:
        return torch.zeros((B, K), device=trajs.device, dtype=trajs.dtype)
    diff = trajs[:, :, :L, :2] - prev_traj_in_curr_ego[:, :L, :2].unsqueeze(1)
    return (diff ** 2).sum(dim=-1).mean(dim=-1)


def compute_trust_weight(
    u_plan: torch.Tensor,
    u0: float = 0.15,
    gamma: float = 1.5,
    w_min: float = 0.15,
) -> torch.Tensor:
    """Smoothly attenuate planner reward weight when u_plan signals OOD/low confidence."""
    excess = F.relu(u_plan - float(u0))
    return float(w_min) + (1.0 - float(w_min)) * torch.exp(-float(gamma) * excess)


def _proposal_kernel_reward(
    trajs: torch.Tensor,
    proposals: torch.Tensor,
    proposal_scores: torch.Tensor,
    sigma_m: float = 3.0,
) -> torch.Tensor:
    """Fallback smooth reward interpolating frozen scored proposals when no external scorer is given."""
    # Compare endpoint + midpoint xy distances: (B, K, M)
    H = trajs.shape[2]
    mid = max(0, H // 2 - 1)
    t_feat = torch.cat([trajs[:, :, mid, :2], trajs[:, :, -1, :2]], dim=-1)  # (B, K, 4)
    p_feat = torch.cat([proposals[:, :, mid, :2], proposals[:, :, -1, :2]], dim=-1)  # (B, M, 4)
    dist2 = ((t_feat.unsqueeze(2) - p_feat.unsqueeze(1)) ** 2).sum(dim=-1)  # (B, K, M)
    weights = torch.softmax(-dist2 / (2.0 * sigma_m * sigma_m), dim=-1)
    interp_score = (weights * proposal_scores.unsqueeze(1)).sum(dim=-1)
    min_dist = torch.sqrt(dist2.min(dim=-1).values.clamp(min=0.0))
    return interp_score - 0.02 * F.relu(min_dist - 4.0)


class TrustModulatedCEMRecovery:
    """Continuous test-time CEM trajectory recovery with OOD trust modulation and Semantic-3D constraints."""

    def __init__(self, cfg: Optional[RecoveryCEMConfig] = None) -> None:
        self.cfg = cfg or RecoveryCEMConfig()

    def _eval_candidates(
        self,
        cand_trajs: torch.Tensor,
        anchor: torch.Tensor,
        proposals: torch.Tensor,
        proposal_scores: torch.Tensor,
        sem_bev: torch.Tensor,
        bev_cfg: BEVConfig,
        trust_w: torch.Tensor,
        ablation_mode: str,
        planner_scorer_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
        prev_traj_in_curr_ego: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        if planner_scorer_fn is not None:
            r_plan = planner_scorer_fn(cand_trajs)
        else:
            r_plan = _proposal_kernel_reward(cand_trajs, proposals, proposal_scores)

        c_comf = compute_kinematic_comfort_cost(
            cand_trajs,
            dt=cfg.dt,
            max_lon_accel=cfg.max_lon_accel,
            max_lat_accel=cfg.max_lat_accel,
            max_jerk=cfg.max_jerk,
        )
        c_ec = compute_temporal_ec_cost(cand_trajs, prev_traj_in_curr_ego)
        anchor_dist = ((cand_trajs[..., :2] - anchor.unsqueeze(1)[..., :2]) ** 2).sum(dim=-1).mean(dim=-1)

        sem_e = compute_semantic_bev_energies(cand_trajs, sem_bev, bev_cfg, dt=cfg.dt)
        phys_cost = (
            cfg.w_offroad * sem_e["e_sem_offroad"]
            + cfg.w_road_deficit * sem_e["e_sem_road_deficit"]
            + cfg.w_obs * sem_e["e_sem_obs"]
            + cfg.w_lane * sem_e["e_sem_lane"]
        )

        if ablation_mode == "toad":
            obj = r_plan - cfg.w_comfort * c_comf - cfg.w_anchor * anchor_dist
        elif ablation_mode == "unconditional_sem3d":
            obj = r_plan - phys_cost - cfg.w_comfort * c_comf - cfg.w_ec * c_ec - cfg.w_anchor * anchor_dist
        elif ablation_mode == "ours":
            obj = (
                trust_w.unsqueeze(1) * r_plan
                - phys_cost
                - cfg.w_comfort * c_comf
                - cfg.w_ec * c_ec
                - cfg.w_anchor * anchor_dist
            )
        else:
            raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
        return obj, phys_cost

    def optimize(
        self,
        proposals: torch.Tensor,
        proposal_scores: torch.Tensor,
        sem_bev: torch.Tensor,
        bev_cfg: BEVConfig,
        u_plan: Optional[torch.Tensor] = None,
        gate_mask: Optional[torch.Tensor] = None,
        planner_scorer_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        prev_traj_in_curr_ego: Optional[torch.Tensor] = None,
        ablation_mode: str = "ours",
        seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Run ablation-controlled continuous recovery and return selected trajectories + telemetry."""
        if ablation_mode not in ("base", "toad", "unconditional_sem3d", "ours"):
            raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")

        B, M, H, _ = proposals.shape
        device = proposals.device
        dtype = proposals.dtype
        ar = torch.arange(B, device=device)
        base_idx = proposal_scores.argmax(dim=-1)
        anchor = proposals[ar, base_idx].clone()  # (B, H, 3)

        if u_plan is None:
            u_plan = (1.0 - proposal_scores[ar, base_idx]).to(dtype)
        else:
            u_plan = u_plan.to(device=device, dtype=dtype)

        cfg = self.cfg
        trust_all = compute_trust_weight(u_plan, u0=cfg.trust_u0, gamma=cfg.trust_gamma, w_min=cfg.trust_w_min)
        if ablation_mode != "ours":
            trust_all = torch.ones_like(trust_all)

        base_sem = compute_semantic_bev_energies(anchor.unsqueeze(1), sem_bev, bev_cfg, dt=cfg.dt)
        base_phys = (
            cfg.w_offroad * base_sem["e_sem_offroad"][:, 0]
            + cfg.w_road_deficit * base_sem["e_sem_road_deficit"][:, 0]
            + cfg.w_obs * base_sem["e_sem_obs"][:, 0]
            + cfg.w_lane * base_sem["e_sem_lane"][:, 0]
        )

        if ablation_mode == "base":
            return {
                "trajectory": anchor,
                "intervened": torch.zeros(B, device=device, dtype=torch.bool),
                "base_energy": base_phys,
                "final_energy": base_phys.clone(),
                "trust_weight": trust_all,
                "best_score": proposal_scores[ar, base_idx],
            }

        if ablation_mode == "ours" and gate_mask is not None:
            active_mask = gate_mask.to(device=device, dtype=torch.bool)
        else:
            active_mask = torch.ones(B, device=device, dtype=torch.bool)

        out_traj = anchor.clone()
        out_energy = base_phys.clone()
        out_intervened = torch.zeros(B, device=device, dtype=torch.bool)
        out_best_score = proposal_scores[ar, base_idx].clone()

        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if act_idx.numel() == 0:
            return {
                "trajectory": out_traj,
                "intervened": out_intervened,
                "base_energy": base_phys,
                "final_energy": out_energy,
                "trust_weight": trust_all,
                "best_score": out_best_score,
            }

        # Slice active batch elements for efficient vectorized CEM
        a_anchor = anchor[act_idx]
        a_props = proposals[act_idx]
        a_pscores = proposal_scores[act_idx]
        a_bev = sem_bev[act_idx]
        a_trust = trust_all[act_idx]
        a_prev = prev_traj_in_curr_ego[act_idx] if prev_traj_in_curr_ego is not None else None
        a_scorer = None
        if planner_scorer_fn is not None:
            if int(act_idx.numel()) == B:
                a_scorer = planner_scorer_fn
            else:
                def a_scorer(tr_sub: torch.Tensor) -> torch.Tensor:
                    # Evaluate active subset only if scorer is batch-independent; else expand
                    try:
                        return planner_scorer_fn(tr_sub)
                    except Exception:
                        full = anchor.unsqueeze(1).expand(B, tr_sub.shape[1], H, 3).clone()
                        full[act_idx] = tr_sub
                        return planner_scorer_fn(full)[act_idx]

        B_act = int(act_idx.numel())
        mu = torch.zeros((B_act, 6), device=device, dtype=dtype)
        init_stds = torch.tensor(
            [cfg.init_std_lon] * 3 + [cfg.init_std_lat] * 3, device=device, dtype=dtype
        ).view(1, 6).expand(B_act, 6).clone()
        std = init_stds

        gen = torch.Generator(device=device.type if device.type in ("cpu", "cuda") else "cpu")
        gen.manual_seed(int(seed))

        # Anchor baseline objective on active elements
        anchor_obj, anchor_phys = self._eval_candidates(
            a_anchor.unsqueeze(1), a_anchor, a_props, a_pscores, a_bev, bev_cfg, a_trust, ablation_mode, a_scorer, a_prev
        )
        anchor_obj = anchor_obj[:, 0]
        anchor_phys = anchor_phys[:, 0]

        best_seen_obj = anchor_obj.clone()
        best_seen_phys = anchor_phys.clone()
        best_seen_traj = a_anchor.clone()

        # Project existing proposals into 6D polynomial space so iteration 0 seeds elite distribution cleanly
        basis = _polynomial_basis(H, device, dtype)  # (H, 3)
        basis_pinv = torch.linalg.pinv(basis)  # (3, H)
        delta_p = a_props[..., :2] - a_anchor[:, None, :, :2]  # (B_act, M, H, 2)
        ay = a_anchor[:, None, :, 2]
        d_lon_p = delta_p[..., 0] * torch.cos(ay) + delta_p[..., 1] * torch.sin(ay)
        d_lat_p = -delta_p[..., 0] * torch.sin(ay) + delta_p[..., 1] * torch.cos(ay)
        z_props = torch.cat(
            [torch.einsum("dh,bmh->bmd", basis_pinv, d_lon_p), torch.einsum("dh,bmh->bmd", basis_pinv, d_lat_p)],
            dim=-1,
        )  # (B_act, M, 6)

        n_elites = max(2, min(cfg.num_elites, cfg.num_samples))
        for it in range(max(1, cfg.num_iterations)):
            eps = torch.randn((B_act, cfg.num_samples, 6), generator=gen, device=gen.device, dtype=dtype).to(device)
            z_cem = mu.unsqueeze(1) + eps * std.unsqueeze(1)
            cem_trajs = _apply_smooth_residual_basis(
                a_anchor, z_cem, max_lon_dev=cfg.max_lon_dev, max_lat_dev=cfg.max_lat_dev
            )

            if it == 0:
                pool_z = torch.cat([z_props, z_cem], dim=1)
                pool_trajs = torch.cat([a_props, cem_trajs], dim=1)
            else:
                pool_z = z_cem
                pool_trajs = cem_trajs

            pool_obj, pool_phys = self._eval_candidates(
                pool_trajs, a_anchor, a_props, a_pscores, a_bev, bev_cfg, a_trust, ablation_mode, a_scorer, a_prev
            )

            top_vals, top_idx = torch.topk(pool_obj, k=n_elites, dim=-1)
            elite_z = torch.gather(pool_z, 1, top_idx.unsqueeze(-1).expand(B_act, n_elites, 6))
            new_mu = elite_z.mean(dim=1)
            new_std = elite_z.std(dim=1, unbiased=False).clamp(min=cfg.min_std, max=2.5 * cfg.init_std_lon)
            mu = cfg.momentum * mu + (1.0 - cfg.momentum) * new_mu
            std = cfg.momentum * std + (1.0 - cfg.momentum) * new_std

            iter_best_obj = top_vals[:, 0]
            iter_best_idx = top_idx[:, 0]
            ar_act = torch.arange(B_act, device=device)
            iter_best_traj = pool_trajs[ar_act, iter_best_idx]
            iter_best_phys = pool_phys[ar_act, iter_best_idx]

            improved = iter_best_obj > best_seen_obj
            best_seen_obj = torch.where(improved, iter_best_obj, best_seen_obj)
            best_seen_phys = torch.where(improved, iter_best_phys, best_seen_phys)
            best_seen_traj = torch.where(improved.view(B_act, 1, 1), iter_best_traj, best_seen_traj)

        # Evaluate final CEM mean trajectory alongside best_seen
        mu_traj = _apply_smooth_residual_basis(
            a_anchor, mu.unsqueeze(1), max_lon_dev=cfg.max_lon_dev, max_lat_dev=cfg.max_lat_dev
        )
        mu_obj, mu_phys = self._eval_candidates(
            mu_traj, a_anchor, a_props, a_pscores, a_bev, bev_cfg, a_trust, ablation_mode, a_scorer, a_prev
        )
        use_mu = mu_obj[:, 0] > best_seen_obj
        cand_final_obj = torch.where(use_mu, mu_obj[:, 0], best_seen_obj)
        cand_final_phys = torch.where(use_mu, mu_phys[:, 0], best_seen_phys)
        cand_final_traj = torch.where(use_mu.view(B_act, 1, 1), mu_traj[:, 0], best_seen_traj)

        if cfg.vote:
            accept = cand_final_obj > (anchor_obj + 1e-5)
            if ablation_mode in ("ours", "unconditional_sem3d"):
                accept = accept & (cand_final_phys <= anchor_phys + 0.05)
        else:
            accept = torch.ones(B_act, device=device, dtype=torch.bool)

        chosen_traj = torch.where(accept.view(B_act, 1, 1), cand_final_traj, a_anchor)
        chosen_phys = torch.where(accept, cand_final_phys, anchor_phys)
        chosen_obj = torch.where(accept, cand_final_obj, anchor_obj)

        out_traj[act_idx] = chosen_traj
        out_energy[act_idx] = chosen_phys
        out_intervened[act_idx] = accept
        out_best_score[act_idx] = chosen_obj

        return {
            "trajectory": out_traj,
            "intervened": out_intervened,
            "base_energy": base_phys,
            "final_energy": out_energy,
            "trust_weight": trust_all,
            "best_score": out_best_score,
        }
