"""Kinematic bicycle-lattice multimodal candidate generator & base imitation scorer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseProposalProvider(ABC):
    """Abstract interface so external planners (VAD, DiffusionDrive, ActWorld-JEPA) plug in cleanly."""

    @abstractmethod
    def generate(self, ego_kin: torch.Tensor) -> torch.Tensor:
        """Return candidate trajectories of shape (B, M, H, 3) [x, y, yaw]."""


class KinematicLatticeProposalGenerator(BaseProposalProvider):
    """Generates M diverse kinematically feasible bicycle-model trajectory proposals."""

    def __init__(self, horizon: int = 6, dt: float = 0.5, num_proposals: int = 64) -> None:
        self.horizon = horizon
        self.dt = dt
        self.num_proposals = num_proposals

        # Build an 8 x 8 lattice of (target_speed_scale/accel, steering_curvature) -> 64 modes
        n_v = 8
        n_k = max(1, num_proposals // n_v)
        self.speed_scales = torch.linspace(0.05, 1.35, n_v)
        # Curvatures (1/m): sharp right to sharp left + straight
        self.curvatures = torch.linspace(-0.085, 0.085, n_k)

    def generate(self, ego_kin: torch.Tensor) -> torch.Tensor:
        """Roll out bicycle kinematics conditioned on current ego speed.

        Args:
            ego_kin: (B, T_hist, 5) with ego_kin[:, -1, :2] = (vx, vy)
        Returns:
            trajectories: (B, M, H, 3)
        """
        B = ego_kin.shape[0]
        device = ego_kin.device
        dtype = ego_kin.dtype

        v_now = torch.norm(ego_kin[:, -1, :2], dim=-1).clamp(min=2.0, max=18.0)  # (B,)
        scales = self.speed_scales.to(device=device, dtype=dtype)
        curvs = self.curvatures.to(device=device, dtype=dtype)

        sg, kg = torch.meshgrid(scales, curvs, indexing="ij")
        sg_flat = sg.reshape(1, -1)  # (1, M)
        kg_flat = kg.reshape(1, -1)  # (1, M)
        M = sg_flat.shape[1]

        v_target = v_now.unsqueeze(1) * sg_flat  # (B, M)

        x = torch.zeros(B, M, device=device, dtype=dtype)
        y = torch.zeros(B, M, device=device, dtype=dtype)
        yaw = torch.zeros(B, M, device=device, dtype=dtype)
        v = v_now.unsqueeze(1).expand(B, M).clone()

        steps = []
        for t in range(self.horizon):
            # Smoothly blend speed toward v_target over horizon
            alpha = min(1.0, (t + 1) / max(self.horizon * 0.6, 1.0))
            v_step = (1.0 - alpha) * v + alpha * v_target
            # Curvature decays slightly at higher speeds for comfort
            yaw_rate = v_step * kg_flat
            yaw = yaw + yaw_rate * self.dt
            x = x + v_step * torch.cos(yaw) * self.dt
            y = y + v_step * torch.sin(yaw) * self.dt
            steps.append(torch.stack([x, y, yaw], dim=-1))

        return torch.stack(steps, dim=2)  # (B, M, H, 3)


class MultimodalSplineProposalGenerator(BaseProposalProvider):
    """Generates constant-curvature arcs plus quintic S-curve lane-change/evasive maneuvers."""

    def __init__(self, horizon: int = 8, dt: float = 0.5, num_proposals: int = 64) -> None:
        self.horizon = horizon
        self.dt = dt
        self.num_proposals = num_proposals

        n_arc = num_proposals // 2
        n_scurve = num_proposals - n_arc
        self.arc_gen = KinematicLatticeProposalGenerator(
            horizon=horizon, dt=dt, num_proposals=max(8, n_arc)
        )

        # Quintic S-curve lattice: speed scales x lateral offsets (m)
        n_v_s = 4
        n_lat = max(2, (n_scurve + n_v_s - 1) // n_v_s)
        self.scurve_speeds = torch.linspace(0.35, 1.25, n_v_s)
        # Non-zero lateral shifts (skip 0.0 already covered by arcs)
        half = n_lat // 2
        left = torch.linspace(1.6, 4.6, max(1, half))
        right = -torch.linspace(1.6, 4.6, max(1, n_lat - half))
        self.scurve_lats = torch.cat([right.flip(0), left], dim=0)
        self.n_scurve = n_scurve

    def generate(self, ego_kin: torch.Tensor) -> torch.Tensor:
        """Return (B, num_proposals, H, 3) combining turning arcs and S-curve lane changes."""
        B = ego_kin.shape[0]
        device = ego_kin.device
        dtype = ego_kin.dtype

        arcs = self.arc_gen.generate(ego_kin)[:, : self.num_proposals - self.n_scurve]

        v_now = torch.norm(ego_kin[:, -1, :2], dim=-1).clamp(min=2.0, max=18.0)  # (B,)
        sg, lg = torch.meshgrid(
            self.scurve_speeds.to(device=device, dtype=dtype),
            self.scurve_lats.to(device=device, dtype=dtype),
            indexing="ij",
        )
        sg_flat = sg.reshape(1, -1)[:, : self.n_scurve]  # (1, M_s)
        lg_flat = lg.reshape(1, -1)[:, : self.n_scurve]  # (1, M_s)
        M_s = sg_flat.shape[1]

        v_target = v_now.unsqueeze(1) * sg_flat  # (B, M_s)
        u = torch.linspace(1.0 / self.horizon, 1.0, self.horizon, device=device, dtype=dtype).view(1, 1, self.horizon)
        # Quintic polynomial s(u) = 10u^3 - 15u^4 + 6u^5 (zero lateral vel/acc at endpoints)
        s_u = 10.0 * u.pow(3) - 15.0 * u.pow(4) + 6.0 * u.pow(5)
        ds_du = 30.0 * u.pow(2) - 60.0 * u.pow(3) + 30.0 * u.pow(4)

        total_T = self.horizon * self.dt
        taus = torch.arange(1, self.horizon + 1, device=device, dtype=dtype).view(1, 1, self.horizon) * self.dt
        v_avg = 0.5 * (v_now.view(B, 1, 1) + v_target.unsqueeze(-1))
        xs = v_avg * taus  # (B, M_s, H)
        ys = (lg_flat.unsqueeze(-1) * s_u).expand(B, M_s, self.horizon)  # (B, M_s, H)

        dx_dt = v_avg.expand(B, M_s, self.horizon)
        dy_dt = (lg_flat.unsqueeze(-1) * ds_du / max(total_T, 1e-3)).expand(B, M_s, self.horizon)
        yaws = torch.atan2(dy_dt, dx_dt.clamp(min=0.5))

        scurves = torch.stack([xs, ys, yaws], dim=-1)  # (B, M_s, H, 3)
        combined = torch.cat([arcs, scurves], dim=1)
        if combined.shape[1] > self.num_proposals:
            combined = combined[:, : self.num_proposals]
        elif combined.shape[1] < self.num_proposals:
            pad = combined[:, -1:].expand(B, self.num_proposals - combined.shape[1], self.horizon, 3)
            combined = torch.cat([combined, pad], dim=1)
        return combined


def build_kmeans_vocabulary(trajectories: np.ndarray, num_anchors: int = 128, seed: int = 42) -> np.ndarray:
    """Cluster (N, H, 3) expert trajectories into (num_anchors, H, 3) k-means anchor modes."""
    from scipy.cluster.vq import kmeans2

    N, H, D = trajectories.shape
    k = min(num_anchors, N)
    flat = trajectories.reshape(N, H * D).astype(np.float32)
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(N, size=k, replace=False)
    centroids, _ = kmeans2(flat, flat[init_idx], minit="matrix", iter=30)
    return centroids.reshape(k, H, D).astype(np.float32)


class AnchorVocabularyProposalGenerator(BaseProposalProvider):
    """Loads a pre-clustered k-means trajectory vocabulary (M, H, 3) as candidate proposals."""

    def __init__(self, anchors: np.ndarray | torch.Tensor | str | Path) -> None:
        if isinstance(anchors, (str, Path)):
            p = Path(anchors)
            arr = np.load(p) if p.suffix == ".npy" else torch.load(p, map_location="cpu", weights_only=True)
            tensor = torch.as_tensor(arr, dtype=torch.float32)
        else:
            tensor = torch.as_tensor(anchors, dtype=torch.float32)
        if tensor.ndim != 3 or tensor.shape[-1] != 3:
            raise ValueError(f"Expected anchor shape (M, H, 3), got {tuple(tensor.shape)}")
        self.anchors = tensor

    def generate(self, ego_kin: torch.Tensor) -> torch.Tensor:
        B = ego_kin.shape[0]
        return self.anchors.to(device=ego_kin.device, dtype=ego_kin.dtype).unsqueeze(0).expand(B, -1, -1, -1).clone()


def generate_local_corridor_around_base(
    base_traj: torch.Tensor,
    prior_sigma: float = 2.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a 33-trajectory local S-curve + speed corridor around a base planner trajectory.

    Index 0 is the exact base trajectory (score = 0.0), preserving safe base planner behavior
    while providing smooth collision-avoidance lane shifts and speed modulations.

    Args:
        base_traj: (B, H, 3) or (H, 3) tensor [x, y, yaw]
    Returns:
        proposals:   (B, 33, H, 3)
        base_scores: (B, 33) Gaussian prior scores <= 0.0
    """
    if base_traj.ndim == 2:
        base_traj = base_traj.unsqueeze(0)
    B, H, _ = base_traj.shape
    device = base_traj.device
    dtype = base_traj.dtype

    u = torch.linspace(1.0 / H, 1.0, H, device=device, dtype=dtype).view(1, 1, H)
    s_u = 10.0 * u.pow(3) - 15.0 * u.pow(4) + 6.0 * u.pow(5)

    # Smooth longitudinal speed scales (<= 1.0 to avoid out-of-grid exploitation) x safe lateral S-curves + exact base = 33 modes
    speed_scales = (0.00, 0.20, 0.40, 0.60, 0.80, 1.00)
    lat_shifts = (-1.8, -1.0, 0.0, 1.0, 1.8)
    grid_pairs = [
        (sc, lat)
        for sc in speed_scales
        for lat in lat_shifts
        if not (abs(sc - 1.0) < 1e-4 and abs(lat) < 1e-4)
    ]
    extra_pairs = [(0.10, 0.0), (1.00, -0.5), (1.00, 0.5)]
    all_pairs = grid_pairs + extra_pairs  # 29 + 3 = 32 modified modes

    base_xy = base_traj[:, :, :2]  # (B, H, 2)
    base_yaw = base_traj[:, :, 2]  # (B, H)
    # Normal vector perpendicular to local heading at each waypoint
    cos_b = torch.cos(base_yaw)
    sin_b = torch.sin(base_yaw)
    nx = -sin_b
    ny = cos_b

    modes = [base_traj.unsqueeze(1)]
    tie_breaks = [0.0]
    for sc, lat in all_pairs[:32]:
        scaled_xy = base_xy * sc
        offset = (lat * s_u).squeeze(0).squeeze(0).view(1, H)  # (1, H)
        px = scaled_xy[..., 0] + offset * nx
        py = scaled_xy[..., 1] + offset * ny
        mod_xy = torch.stack([px, py], dim=-1)
        # Recompute smooth heading along modified path
        diffs = torch.zeros_like(mod_xy)
        diffs[:, 0] = mod_xy[:, 1] - mod_xy[:, 0] if H > 1 else mod_xy[:, 0]
        if H > 1:
            diffs[:, 1:] = mod_xy[:, 1:] - mod_xy[:, :-1]
        spd = torch.norm(diffs, dim=-1)
        new_yaw = torch.where(
            spd > 0.15,
            torch.atan2(diffs[..., 1], diffs[..., 0]),
            base_yaw,
        )
        modes.append(torch.stack([px, py, new_yaw], dim=-1).unsqueeze(1))
        tie_breaks.append(1e-3 * (abs(sc - 1.0) + abs(lat)))

    proposals = torch.cat(modes[:33], dim=1)  # (B, 33, H, 3)
    dx = proposals[..., 0] - base_xy[:, None, :, 0]
    dy = proposals[..., 1] - base_xy[:, None, :, 1]
    long_err = dx * cos_b.unsqueeze(1) + dy * sin_b.unsqueeze(1)
    lat_err = -dx * sin_b.unsqueeze(1) + dy * cos_b.unsqueeze(1)
    sq_asym = 0.6 * long_err.pow(2) + 2.0 * lat_err.pow(2)
    weighted_dist = torch.where(sq_asym > 1e-12, torch.sqrt(sq_asym.clamp(min=1e-12)), torch.zeros_like(sq_asym))
    tie_t = torch.tensor(tie_breaks[:33], device=device, dtype=dtype).view(1, -1)
    base_scores = -(weighted_dist.mean(dim=-1) / max(prior_sigma, 1e-3) + tie_t)
    base_scores[:, 0] = 0.0
    return proposals, base_scores


class BaseImitationScorer(nn.Module):
    """Lightweight base planner scorer trained purely with imitation (blind to 4D collisions).

    Simulates a standard open-loop E2E imitation base planner (like VAD/TransFuser/iPad)
    on top of which 4D-GeoVerify reranks candidate trajectories.
    """

    def __init__(self, d_model: int = 192, horizon: int = 6) -> None:
        super().__init__()
        self.cmd_emb = nn.Embedding(3, 32)
        self.kin_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        self.traj_mlp = nn.Sequential(
            nn.Linear(horizon * 3 + 64, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        trajectories: torch.Tensor,
        ego_kin: torch.Tensor,
        command: torch.Tensor,
    ) -> torch.Tensor:
        """Score candidate trajectories purely from ego kinematics + high-level command."""
        B, M, H, _ = trajectories.shape
        traj_flat = trajectories.reshape(B, M, H * 3) / 25.0
        cmd_f = self.cmd_emb(command).unsqueeze(1).expand(B, M, -1)
        kin_f = self.kin_mlp(ego_kin[:, -1, :]).unsqueeze(1).expand(B, M, -1)
        inp = torch.cat([traj_flat, cmd_f, kin_f], dim=-1)
        return self.traj_mlp(inp).squeeze(-1)  # (B, M)

    def imitation_loss(
        self,
        proposals: torch.Tensor,
        base_scores: torch.Tensor,
        expert_traj: torch.Tensor,
    ) -> torch.Tensor:
        """Soft cross-entropy toward the closest proposal to the expert trajectory."""
        dist = torch.norm(proposals[..., :2] - expert_traj.unsqueeze(1)[..., :2], dim=-1).mean(dim=-1)
        target_probs = F.softmax(-dist / 0.75, dim=-1)
        log_probs = F.log_softmax(base_scores, dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()
