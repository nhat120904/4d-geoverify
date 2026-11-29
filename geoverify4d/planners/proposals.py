"""Kinematic bicycle-lattice multimodal candidate generator & base imitation scorer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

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
