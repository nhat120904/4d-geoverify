"""Synthetic dynamic-traffic dataset for rapid local verification and ablation testing."""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from geoverify4d.config import BEVConfig
from geoverify4d.geometry.lifting import check_obb_collision_sat


class SyntheticDynamicTrafficDataset(Dataset):
    """Generates dynamic multi-agent driving scenes where t=0 static depth is insufficient.

    Each scene contains:
      - Curved or straight drivable road corridor (Ground channel = 1, off-road = 0).
      - 2-3 moving vehicles (cut-in, crossing, or lead-braking) whose positions shift
        across tau = 1..H so static t=0 obstacles diverge from future t+tau obstacles.
      - Partial visibility masks and simulated visual tokens encoding obstacle kinematics + lane cues.
      - Safe expert trajectory maintaining forward progress while avoiding dynamic agents.
    """

    def __init__(
        self,
        num_samples: int = 240,
        split: str = "train",
        bev_cfg: BEVConfig | None = None,
        horizon: int = 6,
        visual_dim: int = 128,
        seed: int = 42,
    ) -> None:
        self.bev_cfg = bev_cfg or BEVConfig()
        self.horizon = horizon
        self.visual_dim = visual_dim
        self.dt = 0.5

        split_offset = 0 if split == "train" else 10_000
        rng = np.random.default_rng(seed + split_offset)

        xs = self.bev_cfg.x_min + (np.arange(self.bev_cfg.nx, dtype=np.float32) + 0.5) * self.bev_cfg.resolution
        ys = self.bev_cfg.y_min + (np.arange(self.bev_cfg.ny, dtype=np.float32) + 0.5) * self.bev_cfg.resolution
        self.gx, self.gy = np.meshgrid(xs, ys, indexing="ij")

        self.samples: List[dict] = [self._generate_one(rng, idx) for idx in range(num_samples)]

    def _rasterize_box(self, grid: np.ndarray, cx: float, cy: float, yaw: float, length: float, width: float) -> None:
        dx = self.gx - cx
        dy = self.gy - cy
        c, s = math.cos(yaw), math.sin(yaw)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        mask = (np.abs(lx) <= 0.5 * length) & (np.abs(ly) <= 0.5 * width)
        grid[mask] = 1.0

    def _generate_one(self, rng: np.random.Generator, idx: int) -> dict:
        nx, ny = self.bev_cfg.nx, self.bev_cfg.ny
        H = self.horizon

        # Road geometry: mild curve y_road(x) = kappa * x^2
        cmd = int(rng.choice([0, 1, 2], p=[0.5, 0.25, 0.25]))
        if cmd == 0:
            kappa = float(rng.uniform(-0.003, 0.003))
        elif cmd == 1:
            kappa = float(rng.uniform(0.006, 0.012))
        else:
            kappa = float(rng.uniform(-0.012, -0.006))

        road_half_w = float(rng.uniform(4.2, 5.2))
        y_center = kappa * np.maximum(self.gx, 0.0) ** 2
        gnd_base = (np.abs(self.gy - y_center) <= road_half_w).astype(np.float32)

        # Ego initial speed
        v0 = float(rng.uniform(6.0, 9.5))

        # Spawn 2 dynamic vehicles:
        # Agent 0: Crossing or cut-in vehicle that is OUTSIDE the ego lane at t=0,
        #          entering the lane at tau = 2..4 (1.0s..2.0s)!
        #          Crucially: Static 3D (t=0) sees the lane empty and crashes!
        side = float(rng.choice([-1.0, 1.0]))
        x0_dyn = float(rng.uniform(11.0, 17.5))
        y0_dyn = float(kappa * (x0_dyn ** 2) + side * rng.uniform(3.2, 4.4))
        vy_dyn = -side * float(rng.uniform(2.0, 3.0))
        vx_dyn = float(rng.uniform(0.0, 2.2))
        yaw_dyn = math.atan2(vy_dyn, max(vx_dyn, 0.3))

        # Agent 1: Slower lead vehicle ahead in same or adjacent lane
        lane_off_1 = float(rng.choice([-2.8, 0.0, 2.8]))
        x1_dyn = float(rng.uniform(16.0, 24.0))
        vx1_dyn = float(rng.uniform(2.0, 4.5))

        agents = []
        for t in range(H + 1):  # t=0 (present) plus t=1..H (future)
            tau = t * self.dt
            ax0 = x0_dyn + vx_dyn * tau
            ay0 = y0_dyn + vy_dyn * tau
            ax1 = x1_dyn + vx1_dyn * tau
            ay1 = kappa * (max(ax1, 0.0) ** 2) + lane_off_1
            yaw1 = math.atan(2.0 * kappa * max(ax1, 0.0))
            agents.append(
                [
                    [ax0, ay0, yaw_dyn, 4.4, 1.9],
                    [ax1, ay1, yaw1, 4.6, 2.0],
                ]
            )

        # Build BEV grids for t=0 and t=1..H
        bev_all = np.zeros((H + 1, 2, nx, ny), dtype=np.float32)
        vis_all = np.zeros((H + 1, 1, nx, ny), dtype=np.float32)
        for t in range(H + 1):
            obs = np.zeros((nx, ny), dtype=np.float32)
            for box in agents[t]:
                self._rasterize_box(obs, *box)
            bev_all[t, 0] = obs
            bev_all[t, 1] = gnd_base
            # Front 160-deg visibility cone from ego pose at step t
            ego_x_approx = v0 * t * self.dt * 0.7
            dx = self.gx - ego_x_approx
            dy = self.gy - kappa * (ego_x_approx ** 2)
            ang = np.abs(np.arctan2(dy, dx))
            dist = np.hypot(dx, dy)
            vis_all[t, 0] = ((dist >= 1.5) & (dist <= 34.0) & (ang <= math.radians(82))).astype(np.float32)

        # Find a kinematically smooth, collision-free expert trajectory along the road
        expert_traj = self._solve_safe_expert(v0, kappa, road_half_w, agents[1:], rng)

        # Ego kinematic history (4, 5)
        ego_kin = np.zeros((4, 5), dtype=np.float32)
        ego_kin[:, 0] = v0
        ego_kin[:, 4] = 2.0 * kappa * v0

        # Build informative visual tokens (N_cam=3, T_tok=2, Hp=8, Wp=8, D)
        # Encodes future occupancy cues + road curvature so GeoForecaster4D can predict dynamic motion
        vis_tokens = self._encode_synthetic_visual_tokens(
            bev_all[1:, 0], gnd_base, agents[0], agents[1:], kappa, cmd, rng
        )
        z_fut_pooled = np.zeros((H, self.visual_dim), dtype=np.float32)
        for t in range(H):
            z_fut_pooled[t] = vis_tokens[:, min(1, vis_tokens.shape[1] - 1)].mean(axis=(0, 1, 2))
            z_fut_pooled[t, :10] = np.array(
                [
                    agents[t + 1][0][0] / 35.0,
                    agents[t + 1][0][1] / 20.0,
                    agents[t + 1][1][0] / 35.0,
                    agents[t + 1][1][1] / 20.0,
                    kappa * 50.0,
                    float(cmd == 1),
                    float(cmd == 2),
                    v0 / 15.0,
                    float(t + 1) / H,
                    1.0,
                ],
                dtype=np.float32,
            )

        return {
            "vis_tokens": torch.from_numpy(vis_tokens),
            "z_fut_pooled": torch.from_numpy(z_fut_pooled),
            "bev_t0": torch.from_numpy(bev_all[0]),
            "vis_t0": torch.from_numpy(vis_all[0]),
            "bev_future": torch.from_numpy(bev_all[1:]),
            "vis_future": torch.from_numpy(vis_all[1:]),
            "ego_kin": torch.from_numpy(ego_kin),
            "expert_traj": torch.from_numpy(expert_traj),
            "command": cmd,
            "gt_boxes": agents[1:],
            "sample_id": f"syn_{idx:04d}",
        }

    def _solve_safe_expert(
        self,
        v0: float,
        kappa: float,
        road_half_w: float,
        gt_boxes_fut: List[List[List[float]]],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Pick a smooth, collision-free, on-road trajectory with high progress."""
        H = self.horizon
        best_traj = None
        best_score = -1e9

        for speed_scale in (1.0, 0.85, 0.7, 0.55, 1.15, 0.4):
            for lat_shift in (0.0, 1.4, -1.4, 2.3, -2.3):
                traj = np.zeros((H, 3), dtype=np.float32)
                x = 0.0
                for t in range(H):
                    tau = (t + 1) * self.dt
                    x = v0 * speed_scale * tau
                    blend = min(1.0, tau / 2.0)
                    y = kappa * (x ** 2) + lat_shift * blend
                    dy_dx = 2.0 * kappa * x + (lat_shift / 2.0 if tau < 2.0 else 0.0) / max(v0 * speed_scale, 1.0)
                    yaw = math.atan(dy_dx)
                    traj[t] = [x, y, yaw]

                off_road = np.any(np.abs(traj[:, 1] - kappa * (traj[:, 0] ** 2)) > road_half_w - 1.2)
                if off_road:
                    continue
                coll = check_obb_collision_sat(
                    traj,
                    gt_boxes_fut,
                    ego_length=self.bev_cfg.ego_length,
                    ego_width=self.bev_cfg.ego_width,
                )
                if np.any(coll):
                    continue
                score = float(traj[-1, 0]) - 0.15 * abs(lat_shift)
                if score > best_score:
                    best_score = score
                    best_traj = traj

        if best_traj is None:
            # Fallback emergency deceleration along lane center
            best_traj = np.zeros((H, 3), dtype=np.float32)
            for t in range(H):
                tau = (t + 1) * self.dt
                x = max(0.5, v0 * 0.25 * tau)
                y = kappa * (x ** 2)
                best_traj[t] = [x, y, math.atan(2.0 * kappa * x)]
        else:
            best_traj[:, :2] += rng.normal(0.0, 0.03, size=(H, 2)).astype(np.float32)
        return best_traj

    def _encode_synthetic_visual_tokens(
        self,
        obs_fut: np.ndarray,
        gnd_base: np.ndarray,
        agents_t0: List[List[float]],
        agents_fut: List[List[List[float]]],
        kappa: float,
        cmd: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Create structured multi-view visual tokens carrying agent motion & road geometry signals."""
        N_cam, T_tok, Hp, Wp, D = 3, 2, 8, 8, self.visual_dim
        tokens = rng.normal(0.0, 0.05, size=(N_cam, T_tok, Hp, Wp, D)).astype(np.float32)

        # Downsample future obstacle maps into first 6 channels of tokens across cameras
        obs_ds = torch.nn.functional.adaptive_avg_pool2d(
            torch.from_numpy(obs_fut).unsqueeze(1), (Hp, Wp)
        )[:, 0].numpy()  # (H, Hp, Wp)
        gnd_ds = torch.nn.functional.adaptive_avg_pool2d(
            torch.from_numpy(gnd_base)[None, None], (Hp, Wp)
        )[0, 0].numpy()

        for cam in range(N_cam):
            for tt in range(T_tok):
                tokens[cam, tt, :, :, : self.horizon] += np.transpose(obs_ds, (1, 2, 0)) * 2.5
                tokens[cam, tt, :, :, self.horizon] += gnd_ds * 2.0
                tokens[cam, tt, :, :, self.horizon + 1] += float(cam - 1)
                tokens[cam, tt, :, :, self.horizon + 2] += float(tt)
                tokens[cam, tt, :, :, self.horizon + 3] += kappa * 40.0
                tokens[cam, tt, :, :, self.horizon + 4 + cmd] += 1.5
                # Encode agent velocity & position hints
                a0_t0 = agents_t0[0]
                a0_tf = agents_fut[-1][0]
                tokens[cam, tt, :, :, self.horizon + 8 : self.horizon + 12] += np.array(
                    [
                        a0_t0[0] / 35.0,
                        a0_t0[1] / 20.0,
                        (a0_tf[0] - a0_t0[0]) / 10.0,
                        (a0_tf[1] - a0_t0[1]) / 10.0,
                    ],
                    dtype=np.float32,
                )
        return tokens

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]
