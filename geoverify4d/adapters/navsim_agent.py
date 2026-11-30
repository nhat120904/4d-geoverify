"""Official NAVSIM v2 AbstractAgent plug-in adapter for 4D-GeoVerify v2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.encoders.backbones import (
    MetricDepthWrapper,
    build_visual_encoder,
    resolve_device,
)
from geoverify4d.geometry.lifting import (
    compute_multiview_visibility_mask,
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
)
from geoverify4d.models.forecaster_4d import GeoForecaster4D
from geoverify4d.models.verifier import GeoEnergyVerifier4D
from geoverify4d.planners.proposals import (
    AnchorVocabularyProposalGenerator,
    BaseImitationScorer,
    MultimodalSplineProposalGenerator,
)

try:  # Official autonomousvision/navsim devkit classes when installed
    from navsim.agents.abstract_agent import AbstractAgent
    from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
except ImportError:  # Lightweight standalone fallback for local tests without nuplan-devkit

    @dataclass
    class TrajectorySampling:  # type: ignore[no-redef]
        time_horizon: float = 4.0
        interval_length: float = 0.5

    @dataclass
    class SensorConfig:  # type: ignore[no-redef]
        cam_f0: Any = True
        cam_l0: Any = True
        cam_l1: Any = False
        cam_l2: Any = False
        cam_r0: Any = True
        cam_r1: Any = False
        cam_r2: Any = False
        cam_b0: Any = False
        lidar_pc: Any = False

        @classmethod
        def build_no_sensors(cls) -> "SensorConfig":
            return cls(False, False, False, False, False, False, False, False, False)

    @dataclass
    class Trajectory:  # type: ignore[no-redef]
        poses: np.ndarray
        trajectory_sampling: Any = None

    AgentInput = Any  # type: ignore[misc, assignment]

    class AbstractAgent(torch.nn.Module):  # type: ignore[no-redef]
        def __init__(
            self,
            trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4.0, interval_length=0.5),
            requires_scene: bool = False,
        ) -> None:
            super().__init__()
            self.requires_scene = requires_scene
            self._trajectory_sampling = trajectory_sampling

        def name(self) -> str:
            raise NotImplementedError

        def initialize(self) -> None:
            raise NotImplementedError

        def get_sensor_config(self) -> SensorConfig:
            raise NotImplementedError

        def compute_trajectory(self, agent_input: Any) -> Trajectory:
            raise NotImplementedError


def _extract_cam_transform(cam: Any, default_lidar_z: float = 1.80) -> np.ndarray:
    """Build 4x4 T_cam_to_ego matrix from NAVSIM Camera dataclass."""
    T = np.eye(4, dtype=np.float32)
    rot = getattr(cam, "sensor2ego_rotation", None)
    trans = getattr(cam, "sensor2ego_translation", None)
    if rot is not None and trans is not None:
        T[:3, :3] = np.asarray(rot, dtype=np.float32)
        T[:3, 3] = np.asarray(trans, dtype=np.float32)
        return T

    rot_l = getattr(cam, "sensor2lidar_rotation", None)
    trans_l = getattr(cam, "sensor2lidar_translation", None)
    if rot_l is not None and trans_l is not None:
        T[:3, :3] = np.asarray(rot_l, dtype=np.float32)
        t = np.asarray(trans_l, dtype=np.float32).copy()
        # NAVSIM sensor2lidar_translation is relative to LiDAR (~1.8m above ground)
        if t[2] < 0.5:
            t[2] += default_lidar_z
        T[:3, 3] = t
        return T

    # Fallback upright forward-facing camera pose
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    T[:3, 3] = np.array([1.6, 0.0, 1.5], dtype=np.float32)
    return T


def _to_pil(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _extract_command_and_kinematics(ego_statuses: Sequence[Any], dt: float = 0.5) -> Tuple[torch.Tensor, int]:
    """Convert NAVSIM EgoStatus history into (1, T_hist, 5) ego_kin and command index."""
    poses = []
    rows = []
    has_explicit_yaw_rate = False
    for st in ego_statuses:
        vel = np.asarray(getattr(st, "ego_velocity", [0.0, 0.0]), dtype=np.float32)
        acc = np.asarray(getattr(st, "ego_acceleration", [0.0, 0.0]), dtype=np.float32)
        pose = getattr(st, "ego_pose", None)
        if pose is not None:
            p_arr = np.asarray(pose, dtype=np.float32).reshape(-1)
            poses.append([float(p_arr[0]), float(p_arr[1]), float(p_arr[2])] if p_arr.size >= 3 else [0.0, 0.0, 0.0])
        else:
            poses.append([0.0, 0.0, 0.0])
        yr_attr = getattr(st, "ego_yaw_rate", None)
        if yr_attr is not None:
            has_explicit_yaw_rate = True
            yaw_rate = float(yr_attr)
        else:
            yaw_rate = 0.0
        rows.append([float(vel[0]), float(vel[1]), float(acc[0]), float(acc[1]), yaw_rate])

    if not has_explicit_yaw_rate and len(poses) >= 2 and dt > 0.0:
        poses_arr = np.asarray(poses, dtype=np.float32)
        dh = poses_arr[1:, 2] - poses_arr[:-1, 2]
        dh_wrapped = np.arctan2(np.sin(dh), np.cos(dh)) / float(dt)
        rows[0][4] = float(dh_wrapped[0])
        for i in range(1, len(rows)):
            rows[i][4] = float(dh_wrapped[i - 1])

    ego_kin = torch.tensor(rows, dtype=torch.float32).unsqueeze(0)  # (1, T_hist, 5)

    dc = getattr(ego_statuses[-1], "driving_command", None)
    cmd = 0
    if dc is not None:
        dc_arr = np.asarray(dc).reshape(-1)
        if dc_arr.size >= 3:
            # NAVSIM one-hot driving_command: [left, straight, right, unknown]
            if dc_arr[0] > 0.5:
                cmd = 1
            elif dc_arr[2] > 0.5:
                cmd = 2
            else:
                cmd = 0
        elif dc_arr.size == 1:
            cmd = int(dc_arr[0]) % 3
    return ego_kin, cmd


def _adapt_horizon_state_dict(
    forecaster: GeoForecaster4D,
    verifier: GeoEnergyVerifier4D,
    f_state: dict,
    v_state: dict,
) -> None:
    """Load checkpoint weights while smoothly interpolating temporal horizon embeddings if needed."""
    f_state = dict(f_state)
    v_state = dict(v_state)

    if "horizon_emb" in f_state and f_state["horizon_emb"].shape != forecaster.horizon_emb.shape:
        src = f_state["horizon_emb"].squeeze(-1).squeeze(-1).T.unsqueeze(0)  # (1, D, H_src)
        tgt_h = forecaster.horizon_emb.shape[0]
        dst = F.interpolate(src, size=tgt_h, mode="linear", align_corners=False)
        f_state["horizon_emb"] = dst.squeeze(0).T.unsqueeze(-1).unsqueeze(-1)

    if (
        hasattr(forecaster, "res_horizon_emb")
        and "res_horizon_emb" in f_state
        and f_state["res_horizon_emb"].shape != forecaster.res_horizon_emb.shape
    ):
        src = f_state["res_horizon_emb"].squeeze(-1).squeeze(-1).T.unsqueeze(0)
        tgt_h = forecaster.res_horizon_emb.shape[0]
        dst = F.interpolate(src, size=tgt_h, mode="linear", align_corners=False)
        f_state["res_horizon_emb"] = dst.squeeze(0).T.unsqueeze(-1).unsqueeze(-1)

    if "step_pos" in v_state and v_state["step_pos"].shape != verifier.step_pos.shape:
        src = v_state["step_pos"].squeeze(0).squeeze(0).T.unsqueeze(0)  # (1, D, H_src)
        tgt_h = verifier.step_pos.shape[2]
        dst = F.interpolate(src, size=tgt_h, mode="linear", align_corners=False)
        v_state["step_pos"] = dst.squeeze(0).T.unsqueeze(0).unsqueeze(0)

    forecaster.load_state_dict(f_state, strict=False)
    verifier.load_state_dict(v_state, strict=False)


class GeoVerify4DNavsimAgent(AbstractAgent):
    """Plug-and-play NAVSIM v2 / navhard trajectory verifier and planner agent."""

    def __init__(
        self,
        config_path: str = "configs/navsim_v2.yaml",
        checkpoint_path: Optional[str] = None,
        anchor_vocab_path: Optional[str] = None,
        external_proposal_fn: Optional[Callable[[Any], Tuple[np.ndarray, Optional[np.ndarray]]]] = None,
        device: str = "auto",
        use_mock_encoders: bool = False,
        trajectory_sampling: Optional[TrajectorySampling] = None,
    ) -> None:
        cfg = GeoVerifyConfig.from_yaml(config_path)
        ts = trajectory_sampling or TrajectorySampling(
            time_horizon=float(cfg.encoder.future_horizon) * 0.5,
            interval_length=0.5,
        )
        super().__init__(trajectory_sampling=ts, requires_scene=False)
        self.cfg = cfg
        self.checkpoint_path = checkpoint_path
        self.anchor_vocab_path = anchor_vocab_path
        self.external_proposal_fn = external_proposal_fn
        self.device_str = device
        self.use_mock_encoders = use_mock_encoders

        self.device: Optional[torch.device] = None
        self.vis_encoder: Any = None
        self.depth_encoder: Any = None
        self.forecaster: Optional[GeoForecaster4D] = None
        self.verifier: Optional[GeoEnergyVerifier4D] = None
        self.base_scorer: Optional[BaseImitationScorer] = None
        self.proposal_gen: Any = None
        self._initialized = False

    def name(self) -> str:
        return "geoverify4d_v2_agent"

    def get_sensor_config(self) -> SensorConfig:
        hist_indices = list(range(self.cfg.encoder.num_history_frames))
        return SensorConfig(
            cam_f0=hist_indices,
            cam_l0=hist_indices,
            cam_l1=False,
            cam_l2=False,
            cam_r0=hist_indices,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=False,
        )

    def initialize(self) -> None:
        self.device = resolve_device(self.device_str)
        vis_dim = self.cfg.encoder.visual_dim
        if self.use_mock_encoders:
            vis_dim = 128
        else:
            self.vis_encoder = build_visual_encoder(
                backend=self.cfg.encoder.visual_backend,
                model_id=self.cfg.encoder.visual_model_id,
                device=self.device_str,
                patch_grid=self.cfg.encoder.patch_grid,
            )
            vis_dim = self.vis_encoder.embed_dim
            self.depth_encoder = MetricDepthWrapper(
                model_id=self.cfg.encoder.depth_model_id,
                device=self.device_str,
            )

        H = self.cfg.encoder.future_horizon
        self.forecaster = GeoForecaster4D(
            bev_cfg=self.cfg.bev,
            model_cfg=self.cfg.model,
            visual_dim=vis_dim,
            horizon=H,
            num_cams=len(self.cfg.bev.front_cameras),
        ).to(self.device)
        self.verifier = GeoEnergyVerifier4D(
            bev_cfg=self.cfg.bev,
            model_cfg=self.cfg.model,
            visual_dim=vis_dim,
            horizon=H,
        ).to(self.device)
        self.base_scorer = BaseImitationScorer(d_model=self.cfg.model.d_model, horizon=H).to(self.device)

        if self.anchor_vocab_path and Path(self.anchor_vocab_path).exists():
            self.proposal_gen = AnchorVocabularyProposalGenerator(self.anchor_vocab_path)
        else:
            self.proposal_gen = MultimodalSplineProposalGenerator(
                horizon=H, num_proposals=self.cfg.train.num_proposals
            )

        if self.checkpoint_path and Path(self.checkpoint_path).exists():
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            _adapt_horizon_state_dict(
                self.forecaster,
                self.verifier,
                ckpt.get("forecaster", {}),
                ckpt.get("verifier", {}),
            )
            b_state = ckpt.get("base_scorer")
            if b_state is not None:
                try:
                    self.base_scorer.load_state_dict(b_state, strict=True)
                except RuntimeError:
                    # Horizon mismatch (e.g. 6-step nuScenes -> 8-step NAVSIM): keep fresh base scorer
                    pass

        self.forecaster.eval()
        self.verifier.eval()
        self.base_scorer.eval()
        self._initialized = True

    def _encode_inputs(
        self, agent_input: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract V-JEPA 2 tokens + calibrated 3-camera t=0 BEV & visibility mask."""
        assert self.device is not None
        cameras_hist = agent_input.cameras
        T_req = self.cfg.encoder.num_history_frames
        if len(cameras_hist) < T_req:
            pad = [cameras_hist[0]] * (T_req - len(cameras_hist))
            cameras_hist = pad + list(cameras_hist)
        else:
            cameras_hist = list(cameras_hist[-T_req:])

        cam_attrs = ("cam_l0", "cam_f0", "cam_r0")
        if self.use_mock_encoders:
            hp, wp = self.cfg.encoder.patch_grid
            vis_tokens = torch.zeros(1, len(cam_attrs), 2, hp, wp, 128, device=self.device)
            bev_t0 = torch.zeros(1, 2, self.cfg.bev.nx, self.cfg.bev.ny, device=self.device)
            vis_t0 = torch.ones(1, 1, self.cfg.bev.nx, self.cfg.bev.ny, device=self.device)
            return vis_tokens, bev_t0, vis_t0

        clips: List[List[Image.Image]] = []
        t0_imgs: List[Image.Image] = []
        Ks: List[np.ndarray] = []
        T_c2es: List[np.ndarray] = []
        hws: List[Tuple[int, int]] = []

        for attr in cam_attrs:
            clip = [_to_pil(getattr(frame, attr).image) for frame in cameras_hist]
            clips.append(clip)

            cam_t0 = getattr(cameras_hist[-1], attr)
            pil_t0 = clip[-1]
            t0_imgs.append(pil_t0)
            Ks.append(np.asarray(cam_t0.intrinsics, dtype=np.float32))
            T_c2es.append(_extract_cam_transform(cam_t0))
            w, h = pil_t0.size
            hws.append((h, w))

        vis_tokens = self.vis_encoder.encode_clips(clips).unsqueeze(0).to(self.device)
        depths = self.depth_encoder.estimate_depths(t0_imgs)
        pts_ego, _ = lift_multiview_depth_to_ego_points(
            depths,
            Ks,
            T_c2es,
            min_depth=self.cfg.bev.min_depth,
            max_depth=self.cfg.bev.max_depth,
            stride=3,
            calibrate_ground=True,
        )
        bev_np, _ = splat_points_to_height_stratified_bev(pts_ego, self.cfg.bev)
        vis_np = compute_multiview_visibility_mask(
            self.cfg.bev, Ks, T_c2es, hws, obs_bev_ref=bev_np[0]
        )
        bev_t0 = torch.from_numpy(bev_np).unsqueeze(0).to(self.device)
        vis_t0 = torch.from_numpy(vis_np).unsqueeze(0).unsqueeze(0).to(self.device)
        return vis_tokens, bev_t0, vis_t0

    @torch.inference_mode()
    def compute_trajectory(self, agent_input: Any) -> Trajectory:
        if not self._initialized:
            self.initialize()
        assert self.device is not None
        assert self.forecaster is not None and self.verifier is not None and self.base_scorer is not None

        ego_kin, cmd_idx = _extract_command_and_kinematics(agent_input.ego_statuses)
        ego_kin = ego_kin.to(self.device)
        command = torch.tensor([cmd_idx], dtype=torch.long, device=self.device)

        vis_tokens, bev_t0, vis_t0 = self._encode_inputs(agent_input)

        if self.external_proposal_fn is not None:
            ext_props, ext_scores = self.external_proposal_fn(agent_input)
            proposals = torch.as_tensor(ext_props, dtype=torch.float32, device=self.device)
            if proposals.ndim == 3:
                proposals = proposals.unsqueeze(0)
            if ext_scores is not None:
                base_scores = torch.as_tensor(ext_scores, dtype=torch.float32, device=self.device)
                if base_scores.ndim == 1:
                    base_scores = base_scores.unsqueeze(0)
            else:
                base_scores = torch.zeros(1, proposals.shape[1], dtype=torch.float32, device=self.device)
        else:
            proposals = self.proposal_gen.generate(ego_kin)
            base_scores = self.base_scorer(proposals, ego_kin, command)

        f_out = self.forecaster(vis_tokens, bev_t0, vis_t0, ego_kin)
        v_out = self.verifier(proposals, base_scores, f_out["probs"], f_out["vis_flat"], command)
        best_idx = int(v_out["total_scores"][0].argmax().item())
        best_poses = proposals[0, best_idx].detach().cpu().numpy().astype(np.float32)
        return Trajectory(best_poses, self._trajectory_sampling)
