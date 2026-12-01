"""Configuration dataclasses and YAML loader for 4D-GeoVerify v2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Tuple

import yaml


@dataclass
class BEVConfig:
    """Height-stratified 4D BEV grid and ego footprint configuration.

    Coordinate frame follows standard right-handed ego convention:
    +x forward, +y left, +z up, ground plane at z = 0.
    """

    x_min: float = -5.0
    x_max: float = 35.0
    y_min: float = -20.0
    y_max: float = 20.0
    resolution: float = 0.5

    obs_z_min: float = 0.40
    obs_z_max: float = 2.50
    ground_z_min: float = -0.45
    ground_z_max: float = 0.35

    min_depth: float = 1.5
    max_depth: float = 35.0

    ego_length: float = 4.5
    ego_width: float = 2.0
    ego_center_offset_x: float = 0.0
    safety_margin: float = 0.35

    front_cameras: Tuple[str, ...] = (
        "CAM_FRONT_LEFT",
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
    )

    @property
    def nx(self) -> int:
        return int(round((self.x_max - self.x_min) / self.resolution))

    @property
    def ny(self) -> int:
        return int(round((self.y_max - self.y_min) / self.resolution))


@dataclass
class EncoderConfig:
    """Frozen foundation visual & metric depth encoder configuration."""

    visual_backend: str = "vjepa2"  # "vjepa2" | "dinov2"
    visual_model_id: str = "facebook/vjepa2-vitl-fpc64-256"
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
    visual_dim: int = 1024
    patch_grid: Tuple[int, int] = (8, 8)
    num_history_frames: int = 4
    future_horizon: int = 6  # 3.0s @ 2Hz for nuScenes; 8 for NAVSIM 4.0s


@dataclass
class ModelConfig:
    """Trainable 4D forecaster and factorized energy verifier configuration."""

    d_model: int = 192
    num_heads: int = 6
    num_layers: int = 3
    forecaster_mode: str = "full_4d"  # "full_4d" | "vjepa_only" | "static_3d"
    verifier_mode: str = "full_factorized"  # "base_only" | "semantic_2d_only" | "physics_only" | "full_factorized"

    lambda_obs: float = 2.0
    lambda_road: float = 1.0
    lambda_sem: float = 0.5
    sem_bound: float = 2.0
    calibrate_weights: bool = False


@dataclass
class TrainConfig:
    """Training and optimization hyperparameters."""

    batch_size: int = 8
    epochs: int = 12
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    num_workers: int = 0
    seed: int = 42

    w_4d_geo: float = 1.0
    w_cf: float = 1.0
    w_jepa: float = 0.5
    w_base_imitation: float = 0.5

    num_proposals: int = 64
    num_negatives: int = 12


@dataclass
class GeoVerifyConfig:
    """Top-level configuration container."""

    bev: BEVConfig = field(default_factory=BEVConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GeoVerifyConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        bev_raw = dict(raw.get("bev", {}))
        if "front_cameras" in bev_raw:
            bev_raw["front_cameras"] = tuple(bev_raw["front_cameras"])

        enc_raw = dict(raw.get("encoder", {}))
        if "patch_grid" in enc_raw:
            enc_raw["patch_grid"] = tuple(enc_raw["patch_grid"])

        return cls(
            bev=BEVConfig(**bev_raw),
            encoder=EncoderConfig(**enc_raw),
            model=ModelConfig(**raw.get("model", {})),
            train=TrainConfig(**raw.get("train", {})),
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["bev"]["front_cameras"] = list(self.bev.front_cameras)
        data["encoder"]["patch_grid"] = list(self.encoder.patch_grid)
        return data

    def save_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
