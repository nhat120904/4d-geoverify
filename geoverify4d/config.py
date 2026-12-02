"""Configuration dataclasses and YAML loader for GeoVerify."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Tuple

import yaml


@dataclass
class BEVConfig:
    """Height-stratified BEV grid and ego footprint configuration.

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
    """Frozen foundation metric depth and semantic segmentation encoder configuration."""

    depth_model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
    semantic_model_id: str = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
    visual_dim: int = 1024
    num_history_frames: int = 4
    future_horizon: int = 8


@dataclass
class ModelConfig:
    """Physics/semantic geometric verifier energy weights."""

    lambda_obs: float = 2.0
    lambda_road: float = 1.0
    lambda_sem: float = 0.0
    calibrate_weights: bool = False


def _filter_dataclass_kwargs(dc_cls, raw: dict) -> dict:
    valid = {f.name for f in fields(dc_cls)}
    return {k: v for k, v in raw.items() if k in valid}


@dataclass
class GeoVerifyConfig:
    """Top-level configuration container."""

    bev: BEVConfig = field(default_factory=BEVConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GeoVerifyConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        bev_raw = _filter_dataclass_kwargs(BEVConfig, dict(raw.get("bev", {})))
        if "front_cameras" in bev_raw:
            bev_raw["front_cameras"] = tuple(bev_raw["front_cameras"])

        enc_raw = _filter_dataclass_kwargs(EncoderConfig, dict(raw.get("encoder", {})))
        model_raw = _filter_dataclass_kwargs(ModelConfig, dict(raw.get("model", {})))

        return cls(
            bev=BEVConfig(**bev_raw),
            encoder=EncoderConfig(**enc_raw),
            model=ModelConfig(**model_raw),
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["bev"]["front_cameras"] = list(self.bev.front_cameras)
        return data

    def save_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
