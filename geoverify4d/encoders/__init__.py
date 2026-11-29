"""Frozen foundation visual (V-JEPA 2 / DINOv2) and metric depth (Depth Anything V2) wrappers."""

from geoverify4d.encoders.backbones import (
    DINOv2EncoderWrapper,
    MetricDepthWrapper,
    VJEPA2EncoderWrapper,
    build_visual_encoder,
)

__all__ = [
    "VJEPA2EncoderWrapper",
    "DINOv2EncoderWrapper",
    "MetricDepthWrapper",
    "build_visual_encoder",
]
