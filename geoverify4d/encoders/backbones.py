"""Frozen foundation metric depth wrapper."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve compute device ('auto' -> cuda > mps > cpu)."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MetricDepthWrapper(nn.Module):
    """Frozen Depth Anything V2 Metric Outdoor depth estimator."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device: str = "auto",
    ) -> None:
        super().__init__()
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device_obj = resolve_device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id)
        self.model.to(self.device_obj)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def estimate_depths(
        self, images: Sequence[Image.Image], batch_size: int = 12
    ) -> list[np.ndarray]:
        """Estimate metric depth maps (in meters) at each image's native resolution."""
        rgb_imgs = [img.convert("RGB") for img in images]
        depths: list[np.ndarray] = []

        for start in range(0, len(rgb_imgs), max(1, batch_size)):
            chunk = rgb_imgs[start : start + batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device_obj) for k, v in inputs.items()}
            if self.device_obj.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)
            pred = outputs.predicted_depth.float().cpu()  # (N, Hd, Wd)

            for idx, img in enumerate(chunk):
                w, h = img.size
                d = F.interpolate(
                    pred[idx : idx + 1].unsqueeze(1),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy()
                depths.append(d.astype(np.float32))
        return depths
