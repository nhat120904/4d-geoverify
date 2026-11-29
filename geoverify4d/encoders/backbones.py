"""Frozen foundation visual and metric depth encoders for offline caching."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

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


class VJEPA2EncoderWrapper(nn.Module):
    """Frozen V-JEPA 2 visual encoder wrapper returning compact spatiotemporal patch tokens."""

    def __init__(
        self,
        model_id: str = "facebook/vjepa2-vitl-fpc64-256",
        device: str = "auto",
        patch_grid: Tuple[int, int] = (8, 8),
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoVideoProcessor

        self.device_obj = resolve_device(device)
        self.patch_grid = patch_grid
        self.processor = AutoVideoProcessor.from_pretrained(model_id)
        dtype = torch.float16 if self.device_obj.type == "cuda" else torch.float32
        try:
            self.model = AutoModel.from_pretrained(model_id, dtype=dtype)
        except TypeError:
            self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
        self.model.to(self.device_obj)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.embed_dim = int(getattr(self.model.config, "hidden_size", 1024))
        self.tubelet_size = int(getattr(self.model.config, "tubelet_size", 2))

    @torch.inference_mode()
    def encode_clips(
        self,
        clips: Sequence[Sequence[Image.Image]],
    ) -> torch.Tensor:
        """Encode N_cam clips of length T_frames each.

        Args:
            clips: length-N_cam sequence, each containing T_frames PIL RGB images.
        Returns:
            tokens: (N_cam, T_tok, Hp, Wp, D) float32 tensor on CPU.
        """
        video_arrays = [
            np.stack([np.asarray(img.convert("RGB"), dtype=np.uint8) for img in clip], axis=0)
            for clip in clips
        ]
        # AutoVideoProcessor expects (B, T, H, W, C) or list of (T, H, W, C)
        inputs = self.processor(video_arrays, return_tensors="pt")
        inputs = {
            k: v.to(self.device_obj, dtype=self.model.dtype) if torch.is_floating_point(v) else v.to(self.device_obj)
            for k, v in inputs.items()
        }
        outputs = self.model(**inputs)
        hidden = outputs.last_hidden_state.float()  # (N_cam, N_tokens, D)

        n_cam, n_tok, dim = hidden.shape
        t_frames = len(clips[0])
        t_tok = max(1, t_frames // self.tubelet_size)
        if n_tok % t_tok != 0:
            t_tok = 1
        spatial_tok = n_tok // t_tok
        h_raw = int(round(math.sqrt(spatial_tok)))
        w_raw = spatial_tok // max(h_raw, 1)
        if h_raw * w_raw != spatial_tok:
            # Fallback to 1D adaptive pooling if non-square
            t_tok = 1
            h_raw = int(math.floor(math.sqrt(n_tok)))
            w_raw = h_raw
            hidden = hidden[:, : h_raw * w_raw, :]

        feats = hidden.view(n_cam, t_tok, h_raw, w_raw, dim)
        if (h_raw, w_raw) != self.patch_grid:
            feats_2d = feats.permute(0, 1, 4, 2, 3).reshape(n_cam * t_tok, dim, h_raw, w_raw)
            feats_2d = F.adaptive_avg_pool2d(feats_2d, self.patch_grid)
            feats = feats_2d.view(n_cam, t_tok, dim, self.patch_grid[0], self.patch_grid[1]).permute(
                0, 1, 3, 4, 2
            )
        return feats.cpu().contiguous()


class DINOv2EncoderWrapper(nn.Module):
    """Lightweight frozen DINOv2 image-sequence fallback encoder."""

    def __init__(
        self,
        model_id: str = "facebook/dinov2-small",
        device: str = "auto",
        patch_grid: Tuple[int, int] = (8, 8),
    ) -> None:
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel

        self.device_obj = resolve_device(device)
        self.patch_grid = patch_grid
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        self.model.to(self.device_obj)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.embed_dim = int(getattr(self.model.config, "hidden_size", 384))

    @torch.inference_mode()
    def encode_clips(self, clips: Sequence[Sequence[Image.Image]]) -> torch.Tensor:
        n_cam = len(clips)
        t_frames = len(clips[0])
        flat_imgs = [img.convert("RGB") for clip in clips for img in clip]
        inputs = self.processor(images=flat_imgs, return_tensors="pt")
        inputs = {k: v.to(self.device_obj) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        # Drop CLS token
        patch_tokens = outputs.last_hidden_state[:, 1:, :].float()
        bt, n_tok, dim = patch_tokens.shape
        side = int(round(math.sqrt(n_tok)))
        feats = patch_tokens.view(bt, side, side, dim).permute(0, 3, 1, 2)
        feats = F.adaptive_avg_pool2d(feats, self.patch_grid)
        feats = feats.view(n_cam, t_frames, dim, self.patch_grid[0], self.patch_grid[1]).permute(
            0, 1, 3, 4, 2
        )
        return feats.cpu().contiguous()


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


def build_visual_encoder(
    backend: str,
    model_id: str,
    device: str = "auto",
    patch_grid: Tuple[int, int] = (8, 8),
) -> nn.Module:
    """Factory for frozen visual encoders."""
    if backend == "vjepa2":
        return VJEPA2EncoderWrapper(model_id=model_id, device=device, patch_grid=patch_grid)
    if backend == "dinov2":
        return DINOv2EncoderWrapper(model_id=model_id, device=device, patch_grid=patch_grid)
    raise ValueError(f"Unsupported visual_backend: {backend}")
