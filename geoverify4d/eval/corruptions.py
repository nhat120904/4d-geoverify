"""Pure-Python nuScenes-C OOD camera corruption generator (rain, snow, fog, dark, motion_blur)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

CORRUPTIONS: Tuple[str, ...] = (
    "clean",
    "rain",
    "snow",
    "fog",
    "dark",
    "motion_blur",
)


def _motion_blur_np(arr: np.ndarray, ksize: int) -> np.ndarray:
    k = max(3, int(ksize))
    acc = np.zeros_like(arr, dtype=np.float32)
    # Horizontal + slight diagonal camera-shake blur
    for offset in range(-(k // 2), k // 2 + 1):
        shifted = np.roll(arr, shift=offset, axis=1)
        acc += shifted.astype(np.float32)
    return np.clip(acc / k, 0, 255).astype(np.uint8)


def apply_corruption(
    img: Image.Image,
    corruption: str,
    severity: int = 2,
    seed: int = 0,
) -> Image.Image:
    """Apply deterministic nuScenes-C style visual degradation to an RGB PIL image."""
    if corruption == "clean":
        return img.convert("RGB")

    sev = int(np.clip(severity, 1, 3))
    rgb = img.convert("RGB")
    w, h = rgb.size
    rng = np.random.default_rng(seed)

    if corruption == "dark":
        gamma = (1.6, 2.2, 2.9)[sev - 1]
        gain = (0.65, 0.45, 0.28)[sev - 1]
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma) * gain
        noise = rng.normal(0.0, 0.015 * sev, size=arr.shape).astype(np.float32)
        out = np.clip((arr + noise) * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    if corruption == "fog":
        alpha = (0.28, 0.48, 0.68)[sev - 1]
        arr = np.asarray(rgb, dtype=np.float32)
        yy = np.linspace(0.7, 1.0, h, dtype=np.float32)[:, None, None]
        fog_layer = np.full_like(arr, 225.0)
        blend = np.clip(alpha * yy, 0.0, 0.85)
        out = arr * (1.0 - blend) + fog_layer * blend
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    if corruption == "rain":
        # Darken slightly + slanted bright rain streaks + light haze
        dark_img = ImageEnhance.Brightness(rgb).enhance((0.88, 0.78, 0.68)[sev - 1])
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        n_drops = (220, 450, 750)[sev - 1]
        length = (16, 26, 38)[sev - 1]
        alpha_val = (75, 105, 140)[sev - 1]
        for _ in range(n_drops):
            x0 = int(rng.integers(0, w))
            y0 = int(rng.integers(0, h))
            dx = int(rng.integers(2, 6))
            draw.line((x0, y0, x0 + dx, y0 + length), fill=(210, 225, 240, alpha_val), width=1)
        merged = Image.alpha_composite(dark_img.convert("RGBA"), overlay).convert("RGB")
        return merged.filter(ImageFilter.GaussianBlur(radius=0.4 * sev))

    if corruption == "snow":
        base = ImageEnhance.Brightness(rgb).enhance((0.92, 0.86, 0.80)[sev - 1])
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        n_flakes = (300, 650, 1100)[sev - 1]
        for _ in range(n_flakes):
            cx = int(rng.integers(0, w))
            cy = int(rng.integers(0, h))
            r = int(rng.integers(1, 2 + sev))
            a = int(rng.integers(110, 210))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(245, 248, 255, a))
        return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    if corruption == "motion_blur":
        ksize = (5, 9, 15)[sev - 1]
        arr = np.asarray(rgb, dtype=np.uint8)
        return Image.fromarray(_motion_blur_np(arr, ksize))

    raise ValueError(f"Unsupported corruption '{corruption}'. Expected one of {CORRUPTIONS}")
