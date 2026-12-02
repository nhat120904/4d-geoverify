"""Tests for camera corruptions and local corridor proposals."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from geoverify4d.eval.corruptions import CORRUPTIONS, apply_corruption
from geoverify4d.planners.proposals import generate_local_corridor_around_base


def test_corruptions_preserve_shape_and_mode():
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(120, 200, 3), dtype=np.uint8)
    img = Image.fromarray(arr)

    for corr in CORRUPTIONS:
        for sev in (1, 2, 3):
            out = apply_corruption(img, corr, severity=sev, seed=42)
            assert out.mode == "RGB"
            assert out.size == (200, 120)
            out_arr = np.asarray(out)
            assert out_arr.dtype == np.uint8
            if corr == "clean":
                assert np.array_equal(out_arr, arr)


def test_local_corridor_around_base():
    H = 8
    base = torch.zeros(2, H, 3)
    base[:, :, 0] = torch.linspace(2.5, 20.0, H)
    base[:, :, 1] = 0.02 * base[:, :, 0]
    base[:, :, 2] = 0.02

    props, scores = generate_local_corridor_around_base(base, prior_sigma=2.5)
    assert props.shape == (2, 33, H, 3)
    assert scores.shape == (2, 33)
    assert torch.allclose(props[:, 0], base)
    assert torch.allclose(scores[:, 0], torch.zeros(2))
    assert (scores[:, 1:] < 0.0).all()
    assert torch.isfinite(props).all()
