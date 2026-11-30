"""Tests for nuScenes-C corruptions, local corridor proposals, partial trainval index, and navhard rerank."""

from __future__ import annotations

import pickle
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.data.nuscenes_dataset import CachedGeoVerifyDataset, NuScenesMiniIndex
from geoverify4d.eval.corruptions import CORRUPTIONS, apply_corruption
from geoverify4d.models.forecaster_4d import GeoForecaster4D
from geoverify4d.models.verifier import GeoEnergyVerifier4D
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


def test_nuscenes_mini_require_files_exist():
    idx = NuScenesMiniIndex("data/nuscenes-mini", val_scene_count=2)
    windows = idx.build_windows(num_history_frames=4, future_horizon=8, max_scenes=3, require_files_exist=True)
    assert len(windows) > 0
    assert any(w.split == "train" for w in windows)
    assert any(w.split == "val" for w in windows)


def test_rerank_navhard_script_mock(tmp_path):
    # Save an H=6 checkpoint and run Phase 2 reranking with H=8 mock encoders
    cfg6 = GeoVerifyConfig.from_yaml("configs/default.yaml")
    f6 = GeoForecaster4D(cfg6.bev, cfg6.model, visual_dim=64, horizon=6, num_cams=3)
    v6 = GeoEnergyVerifier4D(cfg6.bev, cfg6.model, visual_dim=64, horizon=6)
    ckpt_p = tmp_path / "ckpt_h6.pt"
    torch.save({"forecaster": f6.state_dict(), "verifier": v6.state_dict()}, ckpt_p)

    manifest = [
        {
            "token": f"tok_{i}",
            "stage": "first_stage" if i == 0 else "second_stage",
            "cam_paths": {},
            "Ks": [],
            "T_c2es": [],
            "ego_kin": np.tile(np.array([[7.5, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), (4, 1)),
            "command": 0,
            "ltf_poses": np.stack(
                [np.linspace(2.5, 20.0, 8), np.zeros(8), np.zeros(8)], axis=-1
            ).astype(np.float32),
        }
        for i in range(2)
    ]
    manifest_p = tmp_path / "manifest.pt"
    torch.save(manifest, manifest_p)

    out_dir = tmp_path / "navhard_out"
    cache_dir = tmp_path / "bev_cache"
    cmd = [
        sys.executable,
        "scripts/rerank_navhard_with_geoverify4d.py",
        "--config",
        "configs/navsim_v2.yaml",
        "--checkpoint",
        str(ckpt_p),
        "--manifest",
        str(manifest_p),
        "--bev-cache-dir",
        str(cache_dir),
        "--output-dir",
        str(out_dir),
        "--shard-size",
        "1",
        "--device",
        "cpu",
        "--use-mock-encoders",
    ]
    subprocess.check_call(cmd)
    assert (cache_dir / "shard_000.pt").is_file()
    assert (cache_dir / "shard_001.pt").is_file()

    # Second run hits sharded cache cleanly without needing encoders
    out_dir2 = tmp_path / "navhard_out2"
    subprocess.check_call(
        [
            sys.executable,
            "scripts/rerank_navhard_with_geoverify4d.py",
            "--config",
            "configs/navsim_v2.yaml",
            "--checkpoint",
            str(ckpt_p),
            "--manifest",
            str(manifest_p),
            "--bev-cache-dir",
            str(cache_dir),
            "--output-dir",
            str(out_dir2),
            "--shard-size",
            "1",
            "--device",
            "cpu",
        ]
    )

    for variant in ("ltf_base", "ltf_vjepa2d", "ltf_static3d", "ltf_geoverify4d_dec", "ltf_geoverify4d"):
        p = out_dir2 / f"poses_{variant}.pkl"
        assert p.exists()
        with open(p, "rb") as f:
            data = pickle.load(f)
        assert data["first_stage"]["tok_0"].shape == (8, 3)
        assert data["second_stage"]["tok_1"].shape == (8, 3)
        assert np.isfinite(data["second_stage"]["tok_1"]).all()


def test_cached_dataset_auto_splits_empty_val_by_scene(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    for s_idx in range(1, 11):
        for w_idx in range(2):
            p = tmp_path / "train" / f"scene-{s_idx:04d}_tok{w_idx}.pt"
            torch.save({"dummy": s_idx}, p)

    tr_ds = CachedGeoVerifyDataset(tmp_path, split="train")
    va_ds = CachedGeoVerifyDataset(tmp_path, split="val")
    tr_scenes = {p.stem.split("_")[0] for p in tr_ds.files}
    va_scenes = {p.stem.split("_")[0] for p in va_ds.files}
    assert len(tr_ds) == 16
    assert len(va_ds) == 4
    assert not (tr_scenes & va_scenes)
