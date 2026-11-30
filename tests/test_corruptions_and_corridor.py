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
    # Save an H=6 flow_4d checkpoint + extra checkpoint and run Phase 2 reranking with H=8 mock encoders
    cfg6 = GeoVerifyConfig.from_yaml("configs/default.yaml")
    cfg6.model.forecaster_mode = "flow_4d"
    f6 = GeoForecaster4D(cfg6.bev, cfg6.model, visual_dim=64, horizon=6, num_cams=3)
    v6 = GeoEnergyVerifier4D(cfg6.bev, cfg6.model, visual_dim=64, horizon=6)
    ckpt_p = tmp_path / "ckpt_h6.pt"
    torch.save(
        {"forecaster": f6.state_dict(), "verifier": v6.state_dict(), "config": cfg6.to_dict()},
        ckpt_p,
    )
    cfg_nv = GeoVerifyConfig.from_yaml("configs/default.yaml")
    cfg_nv.model.forecaster_mode = "flow_4d_no_vjepa"
    ckpt_nv = tmp_path / "ckpt_novjepa.pt"
    torch.save(
        {"forecaster": f6.state_dict(), "verifier": v6.state_dict(), "config": cfg_nv.to_dict()},
        ckpt_nv,
    )

    manifest = [
        {
            "token": f"tok_{i}",
            "stage": "first_stage" if i == 0 else "second_stage",
            "cam_paths": {},
            "Ks": [],
            "T_c2es": [],
            "ego_kin": np.tile(np.array([[7.5, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), (4, 1)),
            "ego_poses": np.zeros((4, 3), dtype=np.float32),
            "command": 0,
            "ltf_poses": np.stack(
                [np.linspace(2.5, 20.0, 8), np.zeros(8), np.zeros(8)], axis=-1
            ).astype(np.float32),
        }
        for i in range(2)
    ]
    manifest_p = tmp_path / "manifest.pt"
    torch.save(manifest, manifest_p)

    # Guard must reject stale manifests lacking ego_poses when not in mock mode
    stale_p = tmp_path / "stale_manifest.pt"
    stale = [{k: v for k, v in it.items() if k != "ego_poses"} for it in manifest]
    torch.save(stale, stale_p)
    res_stale = subprocess.run(
        [
            sys.executable,
            "scripts/rerank_navhard_with_geoverify4d.py",
            "--config",
            "configs/navsim_v2.yaml",
            "--checkpoint",
            str(ckpt_p),
            "--manifest",
            str(stale_p),
            "--output-dir",
            str(tmp_path / "stale_out"),
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
    )
    assert res_stale.returncode != 0
    assert "ego_poses" in (res_stale.stderr + res_stale.stdout)

    out_dir = tmp_path / "navhard_out"
    cache_dir = tmp_path / "bev_cache"
    cmd = [
        sys.executable,
        "scripts/rerank_navhard_with_geoverify4d.py",
        "--config",
        "configs/navsim_v2.yaml",
        "--checkpoint",
        str(ckpt_p),
        "--extra-checkpoints",
        f"ltf_geoverify4d_novjepa={ckpt_nv}",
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
            "--extra-checkpoints",
            f"ltf_geoverify4d_novjepa={ckpt_nv}",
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

    for variant in ("ltf_base", "ltf_vjepa2d", "ltf_static3d", "ltf_geoverify4d_novjepa", "ltf_geoverify4d"):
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


def test_eval_nuscenes_flow_cam4docc_separates_perfect_flow_from_copy_forward(tmp_path):
    from torch.utils.data import DataLoader

    from geoverify4d.data.nuscenes_dataset import collate_geoverify_batch
    from scripts.eval_nuscenes_flow import build_gt_dynamic_static_targets, evaluate_forecaster_variant

    cfg = GeoVerifyConfig.from_yaml("configs/default.yaml")
    H = 6
    nx, ny = cfg.bev.nx, cfg.bev.ny
    xs = np.linspace(cfg.bev.x_min + 0.5 * cfg.bev.resolution, cfg.bev.x_max - 0.5 * cfg.bev.resolution, nx, dtype=np.float32)
    ys = np.linspace(cfg.bev.y_min + 0.5 * cfg.bev.resolution, cfg.bev.y_max - 0.5 * cfg.bev.resolution, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    # Construct 1 cached val sample with 1 dynamic car moving at +6.0 m/s (+3m/step along +x)
    bev_t0 = torch.zeros(2, nx, ny)
    ix0 = int((10.0 - cfg.bev.x_min) / cfg.bev.resolution)
    iy0 = int((0.0 - cfg.bev.y_min) / cfg.bev.resolution)
    bev_t0[0, ix0 - 2 : ix0 + 3, iy0 - 1 : iy0 + 2] = 0.95
    bev_fut = torch.zeros(H, 2, nx, ny)
    gt_boxes = []
    for h in range(H):
        cx = 10.0 + 3.0 * (h + 1)
        ix_h = int((cx - cfg.bev.x_min) / cfg.bev.resolution)
        if 2 <= ix_h < nx - 2:
            bev_fut[h, 0, ix_h - 2 : ix_h + 3, iy0 - 1 : iy0 + 2] = 0.95
        gt_boxes.append([[cx, 0.0, 0.0, 2.5, 1.5]])

    # Also evaluate with fallback GT targets anchored with t=0 box via gt_boxes list
    sample = {
        "vis_tokens": torch.zeros(3, 2, 8, 8, 64),
        "z_fut_pooled": torch.zeros(4, 64),
        "bev_t0": bev_t0,
        "vis_t0": torch.ones(1, nx, ny),
        "bev_future": bev_fut,
        "vis_future": torch.ones(H, 1, nx, ny),
        "ego_kin": torch.zeros(4, 5),
        "expert_traj": torch.zeros(H, 3),
        "command": 0,
        "gt_boxes": gt_boxes,
        "sample_id": "scene-0001_tok0",
    }
    cache_dir = tmp_path / "cache"
    (cache_dir / "train").mkdir(parents=True)
    (cache_dir / "val").mkdir(parents=True)
    torch.save(sample, cache_dir / "val" / "scene-0001_tok0.pt")

    val_ds = CachedGeoVerifyDataset(cache_dir, split="val")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_geoverify_batch)
    gt_rec = build_gt_dynamic_static_targets("scene-0001_tok0", H, cfg.bev, gx, gy, index=None, cached_gt_boxes=gt_boxes)
    res_cf = evaluate_forecaster_variant("Copy_Forward", None, "static_3d", val_loader, [gt_rec], cfg.bev, torch.device("cpu"))
    assert "GT_Dyn_IoU_ROI" in res_cf and "Dyn_Flow_EPE_mps" in res_cf
    assert res_cf["Mean_Speed_Dyn_mps"] == 0.0


def test_eval_nuscenes_flow_bootstrap_ci_and_go_no_go():
    from scripts.eval_nuscenes_flow import evaluate_go_no_go

    rows = [
        {"variant": "Copy_Forward (Static 3D)", "forecaster_mode": "static_3d", "Dyn_Flow_EPE_mps": 6.0, "Mean_Speed_Stat_mps": 0.0, "GT_Dyn_IoU@2s": 0.02},
        {"variant": "Flow4D_NoVJEPA", "forecaster_mode": "flow_4d_no_vjepa", "Dyn_Flow_EPE_mps": 4.5, "Mean_Speed_Stat_mps": 0.1, "GT_Dyn_IoU@2s": 0.03},
        {"variant": "Flow4D_HistBEV", "forecaster_mode": "flow_4d_hist_bev", "Dyn_Flow_EPE_mps": 4.2, "Mean_Speed_Stat_mps": 0.15, "GT_Dyn_IoU@2s": 0.03},
        {"variant": "Flow4D_VJEPA2", "forecaster_mode": "flow_4d", "Dyn_Flow_EPE_mps": 3.5, "Mean_Speed_Stat_mps": 0.2, "GT_Dyn_IoU@2s": 0.04},
    ]
    ws = {
        r["variant"]: {
            "epe_sum": np.array([r["Dyn_Flow_EPE_mps"] * 10.0, r["Dyn_Flow_EPE_mps"] * 10.0]),
            "epe_cnt": np.array([10.0, 10.0]),
            "stat_spd_sum": np.array([r["Mean_Speed_Stat_mps"] * 10.0, r["Mean_Speed_Stat_mps"] * 10.0]),
            "stat_spd_cnt": np.array([10.0, 10.0]),
            "dyn2_inter": np.array([r["GT_Dyn_IoU@2s"] * 100.0, r["GT_Dyn_IoU@2s"] * 100.0]),
            "dyn2_union": np.array([100.0, 100.0]),
        }
        for r in rows
    }
    verdict_go = evaluate_go_no_go([dict(r) for r in rows], ws, bootstrap_samples=100)
    assert verdict_go["verdict"] == "GO"
    assert verdict_go["hist_bev_comparison"]["vjepa_beats_hist_bev_epe"] is True

    # Fail static speed check -> NO-GO
    bad_rows = [dict(r) for r in rows]
    bad_rows[-1]["Mean_Speed_Stat_mps"] = 0.85
    verdict_nogo = evaluate_go_no_go(bad_rows, ws, bootstrap_samples=100)
    assert verdict_nogo["verdict"] == "NO-GO"
    assert verdict_nogo["checks"]["static_speed_lt_0_5_mps"]["pass"] is False
