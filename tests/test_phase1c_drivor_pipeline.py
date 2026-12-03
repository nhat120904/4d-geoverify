"""Unit tests for Phase 1C DrivoR/TOAD bridge, sharded Semantic-3D cache, and cross-log OOF CRC gating."""

from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from geoverify4d.config import BEVConfig
from geoverify4d.models.drivor_bridge import (
    DrivoRCEMConfig,
    build_drivor_ego_status_from_kin,
    build_drivor_features_from_manifest_item,
    build_stage2_cam_b0_map,
    extract_log_name_from_item,
    run_drivor_cem_variants,
)
from geoverify4d.models.verifier import compute_semantic_bev_energies
from scripts.build_navhard_sem3d_cache import SEM3D_SHARD_SCHEMA_VERSION, load_sem3d_cache_lookup
from scripts.run_phase1c_navhard_recovery import compute_cross_log_oof_gates
from tests.test_conformal_and_cem_recovery import _make_flat_road_and_sidewalk_bev


def test_build_drivor_ego_status_and_features_with_and_without_cam_b0(tmp_path: Path):
    ego_kin = np.array(
        [
            [6.0, 0.1, 0.2, 0.0, 0.05],
            [6.2, 0.1, 0.3, 0.0, 0.08],
            [6.5, 0.0, 0.4, -0.1, 0.10],
            [6.8, -0.1, 0.5, -0.1, 0.12],
        ],
        dtype=np.float32,
    )
    ego_st = build_drivor_ego_status_from_kin(ego_kin, command=1, dt=0.5)  # left -> cmd[0] = 1
    assert ego_st.shape == (1, 4, 11)
    assert np.isclose(ego_st[0, -1, 3].item(), 6.8, atol=1e-5)
    assert np.isclose(ego_st[0, -1, 5].item(), 0.5, atol=1e-5)
    # (h_curr - h_prev) / dt must exactly recover yaw_rate[-1] = 0.12
    recovered_omega = (ego_st[0, -1, 2].item() - ego_st[0, -2, 2].item()) / 0.5
    assert np.isclose(recovered_omega, 0.12, atol=1e-5)
    assert ego_st[0, -1, 7:11].tolist() == [1.0, 0.0, 0.0, 0.0]

    # Create dummy camera JPEGs
    log_dir = tmp_path / "2021.09.29_logA"
    cam_files = {}
    for cam, color in (("CAM_F0", (255, 0, 0)), ("CAM_L0", (0, 255, 0)), ("CAM_R0", (0, 0, 255)), ("CAM_B0", (200, 200, 0))):
        p = log_dir / cam / "frame0.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), color).save(p)
        cam_files[cam] = str(p)

    item = {
        "token": "tok_test_1",
        "stage": "second_stage",
        "cam_paths": {
            "cam_f0": [cam_files["CAM_F0"]],
            "cam_l0": [cam_files["CAM_L0"]],
            "cam_r0": [cam_files["CAM_R0"]],
        },
        "ego_kin": ego_kin,
        "command": 0,
    }
    assert extract_log_name_from_item(item) == "2021.09.29_logA"

    # Without cam_b0_map -> neutral zero placeholder in slot 1
    feat_no_b0, used_b0 = build_drivor_features_from_manifest_item(item, image_size=(32, 24))
    assert used_b0 is False
    assert feat_no_b0["drivor_image"].shape == (1, 4, 3, 24, 32)
    assert torch.allclose(feat_no_b0["drivor_image"][0, 1], torch.zeros(3, 24, 32))

    # Build stage2 cam_b0_map from a NAVSIM v2 synthetic scene pickle (scene_metadata + frames[3]['camera_dict'])
    pkls_dir = tmp_path / "synthetic_scene_pickles"
    pkls_dir.mkdir(parents=True, exist_ok=True)
    frames = [{"camera_dict": {}} for _ in range(5)]
    frames[3]["camera_dict"] = {"cam_b0": {"data_path": "2021.09.29_logA/CAM_B0/frame0.jpg"}}
    with open(pkls_dir / "arbitrary_filename.pkl", "wb") as f:
        pickle.dump(
            {
                "scene_metadata": {"initial_token": "tok_test_1", "num_history_frames": 4},
                "frames": frames,
            },
            f,
        )

    b0_map = build_stage2_cam_b0_map(pkls_dir, tmp_path, cache_json=tmp_path / "b0_map.json")
    assert b0_map["tok_test_1"] == cam_files["CAM_B0"]
    feat_with_b0, used_b0_real = build_drivor_features_from_manifest_item(
        item, cam_b0_map=b0_map, image_size=(32, 24)
    )
    assert used_b0_real is True
    assert feat_with_b0["drivor_image"][0, 1].abs().mean().item() > 0.1


def test_run_drivor_cem_variants_recovers_against_corrupted_ood_drivor():
    bev_cfg = BEVConfig()
    sem_bev = _make_flat_road_and_sidewalk_bev(bev_cfg)  # road |y| <= 3.0, flat sidewalk y > 3.0

    # Trapped proposals veering onto sidewalk y = 4.6..5.0
    H = 8
    xs = torch.linspace(4.0, 22.0, H)
    props = torch.zeros(1, 16, H, 3)
    for m in range(16):
        props[0, m, :, 0] = xs
        props[0, m, :, 1] = torch.linspace(0.5, 4.6 + 0.03 * m, H)
        props[0, m, :, 2] = 0.18
    best_traj = props[:, 0].clone()
    ego_st = build_drivor_ego_status_from_kin(np.tile(np.array([5.0, 0.0, 0.0, 0.0, 0.0], np.float32), (4, 1)), 0)

    # Lightweight mock of TOAD's cem_utils that searches lateral offsets smoothly
    def mock_past_boundary(ego_hist, dt, ax_idx=5, heading_idx=2):
        return ego_hist[:, -1, ax_idx], torch.zeros(ego_hist.shape[0])

    def mock_comfort(trajs, init_speed, past_a, past_omega, dt):
        return torch.zeros(trajs.shape[:2], device=trajs.device, dtype=trajs.dtype)

    def mock_cem_optimize(score_fn, proposals, init_speed, past_a, past_omega, init_traj, **kwargs):
        # Evaluate a dense smooth lateral fan from -4.0m to +1.0m around init_traj
        B, P, _ = init_traj.shape
        lats = torch.linspace(-4.0, 1.0, 41, device=init_traj.device)
        s = torch.linspace(1.0 / P, 1.0, P, device=init_traj.device)
        cands = init_traj.unsqueeze(1).repeat(1, len(lats), 1, 1)
        cands[..., 1] = cands[..., 1] + lats.view(1, -1, 1) * s.view(1, 1, -1)
        scores = score_fn(cands)
        best_i = scores.argmax(dim=-1)
        chosen = cands[torch.arange(B), best_i]
        return chosen, scores[torch.arange(B), best_i], torch.zeros(B)

    mock_cem = SimpleNamespace(
        past_boundary_from_history=mock_past_boundary,
        comfort_cost_from_traj=mock_comfort,
        cem_optimize=mock_cem_optimize,
    )

    # Corrupted OOD DrivoR scorer in log-score units (~ -10..+2) falsely preferring sidewalk (+y)
    def corrupted_drivor_score(trajs: torch.Tensor) -> torch.Tensor:
        return 2.5 * torch.tanh(0.6 * (trajs[..., -1, 1] - 2.0))

    res = run_drivor_cem_variants(
        base_score_fn=corrupted_drivor_score,
        cem_utils=mock_cem,
        ego_status=ego_st,
        proposals=props,
        best_traj=best_traj,
        sem_bev=sem_bev,
        bev_cfg=bev_cfg,
        u_plan=torch.tensor([0.75]),
        cfg=DrivoRCEMConfig(),
        run_toad=True,
        run_uncond_sem3d=True,
        run_ours=True,
        seed=2,
    )
    e_toad = compute_semantic_bev_energies(res["toad_drivor"]["trajectory"].unsqueeze(1), sem_bev, bev_cfg)
    e_ours = compute_semantic_bev_energies(res["ours_drivor"]["trajectory"].unsqueeze(1), sem_bev, bev_cfg)
    assert e_toad["e_sem_offroad"][0, 0].item() > 0.40
    assert e_ours["e_sem_offroad"][0, 0].item() < 0.05

    # Batched B=4 execution must produce identical per-sample recovery shapes and clean offroad energy
    res_b4 = run_drivor_cem_variants(
        base_score_fn=corrupted_drivor_score,
        cem_utils=mock_cem,
        ego_status=ego_st.repeat(4, 1, 1),
        proposals=props.repeat(4, 1, 1, 1),
        best_traj=best_traj.repeat(4, 1, 1),
        sem_bev=sem_bev.repeat(4, 1, 1, 1),
        bev_cfg=bev_cfg,
        u_plan=torch.full((4,), 0.75),
        cfg=DrivoRCEMConfig(),
        run_toad=True,
        run_uncond_sem3d=True,
        run_ours=True,
        seed=2,
    )
    assert res_b4["toad_drivor"]["trajectory"].shape == (4, H, 3)
    assert res_b4["ours_drivor"]["trajectory"].shape == (4, H, 3)
    e_ours_b4 = compute_semantic_bev_energies(res_b4["ours_drivor"]["trajectory"].unsqueeze(1), sem_bev.repeat(4, 1, 1, 1), bev_cfg)
    assert (e_ours_b4["e_sem_offroad"][:, 0] < 0.05).all().item() is True


def test_v3_factorized_trust_comfort_non_regression_and_progress_guard():
    bev_cfg = BEVConfig()
    sem_bev = _make_flat_road_and_sidewalk_bev(bev_cfg)
    H = 8
    xs = torch.linspace(4.0, 22.0, H)
    props = torch.zeros(1, 8, H, 3)
    for m in range(8):
        props[0, m, :, 0] = xs
        props[0, m, :, 1] = torch.linspace(0.5, 4.6 + 0.03 * m, H)
        props[0, m, :, 2] = 0.18
    best_traj = props[:, 0].clone()
    ego_st = build_drivor_ego_status_from_kin(np.tile(np.array([5.5, 0.0, 0.0, 0.0, 0.0], np.float32), (4, 1)), 0)

    def mock_past_boundary(ego_hist, dt, ax_idx=5, heading_idx=2):
        return ego_hist[:, -1, ax_idx], torch.zeros(ego_hist.shape[0])

    # 1. Comfort non-regression: candidate with lower offroad energy but higher comfort cost must be REJECTED
    def mock_comfort_penalize_moved(trajs, init_speed, past_a, past_omega, dt):
        disp = (trajs[..., -1, 1] - best_traj[0, -1, 1]).abs()
        return torch.where(disp > 0.1, torch.full_like(disp, 1.5), torch.zeros_like(disp))

    def mock_cem_pick_road(score_fn, proposals, init_speed, past_a, past_omega, init_traj, **kwargs):
        cand = init_traj.clone()
        cand[..., 1] = 0.0  # Safe on road, but triggers mock_comfort_penalize_moved = 1.5 > anchor (0.0)
        sc = score_fn(cand.unsqueeze(1)).squeeze(1)
        return cand, sc, torch.tensor([1.5])

    mock_cem_hc = SimpleNamespace(
        past_boundary_from_history=mock_past_boundary,
        comfort_cost_from_traj=mock_comfort_penalize_moved,
        cem_optimize=mock_cem_pick_road,
    )
    res_hc = run_drivor_cem_variants(
        base_score_fn=lambda tr: torch.zeros(tr.shape[:2]),
        cem_utils=mock_cem_hc,
        ego_status=ego_st,
        proposals=props,
        best_traj=best_traj,
        sem_bev=sem_bev,
        bev_cfg=bev_cfg,
        u_plan=torch.tensor([0.8]),
        cfg=DrivoRCEMConfig(),
        run_toad=False,
        run_uncond_sem3d=False,
        run_ours=True,
        split_score_fn=lambda tr: (torch.zeros(tr.shape[:2]), torch.zeros(tr.shape[:2])),
        precomputed_toad_traj=best_traj,
    )
    # Candidate violated HC (> anchor_comfort + tol) -> rejected, anchor preserved bit-exact!
    assert res_hc["ours_drivor"]["use_cem"][0].item() is False
    assert torch.equal(res_hc["ours_drivor"]["trajectory"], best_traj)

    # 2. Progress guard + factorized trust: on pure off-road (no obstacle), steering on-road at full speed
    #    must strictly outscore braking-short to x=2m!
    def mock_comfort_zero(trajs, init_speed, past_a, past_omega, dt):
        return torch.zeros(trajs.shape[:2])

    def mock_cem_two_choices(score_fn, proposals, init_speed, past_a, past_omega, init_traj, **kwargs):
        # Choice 0: brake short to x=2m (cheating offroad by stopping); Choice 1: steer onto road y=0 at full x=22m
        brake = init_traj.clone()
        brake[..., 0] = torch.linspace(0.5, 2.0, H)
        brake[..., 1] = 0.0
        steer = init_traj.clone()
        steer[..., 1] = 0.0
        cands = torch.stack([brake, steer], dim=1)  # (1, 2, H, 3)
        scores = score_fn(cands)
        bi = scores.argmax(dim=-1)
        return cands[0, bi[0]].unsqueeze(0), scores[0, bi[0]].unsqueeze(0), torch.zeros(1)

    mock_cem_prog = SimpleNamespace(
        past_boundary_from_history=mock_past_boundary,
        comfort_cost_from_traj=mock_comfort_zero,
        cem_optimize=mock_cem_two_choices,
    )
    res_prog = run_drivor_cem_variants(
        base_score_fn=lambda tr: torch.zeros(tr.shape[:2]),
        cem_utils=mock_cem_prog,
        ego_status=ego_st,
        proposals=props,
        best_traj=best_traj,
        sem_bev=sem_bev,
        bev_cfg=bev_cfg,
        u_plan=torch.tensor([0.8]),
        cfg=DrivoRCEMConfig(),
        run_toad=False,
        run_uncond_sem3d=False,
        run_ours=True,
        # Factorized split: safety_2d fooled, kin_prog rewards full forward progress
        split_score_fn=lambda tr: (torch.zeros(tr.shape[:2]), 0.1 * tr[..., -1, 0]),
        precomputed_toad_traj=best_traj,
    )
    # Must pick Choice 1 (steer on road at full speed x=22m), NOT brake-short x=2m!
    assert res_prog["ours_drivor"]["use_cem"][0].item() is True
    assert res_prog["ours_drivor"]["trajectory"][0, -1, 0].item() > 18.0
    assert abs(res_prog["ours_drivor"]["trajectory"][0, -1, 1].item()) < 0.5


def test_cross_log_oof_gates_and_sharded_sem3d_cache(tmp_path: Path):
    rng = np.random.default_rng(7)
    n_logs = 30
    toks_per_log = 10
    n = n_logs * toks_per_log
    log_names = [f"log_{i // toks_per_log:02d}" for i in range(n)]
    u_plan = rng.uniform(0.0, 0.9, size=n)
    e_off = rng.uniform(0.0, 2.0, size=n)
    e_obs = rng.uniform(0.0, 1.5, size=n)
    safe_loss = (u_plan + 0.3 * e_off < 0.75).astype(np.float64)

    masks, stats = compute_cross_log_oof_gates(
        u_plan=u_plan,
        e_offroad=e_off,
        e_obs=e_obs,
        safe_loss=safe_loss,
        log_names=log_names,
        alphas=[0.08, 0.15, 0.25],
        n_folds=5,
    )
    assert stats["0.08"]["n_unique_logs"] == 30
    assert stats["0.08"]["folds"][0]["unit"] == "log"
    # Higher alpha must allow >= as many interventions (monotone risk-coverage)
    assert masks[0.08].mean() <= masks[0.15].mean() + 1e-6
    assert masks[0.15].mean() <= masks[0.25].mean() + 1e-6

    # Sharded Semantic-3D cache round-trip
    sh_dir = tmp_path / "sem3d_shards"
    sh_dir.mkdir()
    torch.save(
        {"schema_version": SEM3D_SHARD_SCHEMA_VERSION, "bev_u8": {"t1": torch.ones(5, 8, 8, dtype=torch.uint8)}},
        sh_dir / "sem3d_shard_000.pt",
    )
    torch.save(
        {"schema_version": SEM3D_SHARD_SCHEMA_VERSION, "bev_u8": {"t2": torch.zeros(5, 8, 8, dtype=torch.uint8)}},
        sh_dir / "sem3d_shard_001.pt",
    )
    loaded = load_sem3d_cache_lookup(sh_dir)
    assert set(loaded.keys()) == {"t1", "t2"}
    assert loaded["t1"].shape == (5, 8, 8)
