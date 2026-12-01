"""Unit tests for zero-leakage navtrain_dev selection, consecutive token pairing, and controlled 3D evaluation."""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np
import pytest

from scripts.eval_navtrain_dev_proposals import (
    evaluate_proposal_experiments,
    log_clustered_bootstrap_ci,
    select_matched_rate_slowdown,
    select_speed_matched_cross_log_permutation,
)
from scripts.fetch_navtrain_dev import (
    _extract_needed_jpegs_from_shard,
    _extract_selected_logs_from_meta,
    extract_consecutive_dev_tokens,
    select_disjoint_navtrain_logs,
)


def test_select_disjoint_navtrain_logs_and_leakage_guard():
    split_map = {
        "openscene_sensor_trainval_0": ["log_a", "log_b", "log_other"],
        "openscene_sensor_trainval_1": ["log_c", "log_a"],
    }
    selected, by_shard = select_disjoint_navtrain_logs(
        split_map=split_map,
        navtrain_logs={"log_a", "log_b", "log_c"},
        navhard_logs={"log_h"},
        navtest_logs={"log_t"},
        shard_indices=(0, 1),
    )
    assert selected == ["log_a", "log_b", "log_c"]
    assert by_shard == {
        "openscene_sensor_trainval_camera_0": ["log_a", "log_b"],
        "openscene_sensor_trainval_camera_1": ["log_c"],
    }

    # Any overlap with navhard or navtest raises AssertionError loudly
    with pytest.raises(AssertionError, match="not disjoint"):
        select_disjoint_navtrain_logs(
            split_map=split_map,
            navtrain_logs={"log_a", "log_b"},
            navhard_logs={"log_b"},
            navtest_logs=set(),
            shard_indices=(0,),
        )
    with pytest.raises(AssertionError, match="not disjoint"):
        select_disjoint_navtrain_logs(
            split_map=split_map,
            navtrain_logs={"log_a", "log_b"},
            navhard_logs=set(),
            navtest_logs={"log_a"},
            shard_indices=(0,),
        )


def test_extract_consecutive_dev_tokens_preserves_contiguous_pairs():
    # Construct 20 frames; break route at frame 7 so the longest contiguous run is frames 8..19
    frames = []
    for i in range(20):
        rb = [] if i == 7 else ["rb_1"]
        frames.append(
            {
                "token": f"tok_{i:02d}",
                "timestamp": i * 500_000,
                "roadblock_ids": rb,
                "cams": {
                    "CAM_F0": {"data_path": f"log0/CAM_F0/{i}.jpg"},
                    "CAM_L0": {"data_path": f"log0/CAM_L0/{i}.jpg"},
                    "CAM_R0": {"data_path": f"log0/CAM_R0/{i}.jpg"},
                    "CAM_B0": {"data_path": f"log0/CAM_B0/{i}.jpg"},
                },
            }
        )

    all_toks, tok_to_prev, files_rec = extract_consecutive_dev_tokens(
        frames, num_history_frames=2, num_future_frames=2, max_eval_tokens_per_log=5
    )
    # After break at i=7, contiguous valid indices start at i=8 (tok_08 = seed, tok_09..tok_13 = eval)
    assert len(all_toks) == 6
    assert len(tok_to_prev) == 5
    for k in range(1, len(all_toks)):
        assert tok_to_prev[all_toks[k]] == all_toks[k - 1]
    assert all("/CAM_B0/" not in p for p in files_rec["files"])
    assert any("/CAM_F0/" in p for p in files_rec["files"])


def test_cross_log_speed_matched_permutation_and_slowdown_control():
    speeds = np.array([2.0, 10.0, 2.1, 10.2, 5.0, 5.1], dtype=np.float32)
    logs = ["L0", "L0", "L1", "L1", "L2", "L2"]
    perm = select_speed_matched_cross_log_permutation(speeds, logs, k_pool=1, seed=42)
    for i in range(len(speeds)):
        assert logs[perm[i]] != logs[i]
    # Sample 0 (2.0 in L0) should match sample 2 (2.1 in L1)
    assert perm[0] == 2
    assert perm[1] == 3

    # Tied speeds across 8 logs must distribute across multiple source logs (never collapse to log_0)
    tied_logs = [f"L{i // 5}" for i in range(40)]
    tied_perm = select_speed_matched_cross_log_permutation(np.zeros(40, dtype=np.float32), tied_logs, k_pool=5, seed=7)
    for i in range(40):
        assert tied_logs[tied_perm[i]] != tied_logs[i]
    assert len({tied_logs[int(p)] for p in tied_perm}) >= 4

    # Slowdown control matches intervention count strictly within eval_indices without using 3D
    n, m, h = 10, 6, 8
    pdm_scores = np.tile(np.array([0.9, 0.85, 0.80, 0.75, 0.70, 0.60]), (n, 1))
    proposals = np.zeros((n, m, h, 3), dtype=np.float32)
    dists = [20.0, 15.0, 10.0, 5.0, 22.0, 18.0]
    for j, d in enumerate(dists):
        proposals[:, j, :, 0] = np.linspace(d / h, d, h)
    base_idx = np.zeros(n, dtype=np.int64)
    # Non-eval seed indices (0, 5) intervene on geo, plus eval indices (2, 7)
    target_mask = np.array([True, False, True, False, False, True, False, True, False, False])
    eval_indices = np.array([1, 2, 3, 4, 6, 7, 8, 9], dtype=np.int64)

    slow_rand = select_matched_rate_slowdown(
        base_idx, pdm_scores, proposals, target_mask, mode="random", seed=0, eval_indices=eval_indices
    )
    assert int(np.sum(slow_rand[eval_indices] != base_idx[eval_indices])) == int(np.sum(target_mask[eval_indices]))
    for i in np.flatnonzero(slow_rand != base_idx):
        assert np.linalg.norm(proposals[i, slow_rand[i], -1, :2]) < np.linalg.norm(proposals[i, 0, -1, :2]) - 0.5


def test_tar_extraction_respects_destination_without_polluting_cwd(tmp_path: Path, monkeypatch):
    cwd_dir = tmp_path / "clean_cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    src_tree = tmp_path / "src"
    meta_file = src_tree / "meta" / "log_keep.pkl"
    skip_meta = src_tree / "meta" / "log_skip.pkl"
    cam_keep = src_tree / "blobs" / "log_keep" / "CAM_F0" / "001.jpg"
    cam_skip = src_tree / "blobs" / "log_skip" / "CAM_B0" / "001.jpg"
    for p, content in (
        (meta_file, b"meta_ok"),
        (skip_meta, b"meta_skip"),
        (cam_keep, b"jpg_ok"),
        (cam_skip, b"jpg_skip"),
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    meta_tgz = tmp_path / "meta.tgz"
    with tarfile.open(meta_tgz, "w:gz") as tf:
        tf.add(meta_file, arcname="navtrain_logs/log_keep.pkl")
        tf.add(skip_meta, arcname="navtrain_logs/log_skip.pkl")

    cam_tgz = tmp_path / "cam_shard.tgz"
    with tarfile.open(cam_tgz, "w:gz") as tf:
        tf.add(cam_keep, arcname="trainval/log_keep/CAM_F0/001.jpg")
        tf.add(cam_skip, arcname="trainval/log_skip/CAM_B0/001.jpg")

    logs_out = tmp_path / "out" / "logs"
    _extract_selected_logs_from_meta(meta_tgz, logs_out, ["log_keep"])
    assert (logs_out / "log_keep.pkl").read_bytes() == b"meta_ok"
    assert not (logs_out / "log_skip.pkl").exists()

    cams_out = tmp_path / "out" / "sensor_blobs"
    n_copied = _extract_needed_jpegs_from_shard(
        shard_url="unused",
        shard_tgz=cam_tgz,
        needed_rels={"log_keep/CAM_F0/001.jpg"},
        dst_root=cams_out,
        keep_archive=True,
    )
    assert n_copied == 1
    assert (cams_out / "log_keep" / "CAM_F0" / "001.jpg").read_bytes() == b"jpg_ok"
    assert not (cams_out / "log_skip").exists()
    assert list(cwd_dir.iterdir()) == []


def test_evaluate_proposal_experiments_separates_true_3d_signal_from_noise():
    rng = np.random.default_rng(123)
    n_logs = 12
    toks_per_log = 15
    n_all = n_logs * toks_per_log
    m_prop, h = 8, 8

    logs = []
    eval_indices, prev_indices, eval_log_ids = [], [], []
    for l_idx in range(n_logs):
        lid = f"log_{l_idx}"
        base_offset = l_idx * toks_per_log
        for k in range(toks_per_log):
            logs.append(lid)
            if k > 0:
                eval_indices.append(base_offset + k)
                prev_indices.append(base_offset + k - 1)
                eval_log_ids.append(lid)
    eval_indices = np.asarray(eval_indices, dtype=np.int64)
    prev_indices = np.asarray(prev_indices, dtype=np.int64)

    # Proposal 0 = base (straight fast 20m, collides on 25% of scenes)
    # Proposal 1 = same-length lateral bypass (20m, y=2.5m -> NOT shorter, mild swerve cost, EP=0.82, LK=0.85)
    # Proposal 2..7 = shorter slowdowns (<=15m -> shorter than base, lower EP=0.40)
    pdm_scores = np.zeros((n_all, m_prop), dtype=np.float32)
    pdm_scores[:, 0] = 0.85
    pdm_scores[:, 1] = 0.78
    pdm_scores[:, 2:] = 0.65

    proposals = np.zeros((n_all, m_prop, h, 3), dtype=np.float32)
    proposals[:, 0, :, 0] = np.linspace(2.5, 20.0, h)
    proposals[:, 1, :, 0] = np.linspace(2.5, 20.0, h)
    proposals[:, 1, :, 1] = np.linspace(0.0, 2.5, h)
    for j in range(2, m_prop):
        proposals[:, j, :, 0] = np.linspace(2.0, 17.0 - 2.0 * j, h)

    metrics_8 = np.ones((n_all, m_prop, 8), dtype=np.float32)
    metrics_8[:, 0, 4] = 0.90  # EP high for straight base
    metrics_8[:, 1, 4] = 0.82  # Mild swerve progress cost
    metrics_8[:, 1, 6] = 0.85  # Mild swerve lane-keeping cost
    metrics_8[:, 2:, 4] = 0.40  # EP lower for shorter slowdown
    metrics_8[:, :, 5] = 0.90   # TTC
    metrics_8[:, 0, 6] = 0.95   # LK
    metrics_8[:, 2:, 6] = 0.95  # LK
    metrics_8[:, :, 7] = 0.95   # HC

    # Make base proposal 0 collide (NC=0) on 20% of scenes where lateral bypass Proposal 1 is safe (NC=1, DAC=1),
    # and give blind lateral bypass a realistic 30% drivable-area failure risk (DAC=0) on safe scenes
    colliding = rng.random(n_all) < 0.20
    metrics_8[colliding, 0, 0] = 0.0  # NC = 0 on base
    unsafe_swerve = (~colliding) & (rng.random(n_all) < 0.30)
    metrics_8[unsafe_swerve, 1, 1] = 0.0  # DAC = 0 on unsafe swerve

    # Matched 3D geometry accurately spots collisions on proposal 0 & unsafe off-road bypasses on proposal 1
    e_obs = np.zeros((n_all, m_prop), dtype=np.float32)
    e_obs[colliding, 0] = 0.95
    e_obs[:, 2:] = 0.40
    e_road = np.zeros((n_all, m_prop), dtype=np.float32)
    e_road[unsafe_swerve, 1] = 0.95

    perm = select_speed_matched_cross_log_permutation(np.full(n_all, 10.0), logs, seed=0)
    res_signal = evaluate_proposal_experiments(
        pdm_scores=pdm_scores,
        proposals=proposals,
        metrics_8=metrics_8,
        e_obs=e_obs,
        e_road=e_road,
        e_obs_shuf=e_obs[perm],
        e_road_shuf=e_road[perm],
        eval_indices=eval_indices,
        prev_indices=prev_indices,
        eval_log_ids=eval_log_ids,
        weight_grid=((0.20, 0.10), (0.50, 0.25)),
        n_boot=200,
        seed=0,
    )
    assert res_signal["exp1_headroom"]["failure_headroom"]["pct_fail_fixable_safe"] == pytest.approx(1.0)
    assert res_signal["oof_eval"]["oof_available"] is True
    assert res_signal["oof_eval"]["n_folds"] == 5
    sc = res_signal["selected_config"]
    assert sc["verdict"] == "CONFIRMED_GO"
    assert sc["dEPDMS_vs_base"]["delta_mean"] > 0.10
    assert sc["dEPDMS_vs_shuffled"]["delta_mean"] > 0.10
    assert sc["dEPDMS_vs_slowdown"]["delta_mean"] > 0.05
    assert sc["dEPDMS_vs_slowdown_same"]["delta_mean"] > 0.02
    assert res_signal["oof_eval"]["slowdown_rand_change_rate"] == pytest.approx(res_signal["oof_eval"]["geo_change_rate"])
    assert res_signal["oof_eval"]["pct_geo_interventions_with_shorter_cand"] == pytest.approx(1.0)

    # Small-log subset (< 10 logs, e.g. 6 logs) with the same strong signal must cap at EXPLORATORY_SIGNAL
    sub_mask = np.isin(eval_log_ids, [f"log_{k}" for k in range(6)])
    sub_eval_indices = eval_indices[sub_mask]
    sub_prev_indices = prev_indices[sub_mask]
    sub_eval_log_ids = [lid for lid, keep in zip(eval_log_ids, sub_mask) if keep]
    res_small = evaluate_proposal_experiments(
        pdm_scores=pdm_scores,
        proposals=proposals,
        metrics_8=metrics_8,
        e_obs=e_obs,
        e_road=e_road,
        e_obs_shuf=e_obs[perm],
        e_road_shuf=e_road[perm],
        eval_indices=sub_eval_indices,
        prev_indices=sub_prev_indices,
        eval_log_ids=sub_eval_log_ids,
        weight_grid=((0.20, 0.10), (0.50, 0.25)),
        n_boot=200,
        seed=0,
    )
    assert res_small["selected_config"]["verdict"] == "EXPLORATORY_SIGNAL"

    # Pure random noise BEV across 20 seeds with full grid must yield 0/20 false CONFIRMED_GO
    confirmed_false_positives = 0
    noise_deltas_vs_shuf = []
    for s in range(20):
        noise_rng = np.random.default_rng(1000 + s)
        e_obs_noise = noise_rng.uniform(0.0, 1.0, size=(n_all, m_prop)).astype(np.float32)
        e_road_noise = np.zeros_like(e_road)
        res_noise = evaluate_proposal_experiments(
            pdm_scores=pdm_scores,
            proposals=proposals,
            metrics_8=metrics_8,
            e_obs=e_obs_noise,
            e_road=e_road_noise,
            e_obs_shuf=e_obs_noise[perm],
            e_road_shuf=e_road_noise[perm],
            eval_indices=eval_indices,
            prev_indices=prev_indices,
            eval_log_ids=eval_log_ids,
            n_boot=200,
            seed=s,
        )
        if res_noise["selected_config"]["verdict"] == "CONFIRMED_GO":
            confirmed_false_positives += 1
        noise_deltas_vs_shuf.append(res_noise["selected_config"]["dEPDMS_vs_shuffled"]["delta_mean"])
    assert confirmed_false_positives == 0
    assert abs(float(np.mean(noise_deltas_vs_shuf))) < 0.03

    # Log-clustered bootstrap reports exact number of logs
    ci = log_clustered_bootstrap_ci(np.ones(len(eval_log_ids)), np.zeros(len(eval_log_ids)), eval_log_ids, n_boot=50)
    assert ci["n_logs"] == n_logs
    assert ci["delta_mean"] == pytest.approx(1.0)
