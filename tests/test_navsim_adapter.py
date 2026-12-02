"""Unit tests for S-curve/anchor proposals, NAVSIM Stage-1 fetcher, and submission score helpers."""

from __future__ import annotations

import io
import pickle
import sys
import types

import numpy as np
import torch

from geoverify4d.planners.proposals import (
    AnchorVocabularyProposalGenerator,
    MultimodalSplineProposalGenerator,
    build_kmeans_vocabulary,
)
from scripts.fetch_navhard_stage1_sensors import (
    _find_extracted_sensor_root,
    camera_split_url,
    select_needed_camera_splits,
)
from scripts.score_navhard_submissions import load_poses_pickle, parse_navsim_score_csv


def test_multimodal_spline_and_anchor_proposals():
    ego_kin = torch.zeros(2, 4, 5)
    ego_kin[:, :, 0] = 8.0
    gen = MultimodalSplineProposalGenerator(horizon=8, num_proposals=64)
    props = gen.generate(ego_kin)
    assert props.shape == (2, 64, 8, 3)
    assert torch.isfinite(props).all()

    # S-curve proposals (second half) should reach significant lateral offset with straightened final heading
    scurves = props[0, 32:]
    assert scurves[:, -1, 1].abs().max() > 3.0
    assert scurves[:, -1, 2].abs().max() < 0.05

    # Anchor vocabulary k-means clustering
    fake_trajs = props.reshape(-1, 8, 3).numpy()
    vocab = build_kmeans_vocabulary(fake_trajs, num_anchors=16)
    assert vocab.shape == (16, 8, 3)
    anchor_gen = AnchorVocabularyProposalGenerator(vocab)
    anchored = anchor_gen.generate(ego_kin)
    assert anchored.shape == (2, 16, 8, 3)


def test_parse_navsim_score_csv_reads_official_summary_rows(tmp_path):
    csv_p = tmp_path / "navhard.csv"
    csv_p.write_text(
        ",token,valid,score,no_at_fault_collisions_stage_one,no_at_fault_collisions_stage_two\n"
        "0,tok_scene_1,True,0.10,0.20,\n"
        "1,extended_pdm_score_stage_one,True,0.42,0.90,\n"
        "2,extended_pdm_score_stage_two,True,0.55,,0.95\n"
        "3,extended_pdm_score_combined,True,0.28,0.90,0.95\n",
        encoding="utf-8",
    )
    row = parse_navsim_score_csv(csv_p, "ltf_3d_single_calib")
    assert row["variant"] == "ltf_3d_single_calib"
    assert np.isclose(row["epdms"], 0.28)
    assert np.isclose(row["epdms_stage1"], 0.42)
    assert np.isclose(row["epdms_stage2"], 0.55)
    assert np.isclose(row["no_at_fault_collisions_stage_one"], 0.90)
    assert np.isclose(row["no_at_fault_collisions_stage_two"], 0.95)


def test_select_needed_camera_splits_maps_missing_logs():
    split_map = {
        "openscene_sensor_test_10": ["log_a", "log_b"],
        "openscene_sensor_test_2": ["log_c", "log_d"],
        "openscene_sensor_test_0": ["log_e"],
    }
    selected = select_needed_camera_splits(["log_c", "log_a"], split_map)
    assert selected == [
        ("openscene_sensor_test_2", ["log_c"]),
        ("openscene_sensor_test_10", ["log_a"]),
    ]
    assert select_needed_camera_splits([], split_map) == []


def test_find_extracted_sensor_root_handles_nested_test_dir(tmp_path):
    log_name = "2021.05.25.14.26.37_veh-27_04122_04279"
    cam_dir = tmp_path / "openscene-v1.1" / "sensor_blobs" / "test" / log_name / "CAM_F0"
    cam_dir.mkdir(parents=True)
    (cam_dir / "frame.jpg").write_bytes(b"jpg")

    found = _find_extracted_sensor_root(tmp_path, [log_name])
    assert found == tmp_path / "openscene-v1.1" / "sensor_blobs" / "test"
    assert (found / log_name / "CAM_F0" / "frame.jpg").is_file()


def test_camera_split_url_maps_json_keys():
    expected = (
        "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
        "openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_29.tgz"
    )
    assert camera_split_url("openscene_sensor_test_29") == expected
    assert camera_split_url("openscene_sensor_test_camera_29") == expected


def test_load_poses_pickle_cross_numpy_compat(tmp_path, monkeypatch):
    from scripts.score_navhard_submissions import _NumpyCompatUnpickler

    arr = np.arange(24, dtype=np.float32).reshape(8, 3)
    raw = pickle.dumps({"first_stage": {"t1": arr}, "second_stage": {"t2": arr}})
    raw = raw.replace(b"numpy.core.", b"numpy._core.")
    pkl_p = tmp_path / "poses_test.pkl"
    pkl_p.write_bytes(raw)

    loaded = load_poses_pickle(pkl_p)
    assert np.allclose(loaded["first_stage"]["t1"], arr)
    assert np.allclose(loaded["second_stage"]["t2"], arr)

    sentinel = object()
    dummy_mod = types.ModuleType("numpy.core._compat_dummy")
    dummy_mod.Sentinel = sentinel
    monkeypatch.setitem(sys.modules, "numpy.core._compat_dummy", dummy_mod)
    resolved = _NumpyCompatUnpickler(io.BytesIO(raw)).find_class("numpy._core._compat_dummy", "Sentinel")
    assert resolved is sentinel
