"""Unit and integration tests for NAVSIM v2 adapter, S-curve/anchor proposals, and 3-param calibrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from geoverify4d.adapters.navsim_agent import GeoVerify4DNavsimAgent
from geoverify4d.config import GeoVerifyConfig
from geoverify4d.models.forecaster_4d import GeoForecaster4D
from geoverify4d.models.verifier import GeoEnergyVerifier4D
from geoverify4d.planners.proposals import (
    AnchorVocabularyProposalGenerator,
    MultimodalSplineProposalGenerator,
    build_kmeans_vocabulary,
)
from scripts.calibrate_navsim import calibrate_three_lambdas
from scripts.fetch_navhard_stage1_sensors import (
    _find_extracted_sensor_root,
    camera_split_url,
    select_needed_camera_splits,
)
from scripts.score_navhard_submissions import load_poses_pickle, parse_navsim_score_csv


@dataclass
class _MockCam:
    image: np.ndarray
    intrinsics: np.ndarray
    sensor2ego_rotation: np.ndarray
    sensor2ego_translation: np.ndarray


@dataclass
class _MockCameras:
    cam_l0: _MockCam
    cam_f0: _MockCam
    cam_r0: _MockCam


@dataclass
class _MockEgoStatus:
    ego_velocity: np.ndarray
    ego_acceleration: np.ndarray
    ego_yaw_rate: float | None
    driving_command: np.ndarray
    ego_pose: np.ndarray | None = None


@dataclass
class _MockAgentInput:
    cameras: List[_MockCameras]
    ego_statuses: List[_MockEgoStatus]


def _make_mock_agent_input(num_hist: int = 4) -> _MockAgentInput:
    K = np.array([[240.0, 0.0, 160.0], [0.0, 240.0, 90.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    t = np.array([1.6, 0.0, 1.5], dtype=np.float32)
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    cam = _MockCam(img, K, R, t)
    cams = [_MockCameras(cam, cam, cam) for _ in range(num_hist)]
    egos = [
        _MockEgoStatus(
            ego_velocity=np.array([7.5, 0.0], dtype=np.float32),
            ego_acceleration=np.array([0.1, 0.0], dtype=np.float32),
            ego_yaw_rate=0.0,
            driving_command=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        )
        for _ in range(num_hist)
    ]
    return _MockAgentInput(cameras=cams, ego_statuses=egos)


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


def test_navsim_agent_end_to_end_and_horizon_adaptation(tmp_path):
    # Create a 6-step checkpoint (e.g., pretrained on nuScenes) and load into 8-step NAVSIM v2 agent
    cfg6 = GeoVerifyConfig.from_yaml("configs/default.yaml")
    f6 = GeoForecaster4D(cfg6.bev, cfg6.model, visual_dim=128, horizon=6, num_cams=3)
    v6 = GeoEnergyVerifier4D(cfg6.bev, cfg6.model, visual_dim=128, horizon=6)
    ckpt_path = tmp_path / "h6_ckpt.pt"
    torch.save({"forecaster": f6.state_dict(), "verifier": v6.state_dict()}, ckpt_path)

    agent = GeoVerify4DNavsimAgent(
        config_path="configs/navsim_v2.yaml",
        checkpoint_path=str(ckpt_path),
        device="cpu",
        use_mock_encoders=True,
    )
    sc = agent.get_sensor_config()
    assert sc.cam_f0 == [0, 1, 2, 3]
    assert sc.cam_l0 == [0, 1, 2, 3]
    assert sc.cam_r0 == [0, 1, 2, 3]
    assert sc.lidar_pc is False

    traj = agent.compute_trajectory(_make_mock_agent_input())
    assert traj.poses.shape == (8, 3)
    assert np.isfinite(traj.poses).all()

    # External proposal provider plug-in (simulating DiffusionDrive / ActWorld-JEPA)
    ext_props = np.zeros((12, 8, 3), dtype=np.float32)
    ext_props[:, :, 0] = np.linspace(2.0, 20.0, 8)[None, :]
    ext_scores = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    agent_plug = GeoVerify4DNavsimAgent(
        config_path="configs/navsim_v2.yaml",
        external_proposal_fn=lambda _inp: (ext_props, ext_scores),
        device="cpu",
        use_mock_encoders=True,
    )
    traj_plug = agent_plug.compute_trajectory(_make_mock_agent_input())
    assert traj_plug.poses.shape == (8, 3)
    assert np.isfinite(traj_plug.poses).all()


def test_calibrate_three_lambdas():
    torch.manual_seed(0)
    N, M = 32, 16
    base = torch.randn(N, M) * 0.2
    e_obs = torch.rand(N, M)
    e_road = torch.rand(N, M) * 0.5
    d_sem = torch.randn(N, M) * 0.3
    # True EPDMS rewards low obstacle/road energy and high semantic alignment
    epdms = torch.sigmoid(base - 3.5 * e_obs - 1.5 * e_road + 0.8 * d_sem)

    l_obs, l_road, l_sem = calibrate_three_lambdas(base, e_obs, e_road, d_sem, epdms, steps=200)
    assert l_obs > l_road > 0.0
    assert l_sem > 0.0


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
    row = parse_navsim_score_csv(csv_p, "ltf_geoverify4d")
    assert row["variant"] == "ltf_geoverify4d"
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
    import io
    import pickle
    import sys
    import types

    from scripts.score_navhard_submissions import _NumpyCompatUnpickler

    arr = np.arange(24, dtype=np.float32).reshape(8, 3)
    raw = pickle.dumps({"first_stage": {"t1": arr}, "second_stage": {"t2": arr}})
    raw = raw.replace(b"numpy.core.", b"numpy._core.")
    pkl_p = tmp_path / "poses_test.pkl"
    pkl_p.write_bytes(raw)

    # Real round-trip check
    loaded = load_poses_pickle(pkl_p)
    assert np.allclose(loaded["first_stage"]["t1"], arr)
    assert np.allclose(loaded["second_stage"]["t2"], arr)

    # Exercise the exact ModuleNotFoundError fallback branch (numpy._core.* -> numpy.core.*)
    sentinel = object()
    dummy_mod = types.ModuleType("numpy.core._compat_dummy")
    dummy_mod.Sentinel = sentinel
    monkeypatch.setitem(sys.modules, "numpy.core._compat_dummy", dummy_mod)
    resolved = _NumpyCompatUnpickler(io.BytesIO(raw)).find_class("numpy._core._compat_dummy", "Sentinel")
    assert resolved is sentinel


def test_extract_command_and_kinematics_wrapped_yaw_rate_from_ego_pose():
    from geoverify4d.adapters.navsim_agent import _extract_command_and_kinematics

    # Simulate turning across +/-pi wrap boundary with ego_yaw_rate omitted (as in NAVSIM EgoStatus)
    headings = [3.05, 3.12, -3.09, -3.02]  # +0.07 to +0.073 rad per 0.5s (~ +0.14 rad/s)
    statuses = [
        _MockEgoStatus(
            ego_velocity=np.array([8.0, 0.0], dtype=np.float32),
            ego_acceleration=np.array([0.0, 0.0], dtype=np.float32),
            ego_yaw_rate=None,
            driving_command=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            ego_pose=np.array([float(i * 4.0), 0.0, h], dtype=np.float32),
        )
        for i, h in enumerate(headings)
    ]
    ego_kin, cmd = _extract_command_and_kinematics(statuses, dt=0.5)
    assert cmd == 1
    assert ego_kin.shape == (1, 4, 5)
    # Wrapped angular difference across pi -> -pi yields positive ~ +0.14 rad/s, NOT giant negative jump!
    assert torch.all(ego_kin[0, :, 4] > 0.10)
    assert torch.all(ego_kin[0, :, 4] < 0.20)


def test_build_oracle_navsim_bevs_transforms_and_splats():
    from geoverify4d.config import BEVConfig
    from scripts.eval_navhard_oracle4d import build_oracle_navsim_bevs

    bev_cfg = BEVConfig()
    bev_t0 = torch.zeros(2, bev_cfg.nx, bev_cfg.ny, dtype=torch.float32)
    bev_t0[1, 15:65, 30:50] = 0.90  # Ground road

    # Ego at global (100, 50), heading = +pi/2 (facing global +y)
    ego_xyh = (100.0, 50.0, float(np.pi / 2.0))

    # Moving car 12m ahead in ego +x (= global (100, 62)) moving forward in ego +x at 8 m/s (= global vy = +8)
    # Static car at ego (+16, +4) (= global (96, 66)) with vel = 0
    ix_mov = int((12.0 - bev_cfg.x_min) / bev_cfg.resolution)
    iy_mov = int((0.0 - bev_cfg.y_min) / bev_cfg.resolution)
    ix_stat = int((16.0 - bev_cfg.x_min) / bev_cfg.resolution)
    iy_stat = int((4.0 - bev_cfg.y_min) / bev_cfg.resolution)
    bev_t0[0, ix_mov - 1 : ix_mov + 2, iy_mov - 1 : iy_mov + 2] = 0.95
    bev_t0[0, ix_stat - 1 : ix_stat + 2, iy_stat - 1 : iy_stat + 2] = 0.95

    curr_objs = [
        (100.0, 62.0, float(np.pi / 2.0), 4.2, 2.0, 0.0, 8.0),
        (96.0, 66.0, float(np.pi / 2.0), 4.2, 2.0, 0.0, 0.0),
    ]
    fut_objs = [
        [
            (100.0, 62.0 + 8.0 * (0.5 * (h + 1)), float(np.pi / 2.0), 4.2, 2.0, 0.0, 8.0),
            (96.0, 66.0, float(np.pi / 2.0), 4.2, 2.0, 0.0, 0.0),
        ]
        for h in range(8)
    ]
    p_flow, p_gtbox = build_oracle_navsim_bevs(bev_t0, ego_xyh, curr_objs, fut_objs, bev_cfg, horizon=8, dt=0.5)
    assert p_flow.shape == (8, 2, bev_cfg.nx, bev_cfg.ny)
    assert p_gtbox.shape == (8, 2, bev_cfg.nx, bev_cfg.ny)

    # At h=1 (t=1.0s), moving car moves from x=12m -> x=20m (+16 cells) cleanly without ghosting
    ix_20 = int((20.0 - bev_cfg.x_min) / bev_cfg.resolution)
    assert p_flow[1, 0, ix_mov, iy_mov].item() < 0.01
    assert p_flow[1, 0, ix_20, iy_mov].item() > 0.90
    assert p_gtbox[1, 0, ix_mov, iy_mov].item() < 0.01
    assert p_gtbox[1, 0, ix_20, iy_mov].item() > 0.90

    # Static car remains fixed at (16, 4) across all steps
    assert (p_flow[:, 0, ix_stat, iy_stat] > 0.90).all()
    assert (p_gtbox[:, 0, ix_stat, iy_stat] > 0.90).all()
