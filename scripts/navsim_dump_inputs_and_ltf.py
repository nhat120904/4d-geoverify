"""Phase 1 (runs inside micromamba 'navsim' Py3.9 env): dump navhard_two_stage inputs & LTF base trajectories."""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from typing import Dict, List

import hydra
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from PIL import Image
from tqdm import tqdm

from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.common.dataloader import SceneLoader
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


def _extract_cam_transform(cam) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    rot = getattr(cam, "sensor2lidar_rotation", None)
    trans = getattr(cam, "sensor2lidar_translation", None)
    if rot is not None and trans is not None:
        T[:3, :3] = np.asarray(rot, dtype=np.float32)
        t = np.asarray(trans, dtype=np.float32).copy()
        # sensor2lidar_translation is relative to LiDAR (~1.8m above road)
        if t[2] < 0.5:
            t[2] += 1.80
        T[:3, 3] = t
    return T


def _extract_kin_and_cmd(ego_statuses, dt: float = 0.5) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract ego kinematics (T_hist, 5), ego poses (T_hist, 3), and discrete driving command.

    NAVSIM `EgoStatus` exposes `ego_pose = [x, y, heading]` in the current-frame coordinate system
    (rather than `ego_yaw_rate`), so we compute angular velocity via wrapped finite differences.
    """
    poses = []
    vels = []
    accs = []
    for st in ego_statuses:
        pose = np.asarray(getattr(st, "ego_pose", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(-1)
        poses.append([float(pose[0]), float(pose[1]), float(pose[2])] if pose.size >= 3 else [0.0, 0.0, 0.0])
        vel = np.asarray(getattr(st, "ego_velocity", [0.0, 0.0]), dtype=np.float32).reshape(-1)
        acc = np.asarray(getattr(st, "ego_acceleration", [0.0, 0.0]), dtype=np.float32).reshape(-1)
        vels.append([float(vel[0]), float(vel[1])])
        accs.append([float(acc[0]), float(acc[1])])

    poses_arr = np.asarray(poses, dtype=np.float32)
    T = len(poses_arr)
    yaw_rates = np.zeros(T, dtype=np.float32)
    if T >= 2 and dt > 0.0:
        dh = poses_arr[1:, 2] - poses_arr[:-1, 2]
        dh_wrapped = np.arctan2(np.sin(dh), np.cos(dh))
        yaw_rates[1:] = dh_wrapped / float(dt)
        yaw_rates[0] = yaw_rates[1]

    rows = [
        [vels[i][0], vels[i][1], accs[i][0], accs[i][1], float(yaw_rates[i])]
        for i in range(T)
    ]
    dc = np.asarray(ego_statuses[-1].driving_command).reshape(-1)
    cmd = 0
    if dc.size >= 3:
        if dc[0] > 0.5:
            cmd = 1
        elif dc[2] > 0.5:
            cmd = 2
    return np.asarray(rows, dtype=np.float32), poses_arr, cmd


def _compute_ltf_poses(ltf_agent: TransfuserAgent, agent_input, device: torch.device) -> np.ndarray:
    features: Dict[str, torch.Tensor] = {}
    for builder in ltf_agent.get_feature_builders():
        features.update(builder.compute_features(agent_input))
    batch = {k: v.unsqueeze(0).to(device) for k, v in features.items()}
    with torch.no_grad():
        predictions = ltf_agent.forward(batch)
    return predictions["trajectory"].squeeze(0).detach().cpu().numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump navhard_two_stage inputs and run Latent TransFuser (LTF)")
    parser.add_argument("--ltf-checkpoint", type=str, default="checkpoints/ltf_seed_0.ckpt")
    parser.add_argument("--split", type=str, default="navhard_two_stage")
    parser.add_argument("--output-dir", type=str, default="outputs/navhard")
    parser.add_argument("--fallback-frames-dir", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    args = parser.parse_args()

    devkit_root = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
    data_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.fallback_frames_dir:
        fallback_frames_dir = Path(args.fallback_frames_dir)
    elif Path("/content/navsim_workspace").exists():
        fallback_frames_dir = Path("/content/navsim_workspace/tmp_frames")
    else:
        fallback_frames_dir = out_dir / "frames"

    cfg_dir = str(devkit_root / "navsim" / "planning" / "script" / "config" / "pdm_scoring")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(
            config_name="default_run_create_submission_pickle",
            overrides=[
                f"train_test_split={args.split}",
                "team_name=geoverify4d",
                "authors=research",
                "email=research@example.com",
                "institution=research",
                "country=VN",
            ],
        )

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    sensor_cfg = SensorConfig(
        cam_f0=[0, 1, 2, 3],
        cam_l0=[0, 1, 2, 3],
        cam_l1=False,
        cam_l2=False,
        cam_r0=[0, 1, 2, 3],
        cam_r1=False,
        cam_r2=False,
        cam_b0=False,
        lidar_pc=False,
    )

    data_path = Path(cfg.navsim_log_path)
    if not data_path.exists():
        alt_logs = data_root / "navsim_logs" / "test"
        if alt_logs.exists():
            data_path = alt_logs
    orig_sensor_path = Path(cfg.original_sensor_path)
    if not orig_sensor_path.exists():
        alt_sens = data_root / "sensor_blobs" / "test"
        if alt_sens.exists():
            orig_sensor_path = alt_sens
    synth_sensor_path = Path(cfg.synthetic_sensor_path)

    loader = SceneLoader(
        data_path=data_path,
        scene_filter=scene_filter,
        synthetic_sensor_path=synth_sensor_path,
        original_sensor_path=orig_sensor_path,
        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        sensor_config=sensor_cfg,
    )

    ts = TrajectorySampling(time_horizon=4, interval_length=0.5)
    ltf_agent = TransfuserAgent(
        config=TransfuserConfig(latent=True),
        lr=1e-4,
        checkpoint_path=args.ltf_checkpoint,
        trajectory_sampling=ts,
    )
    ltf_agent.initialize()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ltf_agent.to(device)
    ltf_agent.eval()

    stage1_tokens = list(loader.tokens_stage_one)
    stage2_tokens = list(loader.reactive_tokens_stage_two)
    if args.max_tokens is not None:
        stage1_tokens = stage1_tokens[: args.max_tokens]
        stage2_tokens = stage2_tokens[: args.max_tokens]

    first_stage_preds: Dict[str, Trajectory] = {}
    second_stage_preds: Dict[str, Trajectory] = {}
    manifest: List[dict] = []

    for stage_name, stage_sensor_root, tokens, pred_dict in [
        ("first_stage", orig_sensor_path, stage1_tokens, first_stage_preds),
        ("second_stage", synth_sensor_path, stage2_tokens, second_stage_preds),
    ]:
        for tok in tqdm(tokens, desc=f"LTF+{stage_name}"):
            agent_input = loader.get_agent_input_from_token(tok)
            poses = _compute_ltf_poses(ltf_agent, agent_input, device)
            pred_dict[tok] = Trajectory(poses, ts)

            cam_paths = {}
            Ks, T_c2es = [], []
            for ch_attr in ("cam_l0", "cam_f0", "cam_r0"):
                ch_paths = []
                for t_idx, cam_frame in enumerate(agent_input.cameras[-4:]):
                    cam_obj = getattr(cam_frame, ch_attr)
                    rel_cam_p = getattr(cam_obj, "camera_path", None)
                    direct_p = (stage_sensor_root / rel_cam_p) if rel_cam_p else None
                    if direct_p is not None and direct_p.is_file():
                        img_p = direct_p.resolve()
                    else:
                        tok_dir = fallback_frames_dir / tok
                        tok_dir.mkdir(parents=True, exist_ok=True)
                        img_p = tok_dir / f"{ch_attr}_{t_idx}.jpg"
                        if not img_p.exists():
                            Image.fromarray(cam_obj.image).convert("RGB").save(img_p, quality=92)
                    ch_paths.append(str(img_p))
                    if t_idx == 3:
                        Ks.append(np.asarray(cam_obj.intrinsics, dtype=np.float32))
                        T_c2es.append(_extract_cam_transform(cam_obj))
                cam_paths[ch_attr] = ch_paths

            ego_kin, ego_poses, cmd = _extract_kin_and_cmd(agent_input.ego_statuses[-4:])
            manifest.append(
                {
                    "token": tok,
                    "stage": stage_name,
                    "cam_paths": cam_paths,
                    "Ks": Ks,
                    "T_c2es": T_c2es,
                    "ego_kin": ego_kin,
                    "ego_poses": ego_poses,
                    "command": int(cmd),
                    "ltf_poses": poses,
                }
            )

    torch.save(manifest, out_dir / "navhard_manifest.pt")
    submission = {
        "team_name": "4D-GeoVerify-LTF",
        "authors": "research",
        "email": "research@example.com",
        "institution": "research",
        "country / region": "VN",
        "first_stage_predictions": [first_stage_preds],
        "second_stage_predictions": [second_stage_preds],
    }
    with open(out_dir / "ltf_submission.pkl", "wb") as f:
        pickle.dump(submission, f)
    print(f"[phase1] Dumped {len(manifest)} tokens -> {out_dir / 'navhard_manifest.pt'} and ltf_submission.pkl")


if __name__ == "__main__":
    main()
