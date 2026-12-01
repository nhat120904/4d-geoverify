"""Dump official Drive-JEPA (ViT-L, NAVSIM v2) trajectories on navhard_two_stage into poses_drivejepa_base.pkl."""

from __future__ import annotations

import argparse
from dataclasses import fields
import functools
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from tqdm import tqdm


def patch_scene_metadata_compat(scene_metadata_cls: type) -> None:
    """Fix the `corresponding_orignal_scene` typo in older NAVSIM v2 forks idempotently."""
    if getattr(scene_metadata_cls, "_geoverify_compat_patched", False):
        return
    valid_fields = {f.name for f in fields(scene_metadata_cls)}
    if "corresponding_original_scene" in valid_fields:
        return

    orig_init = scene_metadata_cls.__init__

    @functools.wraps(orig_init)
    def _compat_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if "corresponding_original_scene" in kwargs and "corresponding_orignal_scene" in valid_fields:
            kwargs.setdefault("corresponding_orignal_scene", kwargs.pop("corresponding_original_scene"))
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_fields}
        orig_init(self, *args, **filtered_kwargs)

    scene_metadata_cls.__init__ = _compat_init
    scene_metadata_cls._geoverify_compat_patched = True


def ensure_cam_b0_placeholder(agent_input: Any) -> Any:
    """Populate a blank cam_b0 placeholder if missing (e.g., Stage-1 front-only downloads).

    DriveJEPA's LoadMultiViewImageFromFiles expects `[b0, f0, l0, r0]` so that
    `features["lidar2img"][:, 1:2]` cleanly indexes `cam_f0`. In ViT-L mode, cam_b0
    pixels are never passed to the image backbone.
    """
    cameras = getattr(agent_input, "cameras", None)
    if not cameras:
        return agent_input

    for cam_frame in cameras:
        cam_b0 = getattr(cam_frame, "cam_b0", None)
        if cam_b0 is None or getattr(cam_b0, "image", None) is not None:
            continue

        cam_f0 = getattr(cam_frame, "cam_f0", None)
        f0_img = getattr(cam_f0, "image", None) if cam_f0 is not None else None
        if f0_img is not None:
            h, w = int(f0_img.shape[0]), int(f0_img.shape[1])
        else:
            h, w = 1080, 1920

        cam_b0.image = np.zeros((h, w, 3), dtype=np.uint8)
        if getattr(cam_b0, "intrinsics", None) is None:
            cam_b0.intrinsics = np.eye(3, dtype=np.float32)
        if getattr(cam_b0, "sensor2lidar_rotation", None) is None:
            cam_b0.sensor2lidar_rotation = np.eye(3, dtype=np.float32)
        if getattr(cam_b0, "sensor2lidar_translation", None) is None:
            cam_b0.sensor2lidar_translation = np.zeros(3, dtype=np.float32)

    return agent_input


def _load_navhard_token_lists(
    manifest_path: Optional[str],
    navsim_devkit_root: Path,
    split: str,
) -> Tuple[Optional[List[str]], List[str], List[str]]:
    """Resolve Stage-1/Stage-2 tokens and log_names cleanly from manifest or NAVSIM split YAML."""
    sf_path = (
        navsim_devkit_root
        / "navsim"
        / "planning"
        / "script"
        / "config"
        / "common"
        / "train_test_split"
        / "scene_filter"
        / f"{split}.yaml"
    )
    if not sf_path.is_file():
        raise FileNotFoundError(f"Missing scene_filter YAML: {sf_path}")
    sf_yaml = yaml.safe_load(sf_path.read_text(encoding="utf-8"))
    log_names = list(sf_yaml.get("log_names") or [])

    if manifest_path and Path(manifest_path).is_file():
        manifest = torch.load(manifest_path, map_location="cpu", weights_only=False)
        s1 = [str(it["token"]) for it in manifest if it["stage"] == "first_stage"]
        s2 = [str(it["token"]) for it in manifest if it["stage"] == "second_stage"]
        if s1 and s2:
            return s1, s2, log_names

    s2_tokens = list(sf_yaml.get("reactive_synthetic_initial_tokens") or [])
    if not s2_tokens:
        raise RuntimeError(
            f"Could not determine Stage-2 reactive tokens from manifest ({manifest_path}) or {sf_path}"
        )
    s1_raw = sf_yaml.get("tokens")
    return (list(s1_raw) if s1_raw else None), s2_tokens, log_names


def _predict_single(
    agent: Any,
    feature_builder: Any,
    agent_input: Any,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ensure_cam_b0_placeholder(agent_input)
    features = feature_builder.compute_features(agent_input)
    if features["lidar2img"].shape[0] != 4:
        raise RuntimeError(
            f"Expected 4 cameras [b0, f0, l0, r0] in features['lidar2img'], got shape {tuple(features['lidar2img'].shape)}"
        )
    batch = {
        k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else v
        for k, v in features.items()
    }
    with torch.no_grad():
        out = agent.forward(batch)

    traj = out["trajectory"].squeeze(0).detach().cpu().numpy().astype(np.float32)
    proposals = out["proposals"].squeeze(0).detach().cpu().numpy().astype(np.float32)
    pdm_score = out["pdm_score"].squeeze(0).detach().cpu().numpy().astype(np.float32)
    return traj, proposals, pdm_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump Drive-JEPA base trajectories for NAVSIM v2")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/drive_jepa/drive_jepa_perception_based_agent_vitl_v2.ckpt",
    )
    parser.add_argument(
        "--drive-jepa-root",
        type=str,
        default="/content/navsim_workspace/Drive-JEPA/navsim_v2",
        help="Path to Drive-JEPA/navsim_v2 (contains ./data/8192.npy and ./vjepa2/configs/...)",
    )
    parser.add_argument(
        "--navsim-devkit-root",
        type=str,
        default=os.environ.get("NAVSIM_DEVKIT_ROOT", "/content/navsim_workspace/navsim"),
        help="Path to autonomousvision/navsim checkout with navhard_two_stage.yaml",
    )
    parser.add_argument("--split", type=str, default="navhard_two_stage")
    parser.add_argument("--manifest", type=str, default="outputs/navhard/navhard_manifest.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/navhard_drivejepa")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    poses_out_path = out_dir / "poses_drivejepa_base.pkl"
    props_out_path = out_dir / "drivejepa_proposals.pkl"

    if args.resume and poses_out_path.is_file() and props_out_path.is_file():
        print(f"[drivejepa] Resuming: already found {poses_out_path} and {props_out_path}")
        return

    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Drive-JEPA checkpoint not found: {ckpt_path}")

    dj_root = Path(args.drive_jepa_root).resolve()
    if not dj_root.is_dir():
        raise FileNotFoundError(f"Drive-JEPA root not found: {dj_root}")

    devkit_root = Path(args.navsim_devkit_root).resolve()
    data_root = Path(os.environ.get("OPENSCENE_DATA_ROOT", "/content/navsim_workspace/dataset")).resolve()
    manifest_resolved = str(Path(args.manifest).resolve()) if args.manifest else None

    stage1_tokens_opt, stage2_tokens, log_names = _load_navhard_token_lists(
        manifest_resolved, devkit_root, args.split
    )

    # DriveJEPAAgent reads relative ./data/8192.npy and ./vjepa2/configs/eval/vitl/in1k.yaml
    os.chdir(dj_root)
    if str(dj_root) not in sys.path:
        sys.path.insert(0, str(dj_root))

    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent
    from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig
    from navsim.common.dataclasses import SceneFilter, SceneMetadata, SensorConfig
    from navsim.common.dataloader import SceneLoader

    patch_scene_metadata_compat(SceneMetadata)

    cfg = DriveJEPAConfig(latent=False)
    agent = DriveJEPAAgent(config=cfg, lr=1e-4, checkpoint_path=str(ckpt_path))
    agent.initialize()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    agent.to(device)
    agent.eval()
    feature_builder = agent.get_feature_builders()[0]

    # Do NOT request cam_b0 from disk because Stage-1 front-camera archives omit CAM_B0;
    # ensure_cam_b0_placeholder() supplies a zero cam_b0 tensor in memory.
    sensor_cfg = SensorConfig(
        cam_f0=[2, 3],
        cam_l0=[3],
        cam_l1=[],
        cam_l2=[],
        cam_r0=[3],
        cam_r1=[],
        cam_r2=[],
        cam_b0=[],
        lidar_pc=[],
    )

    data_path = data_root / "navsim_logs" / "test"
    orig_sensor_path = data_root / "sensor_blobs" / "test"
    synth_sensor_path = data_root / "navhard_two_stage" / "sensor_blobs"
    synth_scenes_path = data_root / "navhard_two_stage" / "synthetic_scene_pickles"

    sf_s1 = SceneFilter(
        num_history_frames=4,
        num_future_frames=8,
        frame_interval=1,
        has_route=True,
        log_names=log_names,
        tokens=stage1_tokens_opt,
        include_synthetic_scenes=False,
    )
    loader_s1 = SceneLoader(
        data_path=data_path,
        sensor_blobs_path=orig_sensor_path,
        synthetic_scenes_path=None,
        scene_filter=sf_s1,
        sensor_config=sensor_cfg,
    )
    s1_tokens = stage1_tokens_opt if stage1_tokens_opt is not None else list(loader_s1.scene_frames_dicts.keys())

    sf_s2 = SceneFilter(
        num_history_frames=4,
        num_future_frames=8,
        frame_interval=1,
        has_route=True,
        log_names=log_names,
        include_synthetic_scenes=True,
        synthetic_scene_tokens=stage2_tokens,
    )
    loader_s2 = SceneLoader(
        data_path=data_path,
        sensor_blobs_path=synth_sensor_path,
        synthetic_scenes_path=synth_scenes_path,
        scene_filter=sf_s2,
        sensor_config=sensor_cfg,
    )
    s2_tokens = [tok for tok in stage2_tokens if tok in loader_s2.synthetic_scenes_tokens]
    if len(s2_tokens) != len(stage2_tokens):
        raise RuntimeError(
            f"Stage-2 token mismatch: loaded {len(s2_tokens)} of {len(stage2_tokens)} synthetic scenes"
        )

    if args.max_tokens is not None:
        s1_tokens = s1_tokens[: args.max_tokens]
        s2_tokens = s2_tokens[: args.max_tokens]

    poses_out: Dict[str, Dict[str, np.ndarray]] = {"first_stage": {}, "second_stage": {}}
    props_out: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {"first_stage": {}, "second_stage": {}}

    for stage_name, loader, tok_list in (
        ("first_stage", loader_s1, s1_tokens),
        ("second_stage", loader_s2, s2_tokens),
    ):
        for tok in tqdm(tok_list, desc=f"Drive-JEPA+{stage_name}"):
            agent_input = loader.get_agent_input_from_token(tok)
            traj, proposals, pdm_score = _predict_single(agent, feature_builder, agent_input, device)
            poses_out[stage_name][tok] = traj
            props_out[stage_name][tok] = {
                "proposals": proposals,
                "pdm_score": pdm_score,
            }

    with open(poses_out_path, "wb") as f:
        pickle.dump(poses_out, f)
    with open(props_out_path, "wb") as f:
        pickle.dump(props_out, f)
    print(
        f"[drivejepa] Saved {len(poses_out['first_stage'])} stage1 + "
        f"{len(poses_out['second_stage'])} stage2 -> {poses_out_path}"
    )


if __name__ == "__main__":
    main()
