"""Pure-JSON nuScenes-mini index and cached multi-frame 4D dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from geoverify4d.config import BEVConfig


def _quat_wxyz_to_matrix(q_wxyz: Sequence[float]) -> np.ndarray:
    """Convert nuScenes quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = map(float, q_wxyz)
    return Rotation.from_quat([x, y, z, w]).as_matrix().astype(np.float32)


def _pose_to_matrix(translation: Sequence[float], rotation_wxyz: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = _quat_wxyz_to_matrix(rotation_wxyz)
    T[:3, 3] = np.asarray(translation, dtype=np.float32)
    return T


def _yaw_from_matrix(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _infer_command(expert_traj: np.ndarray, lat_thresh: float = 2.0) -> int:
    """Infer high-level driving command (0: STRAIGHT, 1: LEFT, 2: RIGHT) from future endpoint."""
    end_y = float(expert_traj[-1, 1])
    if end_y > lat_thresh:
        return 1
    if end_y < -lat_thresh:
        return 2
    return 0


@dataclass
class FrameWindow:
    """A continuous temporal window (T_hist past+current, H_fut future) within one nuScenes scene."""

    scene_name: str
    sample_token: str
    split: str
    history_tokens: List[str]
    future_tokens: List[str]


class NuScenesMiniIndex:
    """Zero-dependency pure-JSON parser for nuScenes v1.0-mini (and v1.0-trainval tables)."""

    OBSTACLE_PREFIXES = (
        "vehicle.",
        "human.pedestrian.",
        "movable_object.",
    )

    def __init__(
        self,
        dataroot: str | Path,
        version: str = "v1.0-mini",
        front_cameras: Tuple[str, ...] = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
        val_scene_count: Optional[int] = None,
    ) -> None:
        self.dataroot = Path(dataroot)
        self.version_dir = self.dataroot / version
        if not self.version_dir.exists():
            raise FileNotFoundError(f"nuScenes metadata directory not found: {self.version_dir}")
        self.front_cameras = front_cameras

        self.tables: Dict[str, Dict[str, dict]] = {}
        for name in (
            "scene",
            "sample",
            "sample_data",
            "calibrated_sensor",
            "ego_pose",
            "sample_annotation",
            "instance",
            "category",
        ):
            with open(self.version_dir / f"{name}.json", "r", encoding="utf-8") as f:
                rows = json.load(f)
            self.tables[name] = {row["token"]: row for row in rows}

        # Group sample_data keyframes by (sample_token, channel)
        self.cam_sd_by_sample: Dict[Tuple[str, str], dict] = {}
        for sd in self.tables["sample_data"].values():
            if not sd.get("is_key_frame", False):
                continue
            # channel is stored in filename path like samples/CAM_FRONT/...
            channel = sd["filename"].split("/")[1] if "/" in sd["filename"] else ""
            if channel in self.front_cameras:
                self.cam_sd_by_sample[(sd["sample_token"], channel)] = sd

        # Group annotations by sample_token
        self.anns_by_sample: Dict[str, List[dict]] = {}
        for ann in self.tables["sample_annotation"].values():
            self.anns_by_sample.setdefault(ann["sample_token"], []).append(ann)

        # Deterministic scene-level train/val split
        scenes = sorted(self.tables["scene"].values(), key=lambda s: s["name"])
        if val_scene_count is None:
            n_val = max(1, int(round(0.18 * len(scenes)))) if len(scenes) > 20 else min(2, max(1, len(scenes) - 1))
        else:
            n_val = min(max(1, val_scene_count), max(1, len(scenes) - 1))
        self.val_scenes = {s["name"] for s in scenes[-n_val:]}
        self.scenes = scenes

    def build_windows(
        self,
        num_history_frames: int = 4,
        future_horizon: int = 6,
        max_scenes: Optional[int] = None,
        require_files_exist: bool = True,
    ) -> List[FrameWindow]:
        """Build continuous sliding windows strictly within each scene."""
        windows: List[FrameWindow] = []
        if max_scenes is not None and max_scenes < len(self.scenes):
            n_val_pick = min(len(self.val_scenes), max(1, max_scenes // 3))
            n_train_pick = max_scenes - n_val_pick
            train_pool = [s for s in self.scenes if s["name"] not in self.val_scenes]
            val_pool = [s for s in self.scenes if s["name"] in self.val_scenes]
            scene_list = train_pool[:n_train_pick] + val_pool[:n_val_pick]
        else:
            scene_list = self.scenes

        for scene in scene_list:
            tokens: List[str] = []
            tok = scene["first_sample_token"]
            while tok:
                tokens.append(tok)
                tok = self.tables["sample"][tok]["next"]

            split = "val" if scene["name"] in self.val_scenes else "train"
            min_idx = num_history_frames - 1
            max_idx = len(tokens) - future_horizon - 1
            for t in range(min_idx, max_idx + 1):
                hist_toks = tokens[t - num_history_frames + 1 : t + 1]
                fut_toks = tokens[t + 1 : t + 1 + future_horizon]
                # Ensure all front cameras exist (and optionally exist on disk for partial trainval blobs)
                ok = True
                for s_tok in hist_toks + fut_toks:
                    for ch in self.front_cameras:
                        sd = self.cam_sd_by_sample.get((s_tok, ch))
                        if sd is None:
                            ok = False
                            break
                        if require_files_exist and not (self.dataroot / sd["filename"]).exists():
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    windows.append(
                        FrameWindow(
                            scene_name=scene["name"],
                            sample_token=tokens[t],
                            split=split,
                            history_tokens=hist_toks,
                            future_tokens=fut_toks,
                        )
                    )

        # If partial dataset blobs leave train or val empty, auto-split available scenes cleanly
        has_train = any(w.split == "train" for w in windows)
        has_val = any(w.split == "val" for w in windows)
        if windows and (not has_train or not has_val):
            avail_scenes = sorted({w.scene_name for w in windows})
            if len(avail_scenes) >= 2:
                n_val = max(1, int(round(0.18 * len(avail_scenes))))
                val_set = set(avail_scenes[-n_val:])
                for w in windows:
                    w.split = "val" if w.scene_name in val_set else "train"
        return windows

    def get_camera_frame(
        self, sample_token: str, channel: str
    ) -> Tuple[Path, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
        """Return (image_path, K (3,3), T_cam_to_ego (4,4), T_ego_to_global (4,4), (H, W))."""
        sd = self.cam_sd_by_sample[(sample_token, channel)]
        cs = self.tables["calibrated_sensor"][sd["calibrated_sensor_token"]]
        ep = self.tables["ego_pose"][sd["ego_pose_token"]]

        img_path = self.dataroot / sd["filename"]
        K = np.asarray(cs["camera_intrinsic"], dtype=np.float32)
        T_cam_to_ego = _pose_to_matrix(cs["translation"], cs["rotation"])
        T_ego_to_global = _pose_to_matrix(ep["translation"], ep["rotation"])
        hw = (int(sd["height"]), int(sd["width"]))
        return img_path, K, T_cam_to_ego, T_ego_to_global, hw

    def get_ego_pose(self, sample_token: str) -> np.ndarray:
        """Return T_ego_to_global (4, 4) using CAM_FRONT ego pose at the keyframe."""
        sd = self.cam_sd_by_sample[(sample_token, self.front_cameras[1])]
        ep = self.tables["ego_pose"][sd["ego_pose_token"]]
        return _pose_to_matrix(ep["translation"], ep["rotation"])

    def get_window_kinematics_and_expert(
        self,
        window: FrameWindow,
        dt: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray, int, List[np.ndarray]]:
        """Compute ego kinematic history, expert trajectory in t=0 frame, command, and T_{fut->ref}."""
        T_ref_to_global = self.get_ego_pose(window.history_tokens[-1])
        T_global_to_ref = np.linalg.inv(T_ref_to_global).astype(np.float32)

        # History poses in t=0 ego frame
        hist_xy = []
        hist_yaw = []
        for tok in window.history_tokens:
            T_rel = T_global_to_ref @ self.get_ego_pose(tok)
            hist_xy.append(T_rel[:2, 3])
            hist_yaw.append(_yaw_from_matrix(T_rel[:3, :3]))
        hist_xy_arr = np.stack(hist_xy, axis=0)  # (T_hist, 2)
        hist_yaw_arr = np.asarray(hist_yaw, dtype=np.float32)

        vel = np.zeros_like(hist_xy_arr)
        vel[1:] = (hist_xy_arr[1:] - hist_xy_arr[:-1]) / dt
        vel[0] = vel[1] if len(vel) > 1 else 0.0
        acc = np.zeros_like(hist_xy_arr)
        acc[1:] = (vel[1:] - vel[:-1]) / dt
        yaw_rate = np.zeros(len(hist_yaw_arr), dtype=np.float32)
        if len(hist_yaw_arr) > 1:
            dyaw = np.arctan2(np.sin(np.diff(hist_yaw_arr)), np.cos(np.diff(hist_yaw_arr)))
            yaw_rate[1:] = dyaw / dt
        ego_kin = np.concatenate([vel, acc, yaw_rate[:, None]], axis=1).astype(np.float32)

        # Future expert trajectory + relative transforms T_{fut->ref}
        expert = []
        T_fut_to_ref_list: List[np.ndarray] = []
        for tok in window.future_tokens:
            T_rel = T_global_to_ref @ self.get_ego_pose(tok)
            T_fut_to_ref_list.append(T_rel.astype(np.float32))
            expert.append([float(T_rel[0, 3]), float(T_rel[1, 3]), _yaw_from_matrix(T_rel[:3, :3])])
        expert_traj = np.asarray(expert, dtype=np.float32)
        command = _infer_command(expert_traj)
        return ego_kin, expert_traj, command, T_fut_to_ref_list

    def get_eval_gt_boxes_in_ref(
        self,
        window: FrameWindow,
        max_dist: float = 40.0,
    ) -> List[List[List[float]]]:
        """Return evaluation-only GT obstacle OBBs [cx, cy, yaw, length, width] in t=0 ego frame."""
        T_ref_to_global = self.get_ego_pose(window.history_tokens[-1])
        T_global_to_ref = np.linalg.inv(T_ref_to_global).astype(np.float32)

        boxes_per_step: List[List[List[float]]] = []
        for tok in window.future_tokens:
            step_boxes: List[List[float]] = []
            for ann in self.anns_by_sample.get(tok, []):
                inst = self.tables["instance"][ann["instance_token"]]
                cat_name = self.tables["category"][inst["category_token"]]["name"]
                if not cat_name.startswith(self.OBSTACLE_PREFIXES):
                    continue
                if int(ann.get("num_lidar_pts", 1)) + int(ann.get("num_radar_pts", 0)) <= 0:
                    continue

                T_box_global = _pose_to_matrix(ann["translation"], ann["rotation"])
                T_box_ref = T_global_to_ref @ T_box_global
                cx, cy = float(T_box_ref[0, 3]), float(T_box_ref[1, 3])
                if np.hypot(cx, cy) > max_dist:
                    continue
                yaw = _yaw_from_matrix(T_box_ref[:3, :3])
                w, l = float(ann["size"][0]), float(ann["size"][1])
                step_boxes.append([cx, cy, yaw, l, w])
            boxes_per_step.append(step_boxes)
        return boxes_per_step


class CachedGeoVerifyDataset(Dataset):
    """Loads pre-extracted frozen V-JEPA2 + Depth Anything V2 4D BEV caches."""

    def __init__(self, cache_dir: str | Path, split: str = "train") -> None:
        root = Path(cache_dir)
        self.cache_dir = root / split
        train_files = sorted((root / "train").glob("*.pt"))
        val_files = sorted((root / "val").glob("*.pt"))

        if not val_files and train_files:
            scenes = sorted({f.stem.split("_")[0] for f in train_files})
            if len(scenes) >= 2:
                n_val = max(1, int(round(0.18 * len(scenes))))
                val_set = set(scenes[-n_val:])
                if split == "val":
                    self.files = [f for f in train_files if f.stem.split("_")[0] in val_set]
                elif split == "train":
                    self.files = [f for f in train_files if f.stem.split("_")[0] not in val_set]
                else:
                    self.files = sorted(self.cache_dir.glob("*.pt"))
            else:
                self.files = sorted(self.cache_dir.glob("*.pt"))
        else:
            self.files = sorted(self.cache_dir.glob("*.pt"))

        if not self.files:
            raise FileNotFoundError(f"No cached .pt files found for split='{split}' in {root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        item = torch.load(self.files[idx], map_location="cpu", weights_only=False)
        return {
            "vis_tokens": item["vis_tokens"].float(),
            "z_fut_pooled": item["z_fut_pooled"].float(),
            "bev_t0": item["bev_t0"].float(),
            "vis_t0": item["vis_t0"].float(),
            "bev_future": item["bev_future"].float(),
            "vis_future": item["vis_future"].float(),
            "ego_kin": item["ego_kin"].float(),
            "expert_traj": item["expert_traj"].float(),
            "command": int(item["command"]),
            "gt_boxes": item.get("gt_boxes", []),
            "sample_id": item.get("sample_id", self.files[idx].stem),
        }


def collate_geoverify_batch(batch: List[dict]) -> dict:
    """Custom collate preserving variable-length eval-only GT OBB lists."""
    return {
        "vis_tokens": torch.stack([b["vis_tokens"] for b in batch], dim=0),
        "z_fut_pooled": torch.stack([b["z_fut_pooled"] for b in batch], dim=0),
        "bev_t0": torch.stack([b["bev_t0"] for b in batch], dim=0),
        "vis_t0": torch.stack([b["vis_t0"] for b in batch], dim=0),
        "bev_future": torch.stack([b["bev_future"] for b in batch], dim=0),
        "vis_future": torch.stack([b["vis_future"] for b in batch], dim=0),
        "ego_kin": torch.stack([b["ego_kin"] for b in batch], dim=0),
        "expert_traj": torch.stack([b["expert_traj"] for b in batch], dim=0),
        "command": torch.tensor([b["command"] for b in batch], dtype=torch.long),
        "gt_boxes": [b["gt_boxes"] for b in batch],
        "sample_id": [b["sample_id"] for b in batch],
    }
