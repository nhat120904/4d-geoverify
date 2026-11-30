"""Offline cache extraction using frozen V-JEPA 2 (or DINOv2) + Depth Anything V2 Metric."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.data.nuscenes_dataset import NuScenesMiniIndex
from geoverify4d.encoders.backbones import MetricDepthWrapper, build_visual_encoder
from geoverify4d.geometry.lifting import (
    compute_multiview_visibility_mask,
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen V-JEPA 2 + Metric Depth 4D BEV cache")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataroot", type=str, default="data/nuscenes-mini")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--cache-dir", type=str, default="data/cache/nuscenes_mini")
    parser.add_argument("--encoder", type=str, default=None, choices=["vjepa2", "dinov2"])
    parser.add_argument("--visual-model-id", type=str, default=None)
    parser.add_argument("--depth-model-id", type=str, default=None)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--window-stride", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--val-scenes", type=int, default=None)
    parser.add_argument("--future-horizon", type=int, default=None)
    parser.add_argument("--depth-batch-size", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = GeoVerifyConfig.from_yaml(args.config)
    if args.future_horizon is not None:
        cfg.encoder.future_horizon = args.future_horizon
    if args.encoder is not None:
        cfg.encoder.visual_backend = args.encoder
        if args.encoder == "dinov2" and args.visual_model_id is None:
            cfg.encoder.visual_model_id = "facebook/dinov2-small"
            cfg.encoder.visual_dim = 384
    if args.visual_model_id is not None:
        cfg.encoder.visual_model_id = args.visual_model_id
    if args.depth_model_id is not None:
        cfg.encoder.depth_model_id = args.depth_model_id

    index = NuScenesMiniIndex(
        dataroot=args.dataroot,
        version=args.version,
        front_cameras=cfg.bev.front_cameras,
        val_scene_count=args.val_scenes,
    )
    windows = index.build_windows(
        num_history_frames=cfg.encoder.num_history_frames,
        future_horizon=cfg.encoder.future_horizon,
        max_scenes=args.max_scenes,
        require_files_exist=True,
    )
    if args.window_stride > 1:
        windows = windows[:: args.window_stride]
    if args.max_samples is not None:
        windows = windows[: args.max_samples]

    print(
        f"[cache] Found {len(windows)} continuous windows "
        f"(train={sum(w.split == 'train' for w in windows)}, val={sum(w.split == 'val' for w in windows)})"
    )

    cache_root = Path(args.cache_dir)
    (cache_root / "train").mkdir(parents=True, exist_ok=True)
    (cache_root / "val").mkdir(parents=True, exist_ok=True)

    # Check if all target files already exist in either train/ or val/ (handles auto-split)
    pending_windows = [
        w
        for w in windows
        if not (cache_root / "train" / f"{w.scene_name}_{w.sample_token}.pt").exists()
        and not (cache_root / "val" / f"{w.scene_name}_{w.sample_token}.pt").exists()
    ]
    if not pending_windows:
        print("[cache] All window caches already exist. Skipping extraction.")
        return

    print(f"[cache] Loading frozen visual encoder: {cfg.encoder.visual_backend} ({cfg.encoder.visual_model_id})")
    vis_encoder = build_visual_encoder(
        backend=cfg.encoder.visual_backend,
        model_id=cfg.encoder.visual_model_id,
        device=args.device,
        patch_grid=cfg.encoder.patch_grid,
    )
    print(f"[cache] Loading frozen depth encoder: {cfg.encoder.depth_model_id}")
    depth_encoder = MetricDepthWrapper(model_id=cfg.encoder.depth_model_id, device=args.device)

    # Step 1: Run batched Metric Depth once per unique keyframe across pending windows
    unique_tokens = sorted({tok for w in pending_windows for tok in (w.history_tokens[-1:] + w.future_tokens)})
    lifted_cache: Dict[str, Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[Tuple[int, int]]]] = {}
    all_scales: List[float] = []

    n_cams = len(cfg.bev.front_cameras)
    kf_batch = max(1, args.depth_batch_size // max(1, n_cams))
    print(f"[cache] Extracting & calibrating 3-camera metric depth for {len(unique_tokens)} unique keyframes (batch={kf_batch} kf)...")
    for start in tqdm(range(0, len(unique_tokens), kf_batch), desc="Depth+Lift"):
        tok_chunk = unique_tokens[start : start + kf_batch]
        flat_imgs: List[Image.Image] = []
        meta_chunk = []
        for tok in tok_chunk:
            Ks, T_c2es, hws = [], [], []
            for ch in cfg.bev.front_cameras:
                img_path, K, T_c2e, _, hw = index.get_camera_frame(tok, ch)
                flat_imgs.append(Image.open(img_path).convert("RGB"))
                Ks.append(K)
                T_c2es.append(T_c2e)
                hws.append(hw)
            meta_chunk.append((tok, Ks, T_c2es, hws))

        flat_depths = depth_encoder.estimate_depths(flat_imgs, batch_size=args.depth_batch_size)
        for idx_k, (tok, Ks, T_c2es, hws) in enumerate(meta_chunk):
            depths = flat_depths[idx_k * n_cams : (idx_k + 1) * n_cams]
            pts_ego, scales = lift_multiview_depth_to_ego_points(
                depths,
                Ks,
                T_c2es,
                min_depth=cfg.bev.min_depth,
                max_depth=cfg.bev.max_depth,
                stride=3,
                calibrate_ground=True,
            )
            all_scales.extend(scales)
            lifted_cache[tok] = (pts_ego, Ks, T_c2es, hws)

    print(
        f"[cache] Ground-plane depth calibration scales: "
        f"mean={np.mean(all_scales):.3f}, min={np.min(all_scales):.3f}, max={np.max(all_scales):.3f}"
    )

    # Free depth encoder memory before running visual encoder across windows
    del depth_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 2: Build 4D BEV targets + V-JEPA 2 history/future latents per window
    print(f"[cache] Building 4D BEV + {cfg.encoder.visual_backend} caches for {len(pending_windows)} windows...")
    obs_covs = []
    gnd_covs = []

    for w in tqdm(pending_windows, desc="Windows"):
        out_path = cache_root / w.split / f"{w.scene_name}_{w.sample_token}.pt"

        # History clips: N_cam lists of T_hist PIL images
        hist_clips: List[List[Image.Image]] = []
        fut_clips: List[List[Image.Image]] = []
        for ch in cfg.bev.front_cameras:
            hist_clips.append(
                [Image.open(index.get_camera_frame(tok, ch)[0]).convert("RGB") for tok in w.history_tokens]
            )
            fut_clips.append(
                [Image.open(index.get_camera_frame(tok, ch)[0]).convert("RGB") for tok in w.future_tokens]
            )

        vis_tokens = vis_encoder.encode_clips(hist_clips)  # (N_cam, T_tok, Hp, Wp, D)
        fut_tokens = vis_encoder.encode_clips(fut_clips)  # (N_cam, T_fut_tok, Hp, Wp, D)
        # Pool across cameras and spatial patches -> (T_fut_tok, D)
        z_fut_pooled = fut_tokens.mean(dim=(0, 2, 3))

        # t=0 BEV and visibility
        tok0 = w.history_tokens[-1]
        pts0, Ks0, Tc2e0, hw0 = lifted_cache[tok0]
        bev_t0, _ = splat_points_to_height_stratified_bev(pts0, cfg.bev)
        vis_t0 = compute_multiview_visibility_mask(
            cfg.bev, Ks0, Tc2e0, hw0, obs_bev_ref=bev_t0[0]
        )[None, ...]  # (1, Nx, Ny)

        ego_kin, expert_traj, command, T_fut_to_ref_list = index.get_window_kinematics_and_expert(w)

        # Future 4D BEV targets + radial occlusion-aware visibility masks in t=0 reference frame
        H = cfg.encoder.future_horizon
        bev_future = np.zeros((H, 2, cfg.bev.nx, cfg.bev.ny), dtype=np.float32)
        vis_future = np.zeros((H, 1, cfg.bev.nx, cfg.bev.ny), dtype=np.float32)
        for t_idx, (f_tok, T_f2r) in enumerate(zip(w.future_tokens, T_fut_to_ref_list)):
            pts_f, Ks_f, Tc2e_f, hw_f = lifted_cache[f_tok]
            bev_f, _ = splat_points_to_height_stratified_bev(pts_f, cfg.bev, T_src_to_ref=T_f2r)
            vis_f = compute_multiview_visibility_mask(
                cfg.bev,
                Ks_f,
                Tc2e_f,
                hw_f,
                T_cam_ego_to_ref=T_f2r,
                obs_bev_ref=bev_f[0],
            )
            bev_future[t_idx] = bev_f
            vis_future[t_idx, 0] = vis_f

        obs_covs.append(float((bev_future[:, 0] >= 0.35).mean()))
        gnd_covs.append(float((bev_future[:, 1] >= 0.35).mean()))

        gt_boxes = index.get_eval_gt_boxes_in_ref(w)

        torch.save(
            {
                "vis_tokens": vis_tokens.half(),
                "z_fut_pooled": z_fut_pooled.half(),
                "bev_t0": torch.from_numpy(bev_t0).half(),
                "vis_t0": torch.from_numpy(vis_t0).half(),
                "bev_future": torch.from_numpy(bev_future).half(),
                "vis_future": torch.from_numpy(vis_future).half(),
                "ego_kin": torch.from_numpy(ego_kin),
                "expert_traj": torch.from_numpy(expert_traj),
                "command": int(command),
                "gt_boxes": gt_boxes,
                "sample_id": f"{w.scene_name}_{w.sample_token}",
            },
            out_path,
        )

    print(
        f"[cache] Saved {len(pending_windows)} window caches to {cache_root}. "
        f"Mean BEV coverage: obs={np.mean(obs_covs)*100:.2f}%, gnd={np.mean(gnd_covs)*100:.2f}%"
    )


if __name__ == "__main__":
    main()
