"""Phase 2 (runs in native PyTorch 2.x CUDA L4 env): batched BEV caching & safety-gated 4D-GeoVerify reranking."""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from geoverify4d.adapters.navsim_agent import _adapt_horizon_state_dict
from geoverify4d.config import GeoVerifyConfig
from geoverify4d.encoders.backbones import (
    MetricDepthWrapper,
    build_visual_encoder,
    resolve_device,
)
from geoverify4d.geometry.lifting import (
    compute_multiview_visibility_mask,
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
)
from geoverify4d.models.forecaster_4d import GeoForecaster4D, anchor_4d_probs_with_t0
from geoverify4d.models.verifier import GeoEnergyVerifier4D, select_safety_gated_trajectory
from geoverify4d.planners.proposals import generate_local_corridor_around_base

VARIANTS = [
    ("ltf_base", "base_only"),
    ("ltf_vjepa2d", "semantic_2d_only"),
    ("ltf_static3d", "physics_only"),
    ("ltf_geoverify4d", "full_factorized"),
]


def _load_token_images(item: dict) -> Tuple[List[List[Image.Image]], List[Image.Image]]:
    """Decode the 3x4 camera clip for one manifest entry.

    Clip frames are resized to 256x256 for fast V-JEPA 2 preprocessing, while t=0 images
    remain at native resolution so Depth Anything V2 + exact intrinsics `Ks` preserve scale.
    """
    clips: List[List[Image.Image]] = []
    t0_native: List[Image.Image] = []
    for attr in ("cam_l0", "cam_f0", "cam_r0"):
        paths = item["cam_paths"][attr]
        cam_clip: List[Image.Image] = []
        for idx, p in enumerate(paths):
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if idx == len(paths) - 1:
                    t0_native.append(rgb.copy())
                cam_clip.append(rgb.resize((256, 256), Image.BILINEAR))
        clips.append(cam_clip)
    return clips, t0_native


def _quantize_u8(x: torch.Tensor) -> torch.Tensor:
    return (x.detach().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


def _dequantize_u8(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    return x.to(device=device, dtype=torch.float32) / 255.0


def _is_valid_shard(shard_p: Path, expected_keys: List[Tuple[str, str]]) -> bool:
    if not shard_p.is_file():
        return False
    try:
        payload = torch.load(shard_p, map_location="cpu", weights_only=False)
        return list(payload.get("keys", [])) == expected_keys
    except Exception:
        return False


def _compute_shard_features(
    shard_items: List[dict],
    cfg: GeoVerifyConfig,
    forecaster: GeoForecaster4D,
    device: torch.device,
    use_mock_encoders: bool,
    get_encoders,
    batch_size: int,
    prefetch_workers: int,
) -> dict:
    n = len(shard_items)
    H = cfg.encoder.future_horizon
    nx, ny = cfg.bev.nx, cfg.bev.ny

    if use_mock_encoders:
        hp, wp = cfg.encoder.patch_grid
        vis_dim = int(forecaster.vis_proj[1].in_features)
        bev_t0 = torch.zeros(n, 2, nx, ny, dtype=torch.float32)
        vis_t0 = torch.ones(n, 1, nx, ny, dtype=torch.float32)
        ego_kin = torch.stack([torch.as_tensor(it["ego_kin"], dtype=torch.float32) for it in shard_items], dim=0)
        vis_tokens = torch.zeros(n, 3, 2, hp, wp, vis_dim, dtype=torch.float32)
        with torch.inference_mode():
            f_out = forecaster(
                vis_tokens.to(device), bev_t0.to(device), vis_t0.to(device), ego_kin.to(device), mode_override="full_4d"
            )
        return {
            "keys": [(it["stage"], it["token"]) for it in shard_items],
            "bev_t0_u8": _quantize_u8(bev_t0),
            "vis_t0_u8": _quantize_u8(vis_t0),
            "probs_4d_u8": _quantize_u8(f_out["probs"]),
            "vis_flat_f16": f_out["vis_flat"].detach().cpu().to(torch.float16),
        }

    vis_enc, depth_enc = get_encoders()
    bev_chunks, vis_chunks, probs_chunks, vis_flat_chunks = [], [], [], []
    bs = max(1, batch_size)
    with ThreadPoolExecutor(max_workers=max(1, prefetch_workers)) as io_pool:
        for start in tqdm(range(0, n, bs), desc="Phase2a BEV Cache", leave=False):
            sub = shard_items[start : start + bs]
            decoded = list(io_pool.map(_load_token_images, sub))

            flat_clips = [cam_clip for clips, _ in decoded for cam_clip in clips]
            flat_t0_imgs = [img for _, t0_imgs in decoded for img in t0_imgs]

            with torch.inference_mode():
                # Batched V-JEPA 2 forward across all 3 * B clips
                vis_tok_flat = vis_enc.encode_clips(flat_clips)  # (B*3, T_tok, Hp, Wp, D)
                _, t_tok, hp, wp, d_vis = vis_tok_flat.shape
                vis_tokens_b = vis_tok_flat.view(len(sub), 3, t_tok, hp, wp, d_vis).to(device)

                # Batched Depth Anything V2 forward across 3 * B t=0 images
                depths_flat = depth_enc.estimate_depths(flat_t0_imgs, batch_size=len(flat_t0_imgs))

                bev_list, vis_list, kin_list = [], [], []
                for i, it in enumerate(sub):
                    _, t0_imgs = decoded[i]
                    depths_i = depths_flat[i * 3 : (i + 1) * 3]
                    hws = [(img.size[1], img.size[0]) for img in t0_imgs]
                    pts_ego, _ = lift_multiview_depth_to_ego_points(
                        depths_i,
                        it["Ks"],
                        it["T_c2es"],
                        min_depth=cfg.bev.min_depth,
                        max_depth=cfg.bev.max_depth,
                        stride=3,
                        calibrate_ground=True,
                    )
                    bev_np, _ = splat_points_to_height_stratified_bev(pts_ego, cfg.bev)
                    vis_np = compute_multiview_visibility_mask(
                        cfg.bev, it["Ks"], it["T_c2es"], hws, obs_bev_ref=bev_np[0]
                    )
                    bev_list.append(torch.from_numpy(bev_np))
                    vis_list.append(torch.from_numpy(vis_np).unsqueeze(0))
                    kin_list.append(torch.as_tensor(it["ego_kin"], dtype=torch.float32))

                bev_t0_b = torch.stack(bev_list, dim=0).to(device)
                vis_t0_b = torch.stack(vis_list, dim=0).to(device)
                ego_kin_b = torch.stack(kin_list, dim=0).to(device)

                f_out = forecaster(vis_tokens_b, bev_t0_b, vis_t0_b, ego_kin_b, mode_override="full_4d")

                bev_chunks.append(_quantize_u8(bev_t0_b))
                vis_chunks.append(_quantize_u8(vis_t0_b))
                probs_chunks.append(_quantize_u8(f_out["probs"]))
                vis_flat_chunks.append(f_out["vis_flat"].detach().cpu().to(torch.float16))

    return {
        "keys": [(it["stage"], it["token"]) for it in shard_items],
        "bev_t0_u8": torch.cat(bev_chunks, dim=0),
        "vis_t0_u8": torch.cat(vis_chunks, dim=0),
        "probs_4d_u8": torch.cat(probs_chunks, dim=0),
        "vis_flat_f16": torch.cat(vis_flat_chunks, dim=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank LTF navhard proposals using safety-gated 4D-GeoVerify")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, default="outputs/navhard/navhard_manifest.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/navhard_gated")
    parser.add_argument("--bev-cache-dir", type=str, default=None)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prefetch-workers", type=int, default=4)
    parser.add_argument("--rerank-batch-size", type=int, default=32)
    parser.add_argument("--prior-sigma", type=float, default=2.5)
    parser.add_argument("--trigger-obs-thresh", type=float, default=0.20)
    parser.add_argument("--min-obs-reduction", type=float, default=0.10)
    parser.add_argument("--max-road-increase", type=float, default=0.25)
    parser.add_argument("--obs-noise-floor", type=float, default=0.15)
    parser.add_argument("--disable-safety-gate", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-mock-encoders", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.bev_cache_dir) if args.bev_cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    cfg = GeoVerifyConfig.from_yaml(args.config)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    manifest: List[dict] = torch.load(args.manifest, map_location="cpu", weights_only=False)

    vis_dim = int(ckpt["forecaster"]["vis_proj.1.weight"].shape[1]) if "vis_proj.1.weight" in ckpt["forecaster"] else cfg.encoder.visual_dim
    H = cfg.encoder.future_horizon
    forecaster = GeoForecaster4D(
        cfg.bev, cfg.model, visual_dim=vis_dim, horizon=H, num_cams=len(cfg.bev.front_cameras)
    ).to(device)
    verifier = GeoEnergyVerifier4D(
        cfg.bev, cfg.model, visual_dim=vis_dim, horizon=H
    ).to(device)
    _adapt_horizon_state_dict(forecaster, verifier, ckpt["forecaster"], ckpt["verifier"])
    forecaster.eval()
    verifier.eval()

    encoders_box: List[Optional[Tuple[object, object]]] = [None]

    def get_encoders():
        if encoders_box[0] is None:
            vis_enc = build_visual_encoder(
                cfg.encoder.visual_backend,
                cfg.encoder.visual_model_id,
                device=args.device,
                patch_grid=cfg.encoder.patch_grid,
            )
            depth_enc = MetricDepthWrapper(cfg.encoder.depth_model_id, device=args.device)
            encoders_box[0] = (vis_enc, depth_enc)
        return encoders_box[0]

    poses_by_variant: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        v_name: {"first_stage": {}, "second_stage": {}} for v_name, _ in VARIANTS
    }
    stats = {
        (v_name, st): {"total": 0, "changed": 0, "lat_swerve": 0, "long_only": 0}
        for v_name, _ in VARIANTS
        for st in ("first_stage", "second_stage")
    }

    shard_size = max(1, int(args.shard_size))
    r_bs = max(1, int(args.rerank_batch_size))
    shard_ranges = [(s, min(s + shard_size, len(manifest))) for s in range(0, len(manifest), shard_size)]

    for shard_idx, (s_start, s_end) in enumerate(tqdm(shard_ranges, desc="Shards")):
        shard_items = manifest[s_start:s_end]
        expected_keys = [(it["stage"], it["token"]) for it in shard_items]
        shard_p = (cache_dir / f"shard_{shard_idx:03d}.pt") if cache_dir is not None else None

        if shard_p is not None and _is_valid_shard(shard_p, expected_keys):
            shard_data = torch.load(shard_p, map_location="cpu", weights_only=False)
        else:
            shard_data = _compute_shard_features(
                shard_items=shard_items,
                cfg=cfg,
                forecaster=forecaster,
                device=device,
                use_mock_encoders=args.use_mock_encoders,
                get_encoders=get_encoders,
                batch_size=args.batch_size,
                prefetch_workers=args.prefetch_workers,
            )
            if shard_p is not None:
                tmp_p = shard_p.with_suffix(".pt.tmp")
                torch.save(shard_data, tmp_p)
                os.replace(tmp_p, shard_p)

        # Phase 2b: fast batched safety-gated reranking over this shard
        n_shard = len(shard_items)
        with torch.inference_mode():
            for b0 in range(0, n_shard, r_bs):
                sub = shard_items[b0 : b0 + r_bs]
                b_len = len(sub)
                ltf_poses_b = torch.stack(
                    [torch.as_tensor(it["ltf_poses"], dtype=torch.float32) for it in sub], dim=0
                ).to(device)
                command_b = torch.tensor([int(it["command"]) for it in sub], dtype=torch.long, device=device)

                bev_t0_b = _dequantize_u8(shard_data["bev_t0_u8"][b0 : b0 + b_len], device)
                vis_t0_b = _dequantize_u8(shard_data["vis_t0_u8"][b0 : b0 + b_len], device)
                probs_4d_b = _dequantize_u8(shard_data["probs_4d_u8"][b0 : b0 + b_len], device)
                vis_flat_b = shard_data["vis_flat_f16"][b0 : b0 + b_len].to(device=device, dtype=torch.float32)

                probs_static_b = bev_t0_b.unsqueeze(1).expand(-1, H, 2, cfg.bev.nx, cfg.bev.ny)
                probs_anchored_b = anchor_4d_probs_with_t0(
                    probs_4d_b, bev_t0_b, vis_t0_b, obs_noise_floor=args.obs_noise_floor
                )

                proposals, base_scores = generate_local_corridor_around_base(
                    ltf_poses_b, prior_sigma=args.prior_sigma
                )

                for v_name, v_mode in VARIANTS:
                    if v_mode == "base_only":
                        chosen_b = ltf_poses_b
                    else:
                        probs_in = probs_static_b if v_mode == "physics_only" else probs_anchored_b
                        v_out = verifier(
                            proposals,
                            base_scores,
                            probs_in,
                            vis_flat_b,
                            command_b,
                            mode_override=v_mode,
                        )
                        if v_mode == "semantic_2d_only" or args.disable_safety_gate:
                            best_idx = v_out["total_scores"].argmax(dim=-1)
                        else:
                            best_idx, _ = select_safety_gated_trajectory(
                                v_out,
                                trigger_obs_thresh=args.trigger_obs_thresh,
                                min_obs_reduction=args.min_obs_reduction,
                                max_road_increase=args.max_road_increase,
                            )
                        chosen_b = proposals[torch.arange(b_len, device=device), best_idx]

                    chosen_np = chosen_b.detach().cpu().numpy().astype(np.float32)
                    base_np = ltf_poses_b.detach().cpu().numpy().astype(np.float32)
                    for idx_in_b, it in enumerate(sub):
                        st, tok = it["stage"], it["token"]
                        sel = chosen_np[idx_in_b]
                        poses_by_variant[v_name][st][tok] = sel
                        st_rec = stats[(v_name, st)]
                        st_rec["total"] += 1
                        diff = sel - base_np[idx_in_b]
                        if float(np.linalg.norm(diff[:, :2], axis=-1).mean()) > 1e-3:
                            st_rec["changed"] += 1
                            if abs(float(diff[-1, 1])) > 0.35:
                                st_rec["lat_swerve"] += 1
                            else:
                                st_rec["long_only"] += 1

    print("\n=== Phase 2 Intervention Summary ===")
    for v_name, _ in VARIANTS:
        if v_name == "ltf_base":
            continue
        for st in ("first_stage", "second_stage"):
            r = stats[(v_name, st)]
            tot = max(1, r["total"])
            print(
                f"  {v_name:16s} {st:12s} | changed={r['changed']/tot*100:5.1f}% "
                f"(long_only={r['long_only']/tot*100:4.1f}%, lat_swerve={r['lat_swerve']/tot*100:4.1f}%)"
            )

    for v_name, _ in VARIANTS:
        out_p = out_dir / f"poses_{v_name}.pkl"
        with open(out_p, "wb") as f:
            pickle.dump(poses_by_variant[v_name], f)
        print(f"[phase2] Saved {out_p}")


if __name__ == "__main__":
    main()
