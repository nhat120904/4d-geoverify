"""Phase 2 (runs in native PyTorch 2.x CUDA L4 env): batched 3-frame BEV cache & 4D velocity-advected rerank."""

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
from geoverify4d.geometry.advection import advect_4d_bev_from_history
from geoverify4d.geometry.lifting import (
    compute_multiview_visibility_mask,
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
)
from geoverify4d.models.forecaster_4d import GeoForecaster4D, anchor_4d_probs_with_t0
from geoverify4d.models.verifier import GeoEnergyVerifier4D, select_safety_gated_trajectory
from geoverify4d.planners.proposals import generate_local_corridor_around_base

VARIANTS = [
    ("ltf_base", "base_only", "none"),
    ("ltf_vjepa2d", "semantic_2d_only", "none"),
    ("ltf_static3d", "physics_only", "static"),
    ("ltf_geoverify4d_dec", "full_factorized", "decoder"),
    ("ltf_geoverify4d", "full_factorized", "advected"),
]


def _load_token_images(item: dict) -> Tuple[List[List[Image.Image]], List[List[Image.Image]]]:
    """Decode the 3x4 camera clip for one manifest entry.

    Returns:
        clips:     3 lists of 4 resized (256x256) RGB images for fast V-JEPA 2 inference.
        hist_t3:   3 chronological steps (t=-2, -1, 0), each [cam_l0, cam_f0, cam_r0] at native resolution
                   for exact metric depth lifting and velocity advection.
    """
    clips: List[List[Image.Image]] = []
    hist_by_cam: Dict[str, List[Image.Image]] = {}
    for attr in ("cam_l0", "cam_f0", "cam_r0"):
        paths = item["cam_paths"][attr]
        cam_clip: List[Image.Image] = []
        cam_hist_native: List[Image.Image] = []
        hist_start = max(0, len(paths) - 3)
        for idx, p in enumerate(paths):
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if idx >= hist_start:
                    cam_hist_native.append(rgb.copy())
                cam_clip.append(rgb.resize((256, 256), Image.BILINEAR))
        clips.append(cam_clip)
        hist_by_cam[attr] = cam_hist_native

    n_hist = len(hist_by_cam["cam_f0"])
    hist_t3 = [
        [hist_by_cam["cam_l0"][k], hist_by_cam["cam_f0"][k], hist_by_cam["cam_r0"][k]]
        for k in range(n_hist)
    ]
    return clips, hist_t3


def _quantize_u8(x: torch.Tensor) -> torch.Tensor:
    return (x.detach().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


def _dequantize_u8(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    return x.to(device=device, dtype=torch.float32) / 255.0


def _is_valid_shard(shard_p: Path, expected_keys: List[Tuple[str, str]]) -> bool:
    if not shard_p.is_file():
        return False
    try:
        payload = torch.load(shard_p, map_location="cpu", weights_only=False)
        return list(payload.get("keys", [])) == expected_keys and "probs_adv_u8" in payload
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
        adv_list = []
        for it in shard_items:
            adv_np, _ = advect_4d_bev_from_history(
                np.zeros((3, 2, nx, ny), dtype=np.float32), it["ego_kin"], cfg.bev, horizon=H, dt=0.5
            )
            adv_list.append(torch.from_numpy(adv_np))
        probs_adv = torch.stack(adv_list, dim=0)
        with torch.inference_mode():
            f_out = forecaster(
                vis_tokens.to(device), bev_t0.to(device), vis_t0.to(device), ego_kin.to(device), mode_override="full_4d"
            )
        return {
            "keys": [(it["stage"], it["token"]) for it in shard_items],
            "bev_t0_u8": _quantize_u8(bev_t0),
            "vis_t0_u8": _quantize_u8(vis_t0),
            "probs_4d_u8": _quantize_u8(f_out["probs"]),
            "probs_adv_u8": _quantize_u8(probs_adv),
            "vis_flat_f16": f_out["vis_flat"].detach().cpu().to(torch.float16),
        }

    vis_enc, depth_enc = get_encoders()
    bev_chunks, vis_chunks, probs_chunks, adv_chunks, vis_flat_chunks = [], [], [], [], []
    bs = max(1, batch_size)
    with ThreadPoolExecutor(max_workers=max(1, prefetch_workers)) as io_pool:
        for start in tqdm(range(0, n, bs), desc="Phase2a 3-Frame BEV Cache", leave=False):
            sub = shard_items[start : start + bs]
            decoded = list(io_pool.map(_load_token_images, sub))

            flat_clips = [cam_clip for clips, _ in decoded for cam_clip in clips]
            flat_hist_imgs: List[Image.Image] = []
            hist_counts: List[int] = []
            for _, hist_t3 in decoded:
                hist_counts.append(len(hist_t3))
                for trio in hist_t3:
                    flat_hist_imgs.extend(trio)

            with torch.inference_mode():
                # Batched V-JEPA 2 forward across 3 * B clips
                vis_tok_flat = vis_enc.encode_clips(flat_clips)
                _, t_tok, hp, wp, d_vis = vis_tok_flat.shape
                vis_tokens_b = vis_tok_flat.view(len(sub), 3, t_tok, hp, wp, d_vis).to(device)

                # Batched Depth Anything V2 FP16 forward across 9 * B history images (max micro-batch 12)
                depths_flat = depth_enc.estimate_depths(flat_hist_imgs, batch_size=min(12, len(flat_hist_imgs)))

                bev_t0_list, vis_t0_list, kin_list, adv_list = [], [], [], []
                cursor = 0
                for i, it in enumerate(sub):
                    _, hist_t3 = decoded[i]
                    k_hist = hist_counts[i]
                    bev_hist_np = []
                    for k in range(k_hist):
                        depths_k = depths_flat[cursor : cursor + 3]
                        cursor += 3
                        pts_ego, _ = lift_multiview_depth_to_ego_points(
                            depths_k,
                            it["Ks"],
                            it["T_c2es"],
                            min_depth=cfg.bev.min_depth,
                            max_depth=cfg.bev.max_depth,
                            stride=3,
                            calibrate_ground=True,
                        )
                        bev_k, _ = splat_points_to_height_stratified_bev(pts_ego, cfg.bev)
                        bev_hist_np.append(bev_k)

                    bev_hist_arr = np.stack(bev_hist_np, axis=0)  # (K, 2, nx, ny)
                    t0_imgs = hist_t3[-1]
                    hws = [(img.size[1], img.size[0]) for img in t0_imgs]
                    vis_np = compute_multiview_visibility_mask(
                        cfg.bev, it["Ks"], it["T_c2es"], hws, obs_bev_ref=bev_hist_arr[-1, 0]
                    )
                    probs_adv_np, _ = advect_4d_bev_from_history(
                        bev_hist_arr, it["ego_kin"], cfg.bev, horizon=H, dt=0.5
                    )

                    bev_t0_list.append(torch.from_numpy(bev_hist_arr[-1]))
                    vis_t0_list.append(torch.from_numpy(vis_np).unsqueeze(0))
                    kin_list.append(torch.as_tensor(it["ego_kin"], dtype=torch.float32))
                    adv_list.append(torch.from_numpy(probs_adv_np))

                bev_t0_b = torch.stack(bev_t0_list, dim=0).to(device)
                vis_t0_b = torch.stack(vis_t0_list, dim=0).to(device)
                ego_kin_b = torch.stack(kin_list, dim=0).to(device)
                probs_adv_b = torch.stack(adv_list, dim=0)

                f_out = forecaster(vis_tokens_b, bev_t0_b, vis_t0_b, ego_kin_b, mode_override="full_4d")

                bev_chunks.append(_quantize_u8(bev_t0_b))
                vis_chunks.append(_quantize_u8(vis_t0_b))
                probs_chunks.append(_quantize_u8(f_out["probs"]))
                adv_chunks.append(_quantize_u8(probs_adv_b))
                vis_flat_chunks.append(f_out["vis_flat"].detach().cpu().to(torch.float16))

    return {
        "keys": [(it["stage"], it["token"]) for it in shard_items],
        "bev_t0_u8": torch.cat(bev_chunks, dim=0),
        "vis_t0_u8": torch.cat(vis_chunks, dim=0),
        "probs_4d_u8": torch.cat(probs_chunks, dim=0),
        "probs_adv_u8": torch.cat(adv_chunks, dim=0),
        "vis_flat_f16": torch.cat(vis_flat_chunks, dim=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank LTF navhard proposals using safety-gated 4D-GeoVerify")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, default="outputs/navhard/navhard_manifest.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/navhard_advected")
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

    vis_dim = (
        int(ckpt["forecaster"]["vis_proj.1.weight"].shape[1])
        if "vis_proj.1.weight" in ckpt["forecaster"]
        else cfg.encoder.visual_dim
    )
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
        v_name: {"first_stage": {}, "second_stage": {}} for v_name, _, _ in VARIANTS
    }
    stats = {
        (v_name, st): {"total": 0, "changed": 0, "lat_swerve": 0, "long_only": 0}
        for v_name, _, _ in VARIANTS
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

        # Phase 2b: fast batched safety-gated reranking over cached tensors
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
                probs_adv_b = _dequantize_u8(shard_data["probs_adv_u8"][b0 : b0 + b_len], device)
                vis_flat_b = shard_data["vis_flat_f16"][b0 : b0 + b_len].to(device=device, dtype=torch.float32)

                probs_static_b = bev_t0_b.unsqueeze(1).expand(-1, H, 2, cfg.bev.nx, cfg.bev.ny)
                probs_dec_b = anchor_4d_probs_with_t0(
                    probs_4d_b, bev_t0_b, vis_t0_b, obs_noise_floor=args.obs_noise_floor
                )

                proposals, base_scores = generate_local_corridor_around_base(
                    ltf_poses_b, prior_sigma=args.prior_sigma
                )

                for v_name, v_mode, src_kind in VARIANTS:
                    if v_mode == "base_only":
                        chosen_b = ltf_poses_b
                    else:
                        if src_kind == "static":
                            probs_in = probs_static_b
                        elif src_kind == "decoder":
                            probs_in = probs_dec_b
                        else:
                            probs_in = probs_adv_b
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
    for v_name, _, _ in VARIANTS:
        if v_name == "ltf_base":
            continue
        for st in ("first_stage", "second_stage"):
            r = stats[(v_name, st)]
            tot = max(1, r["total"])
            print(
                f"  {v_name:20s} {st:12s} | changed={r['changed']/tot*100:5.1f}% "
                f"(long_only={r['long_only']/tot*100:4.1f}%, lat_swerve={r['lat_swerve']/tot*100:4.1f}%)"
            )

    for v_name, _, _ in VARIANTS:
        out_p = out_dir / f"poses_{v_name}.pkl"
        with open(out_p, "wb") as f:
            pickle.dump(poses_by_variant[v_name], f)
        print(f"[phase2] Saved {out_p}")


if __name__ == "__main__":
    main()
