"""Phase 2 (runs in native PyTorch 2.x CUDA L4 env): rerank LTF proposals on navhard_two_stage with 4D-GeoVerify v2."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Dict, List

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
from geoverify4d.models.forecaster_4d import GeoForecaster4D
from geoverify4d.models.verifier import GeoEnergyVerifier4D
from geoverify4d.planners.proposals import generate_local_corridor_around_base


VARIANTS = [
    ("ltf_base", "static_3d", "base_only"),
    ("ltf_vjepa2d", "vjepa_only", "semantic_2d_only"),
    ("ltf_static3d", "static_3d", "physics_only"),
    ("ltf_geoverify4d", "full_4d", "full_factorized"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank LTF navhard proposals using 4D-GeoVerify v2")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, default="outputs/navhard/navhard_manifest.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/navhard")
    parser.add_argument("--prior-sigma", type=float, default=2.5)
    parser.add_argument("--resume-every", type=int, default=500)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-mock-encoders", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_p = out_dir / "_rerank_partial.pkl"

    device = resolve_device(args.device)
    cfg = GeoVerifyConfig.from_yaml(args.config)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    manifest: List[dict] = torch.load(args.manifest, map_location="cpu", weights_only=False)

    if args.use_mock_encoders:
        vis_enc = None
        depth_enc = None
        vis_dim = int(ckpt["forecaster"]["vis_proj.0.weight"].shape[0])
    else:
        vis_enc = build_visual_encoder(
            cfg.encoder.visual_backend,
            cfg.encoder.visual_model_id,
            device=args.device,
            patch_grid=cfg.encoder.patch_grid,
        )
        depth_enc = MetricDepthWrapper(cfg.encoder.depth_model_id, device=args.device)
        vis_dim = vis_enc.embed_dim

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

    poses_by_variant: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        v_name: {"first_stage": {}, "second_stage": {}} for v_name, _, _ in VARIANTS
    }
    if partial_p.is_file():
        with open(partial_p, "rb") as f:
            loaded = pickle.load(f)
        for v_name, _, _ in VARIANTS:
            if v_name in loaded:
                for st in ("first_stage", "second_stage"):
                    poses_by_variant[v_name][st].update(loaded[v_name].get(st, {}))
        resumed = len(poses_by_variant[VARIANTS[-1][0]]["first_stage"]) + len(
            poses_by_variant[VARIANTS[-1][0]]["second_stage"]
        )
        print(f"[phase2] Resuming from {partial_p} ({resumed}/{len(manifest)} tokens done)")

    processed_since_save = 0
    for item in tqdm(manifest, desc="4D-GeoVerify Rerank"):
        tok = item["token"]
        stage = item["stage"]
        if all(tok in poses_by_variant[v_name][stage] for v_name, _, _ in VARIANTS):
            continue
        ltf_poses = torch.as_tensor(item["ltf_poses"], dtype=torch.float32, device=device)  # (H, 3)
        ego_kin = torch.as_tensor(item["ego_kin"], dtype=torch.float32, device=device).unsqueeze(0)
        command = torch.tensor([int(item["command"])], dtype=torch.long, device=device)

        if args.use_mock_encoders:
            hp, wp = cfg.encoder.patch_grid
            vis_tokens = torch.zeros(1, 3, 2, hp, wp, vis_dim, device=device)
            bev_t0 = torch.zeros(1, 2, cfg.bev.nx, cfg.bev.ny, device=device)
            vis_t0 = torch.ones(1, 1, cfg.bev.nx, cfg.bev.ny, device=device)
        else:
            clips = [
                [Image.open(p).convert("RGB") for p in item["cam_paths"][attr]]
                for attr in ("cam_l0", "cam_f0", "cam_r0")
            ]
            t0_imgs = [clip[-1] for clip in clips]
            hws = [(img.size[1], img.size[0]) for img in t0_imgs]

            with torch.inference_mode():
                vis_tokens = vis_enc.encode_clips(clips).unsqueeze(0).to(device)
                depths = depth_enc.estimate_depths(t0_imgs, batch_size=len(t0_imgs))
                pts_ego, _ = lift_multiview_depth_to_ego_points(
                    depths,
                    item["Ks"],
                    item["T_c2es"],
                    min_depth=cfg.bev.min_depth,
                    max_depth=cfg.bev.max_depth,
                    stride=3,
                    calibrate_ground=True,
                )
                bev_np, _ = splat_points_to_height_stratified_bev(pts_ego, cfg.bev)
                vis_np = compute_multiview_visibility_mask(
                    cfg.bev, item["Ks"], item["T_c2es"], hws, obs_bev_ref=bev_np[0]
                )
                bev_t0 = torch.from_numpy(bev_np).unsqueeze(0).to(device)
                vis_t0 = torch.from_numpy(vis_np).unsqueeze(0).unsqueeze(0).to(device)

        with torch.inference_mode():
            proposals, base_scores = generate_local_corridor_around_base(
                ltf_poses, prior_sigma=args.prior_sigma
            )
            # Cache forecaster modes so full_4d runs once per token
            f_cache = {}
            for v_name, f_mode, v_mode in VARIANTS:
                if v_mode == "base_only":
                    poses_by_variant[v_name][stage][tok] = ltf_poses.cpu().numpy().astype(np.float32)
                    continue
                if f_mode not in f_cache:
                    f_cache[f_mode] = forecaster(vis_tokens, bev_t0, vis_t0, ego_kin, mode_override=f_mode)
                f_out = f_cache[f_mode]
                v_out = verifier(
                    proposals,
                    base_scores,
                    f_out["probs"],
                    f_out["vis_flat"],
                    command,
                    mode_override=v_mode,
                )
                best = int(v_out["total_scores"][0].argmax().item())
                poses_by_variant[v_name][stage][tok] = proposals[0, best].cpu().numpy().astype(np.float32)

        processed_since_save += 1
        if args.resume_every > 0 and processed_since_save >= args.resume_every:
            tmp_partial = partial_p.with_suffix(".pkl.tmp")
            with open(tmp_partial, "wb") as f:
                pickle.dump(poses_by_variant, f)
            tmp_partial.replace(partial_p)
            processed_since_save = 0

    for v_name, _, _ in VARIANTS:
        out_p = out_dir / f"poses_{v_name}.pkl"
        with open(out_p, "wb") as f:
            pickle.dump(poses_by_variant[v_name], f)
        print(f"[phase2] Saved {out_p}")
    if partial_p.exists():
        partial_p.unlink()


if __name__ == "__main__":
    main()
