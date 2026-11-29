"""Evaluate 4D-GeoVerify v2 OOD weather/sensor robustness on nuScenes-C corruptions."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.data.nuscenes_dataset import NuScenesMiniIndex
from geoverify4d.encoders.backbones import (
    MetricDepthWrapper,
    build_visual_encoder,
    resolve_device,
)
from geoverify4d.eval.corruptions import CORRUPTIONS, apply_corruption
from geoverify4d.eval.metrics import evaluate_predictions
from geoverify4d.geometry.lifting import (
    compute_multiview_visibility_mask,
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
)
from geoverify4d.models.forecaster_4d import GeoForecaster4D
from geoverify4d.models.verifier import GeoEnergyVerifier4D
from geoverify4d.planners.proposals import (
    BaseImitationScorer,
    KinematicLatticeProposalGenerator,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OOD robustness across nuScenes-C corruptions")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataroot", type=str, default="data/nuscenes-mini")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--val-scenes", type=int, default=None)
    parser.add_argument("--window-stride", type=int, default=3)
    parser.add_argument("--max-val-windows", type=int, default=40)
    parser.add_argument("--severity", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=list(CORRUPTIONS),
        choices=list(CORRUPTIONS),
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default="outputs/nuscenes_c_ood.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = GeoVerifyConfig.from_yaml(args.config)
    ckpt_cfg = ckpt.get("config", {})
    if "encoder" in ckpt_cfg and "future_horizon" in ckpt_cfg["encoder"]:
        cfg.encoder.future_horizon = int(ckpt_cfg["encoder"]["future_horizon"])

    index = NuScenesMiniIndex(
        dataroot=args.dataroot,
        version=args.version,
        front_cameras=cfg.bev.front_cameras,
        val_scene_count=args.val_scenes,
    )
    all_windows = index.build_windows(
        num_history_frames=cfg.encoder.num_history_frames,
        future_horizon=cfg.encoder.future_horizon,
        require_files_exist=True,
    )
    val_windows = [w for w in all_windows if w.split == "val"][:: args.window_stride][: args.max_val_windows]
    if not val_windows:
        raise RuntimeError("No validation windows found for nuScenes-C evaluation.")
    print(f"[nuScenes-C] Evaluating {len(val_windows)} val windows | severity={args.severity} | device={device}")

    vis_enc = build_visual_encoder(
        cfg.encoder.visual_backend, cfg.encoder.visual_model_id, device=args.device, patch_grid=cfg.encoder.patch_grid
    )
    depth_enc = MetricDepthWrapper(cfg.encoder.depth_model_id, device=args.device)

    H = cfg.encoder.future_horizon
    forecaster = GeoForecaster4D(
        cfg.bev, cfg.model, visual_dim=vis_enc.embed_dim, horizon=H, num_cams=len(cfg.bev.front_cameras)
    ).to(device)
    verifier = GeoEnergyVerifier4D(
        cfg.bev, cfg.model, visual_dim=vis_enc.embed_dim, horizon=H
    ).to(device)
    base_scorer = BaseImitationScorer(d_model=cfg.model.d_model, horizon=H).to(device)

    forecaster.load_state_dict(ckpt["forecaster"], strict=True)
    verifier.load_state_dict(ckpt["verifier"], strict=True)
    if "base_scorer" in ckpt:
        base_scorer.load_state_dict(ckpt["base_scorer"], strict=True)
    forecaster.eval()
    verifier.eval()
    base_scorer.eval()

    prop_gen = KinematicLatticeProposalGenerator(horizon=H, num_proposals=cfg.train.num_proposals)

    variants = [
        ("Base Only", "static_3d", "base_only", True),
        ("+ V-JEPA 2D", "vjepa_only", "semantic_2d_only", True),
        ("+ Static 3D (t=0)", "static_3d", "physics_only", True),
        ("+ 4D-GeoVerify (No Calib)", "full_4d", "full_factorized", False),
        ("+ 4D-GeoVerify (Full Calib)", "full_4d", "full_factorized", True),
    ]

    results: Dict[str, Dict[str, dict]] = {}
    for corr in args.corruptions:
        print(f"\n=== Corruption: {corr} (sev={args.severity}) ===")
        per_var_sel: Dict[str, List[np.ndarray]] = {v[0]: [] for v in variants}
        experts, gt_boxes_all = [], []

        for w_idx, w in enumerate(tqdm(val_windows, desc=corr)):
            ego_kin_np, exp_np, cmd_int, _ = index.get_window_kinematics_and_expert(w)
            gt_boxes_all.append(index.get_eval_gt_boxes_in_ref(w))
            experts.append(exp_np)

            # Corrupt history clips + current t=0 images
            clips = []
            t0_imgs, Ks, Tc2es, hws = [], [], [], []
            for c_idx, ch in enumerate(cfg.bev.front_cameras):
                clip = []
                for f_idx, tok in enumerate(w.history_tokens):
                    img_path, K, T_c2e, _, hw = index.get_camera_frame(tok, ch)
                    pil = Image.open(img_path).convert("RGB")
                    c_pil = apply_corruption(pil, corr, severity=args.severity, seed=w_idx * 100 + c_idx * 10 + f_idx)
                    clip.append(c_pil)
                    if f_idx == len(w.history_tokens) - 1:
                        t0_imgs.append(c_pil)
                        Ks.append(K)
                        Tc2es.append(T_c2e)
                        hws.append(hw)
                clips.append(clip)

            with torch.inference_mode():
                vis_tokens = vis_enc.encode_clips(clips).unsqueeze(0).to(device)
                depths = depth_enc.estimate_depths(t0_imgs, batch_size=len(t0_imgs))
                ego_kin = torch.from_numpy(ego_kin_np).unsqueeze(0).to(device)
                command = torch.tensor([cmd_int], dtype=torch.long, device=device)
                props = prop_gen.generate(ego_kin)
                b_scores = base_scorer(props, ego_kin, command)

                # Cache calibrated & uncalibrated BEV lifting for this frame
                bev_cache = {}
                for cal_flag in (False, True):
                    pts, _ = lift_multiview_depth_to_ego_points(
                        depths, Ks, Tc2es, cfg.bev.min_depth, cfg.bev.max_depth, stride=3, calibrate_ground=cal_flag
                    )
                    bev_np, _ = splat_points_to_height_stratified_bev(pts, cfg.bev)
                    vis_np = compute_multiview_visibility_mask(cfg.bev, Ks, Tc2es, hws, obs_bev_ref=bev_np[0])
                    bev_cache[cal_flag] = (
                        torch.from_numpy(bev_np).unsqueeze(0).to(device),
                        torch.from_numpy(vis_np).unsqueeze(0).unsqueeze(0).to(device),
                    )

                for v_name, f_mode, v_mode, cal_flag in variants:
                    b0, v0 = bev_cache[cal_flag]
                    f_out = forecaster(vis_tokens, b0, v0, ego_kin, mode_override=f_mode)
                    v_out = verifier(props, b_scores, f_out["probs"], f_out["vis_flat"], command, mode_override=v_mode)
                    best = int(v_out["total_scores"][0].argmax().item())
                    per_var_sel[v_name].append(props[0, best].cpu().numpy())

        exp_arr = np.stack(experts, axis=0)
        results[corr] = {}
        for v_name, _, _, _ in variants:
            sel_arr = np.stack(per_var_sel[v_name], axis=0)
            results[corr][v_name] = evaluate_predictions(sel_arr, exp_arr, gt_boxes_all, cfg.bev)

    # Print summary table
    lines = [
        "| Corruption | Variant | L2_avg (m) | Coll_any (%) | Progress |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for corr in args.corruptions:
        for v_name, _, _, _ in variants:
            m = results[corr][v_name]
            lines.append(
                f"| {corr} | {v_name} | {m['L2_avg']:.3f} | {m['Collision_any_pct']:.2f} | {m['Progress_ratio']:.3f} |"
            )
    table_md = "\n".join(lines)
    print("\n" + table_md + "\n")

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    out_p.with_suffix(".md").write_text(table_md + "\n", encoding="utf-8")
    print(f"[nuScenes-C] Saved results to {out_p}")


if __name__ == "__main__":
    main()
