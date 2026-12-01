"""Plug-and-Play Multi-Frame Calibrated 3D Geometric Verification for NAVSIM v2 (LTF, Drive-JEPA, etc.)."""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.encoders.backbones import MetricDepthWrapper, resolve_device
from geoverify4d.geometry.lifting import (
    fuse_multiframe_ego_bevs,
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
)
from geoverify4d.models.verifier import GeoEnergyVerifier4D
from geoverify4d.planners.proposals import generate_local_corridor_around_base

SHARD_SCHEMA_VERSION = 1
CAM_ATTRS = ("cam_l0", "cam_f0", "cam_r0")


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "numpy._core" or module.startswith("numpy._core."):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def _load_pickle_compat(path: Path) -> Any:
    with open(path, "rb") as f:
        return _NumpyCompatUnpickler(f).load()


def _quantize_u8(x: np.ndarray | torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32).detach().cpu()
    return (t.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


def _dequantize_u8(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    return x.to(device=device, dtype=torch.float32) / 255.0


def _open_rgb_image(path_str: str) -> Tuple[str, Image.Image]:
    with Image.open(path_str) as im:
        return path_str, im.convert("RGB").copy()


def _is_valid_shard(
    shard_p: Path,
    expected_keys: List[Tuple[str, str]],
    decay: float,
    stride: int,
) -> bool:
    if not shard_p.is_file():
        return False
    try:
        payload = torch.load(shard_p, map_location="cpu", weights_only=False)
        if int(payload.get("schema_version", -1)) != SHARD_SCHEMA_VERSION:
            return False
        if list(payload.get("keys", [])) != expected_keys:
            return False
        if abs(float(payload.get("decay", -1.0)) - float(decay)) > 1e-6:
            return False
        if int(payload.get("stride", -1)) != int(stride):
            return False
        req = ("bev_single_nocalib_u8", "bev_single_calib_u8", "bev_mf_calib_u8", "vis_mf_u8")
        return all(k in payload for k in req)
    except Exception:
        return False


def _compute_shard_bevs(
    shard_items: List[dict],
    cfg: GeoVerifyConfig,
    decay: float,
    stride: int,
    use_mock_encoders: bool,
    get_depth_encoder,
    batch_size: int,
    depth_batch_size: int,
    prefetch_workers: int,
) -> dict:
    n = len(shard_items)
    nx, ny = cfg.bev.nx, cfg.bev.ny
    keys = [(str(it["stage"]), str(it["token"])) for it in shard_items]

    if use_mock_encoders:
        zeros_bev = torch.zeros(n, 2, nx, ny, dtype=torch.uint8)
        ones_vis = torch.full((n, 1, nx, ny), 255, dtype=torch.uint8)
        return {
            "schema_version": SHARD_SCHEMA_VERSION,
            "keys": keys,
            "decay": float(decay),
            "stride": int(stride),
            "bev_single_nocalib_u8": zeros_bev.clone(),
            "bev_single_calib_u8": zeros_bev.clone(),
            "bev_mf_calib_u8": zeros_bev.clone(),
            "vis_mf_u8": ones_vis,
        }

    depth_enc = get_depth_encoder()
    single_nocalib_list: List[torch.Tensor] = []
    single_calib_list: List[torch.Tensor] = []
    mf_calib_list: List[torch.Tensor] = []
    vis_mf_list: List[torch.Tensor] = []

    bs = max(1, int(batch_size))
    with ThreadPoolExecutor(max_workers=max(1, int(prefetch_workers))) as io_pool:
        for start in tqdm(range(0, n, bs), desc="Phase2a 3D-MF BEV", leave=False):
            sub = shard_items[start : start + bs]

            unique_paths = list(
                dict.fromkeys(
                    str(p)
                    for it in sub
                    for attr in CAM_ATTRS
                    for p in it["cam_paths"][attr]
                )
            )
            decoded_pairs = list(io_pool.map(_open_rgb_image, unique_paths))
            imgs_seq = [im for _, im in decoded_pairs]
            depths_seq = depth_enc.estimate_depths(imgs_seq, batch_size=max(1, int(depth_batch_size)))
            depth_by_path = {path: d for (path, _), d in zip(decoded_pairs, depths_seq)}

            for it in sub:
                ego_poses = np.asarray(it["ego_poses"], dtype=np.float32)
                n_hist = len(ego_poses)
                if n_hist < 1:
                    raise ValueError(f"Token {it['token']} has empty ego_poses")

                for attr in CAM_ATTRS:
                    if len(it["cam_paths"][attr]) != n_hist:
                        raise ValueError(
                            f"Token {it['token']} mismatch: len(cam_paths[{attr}])={len(it['cam_paths'][attr])} != {n_hist}"
                        )

                depth_frames = [
                    [depth_by_path[str(it["cam_paths"][attr][k])] for attr in CAM_ATTRS]
                    for k in range(n_hist)
                ]
                img_hws = [(d.shape[0], d.shape[1]) for d in depth_frames[-1]]

                bev_mf, vis_mf, bev_t0_calib = fuse_multiframe_ego_bevs(
                    depth_frames=depth_frames,
                    Ks=it["Ks"],
                    T_c2es=it["T_c2es"],
                    img_hws=img_hws,
                    ego_poses=ego_poses,
                    bev_cfg=cfg.bev,
                    decay=float(decay),
                    stride=int(stride),
                    calibrate_ground=True,
                )

                pts_nocalib, _ = lift_multiview_depth_to_ego_points(
                    depth_frames[-1],
                    it["Ks"],
                    it["T_c2es"],
                    min_depth=cfg.bev.min_depth,
                    max_depth=cfg.bev.max_depth,
                    stride=int(stride),
                    calibrate_ground=False,
                )
                bev_t0_nocalib, _ = splat_points_to_height_stratified_bev(pts_nocalib, cfg.bev)

                single_nocalib_list.append(_quantize_u8(bev_t0_nocalib))
                single_calib_list.append(_quantize_u8(bev_t0_calib))
                mf_calib_list.append(_quantize_u8(bev_mf))
                vis_mf_list.append(_quantize_u8(vis_mf[None, :, :]))

    return {
        "schema_version": SHARD_SCHEMA_VERSION,
        "keys": keys,
        "decay": float(decay),
        "stride": int(stride),
        "bev_single_nocalib_u8": torch.stack(single_nocalib_list, dim=0),
        "bev_single_calib_u8": torch.stack(single_calib_list, dim=0),
        "bev_mf_calib_u8": torch.stack(mf_calib_list, dim=0),
        "vis_mf_u8": torch.stack(vis_mf_list, dim=0),
    }


def _resolve_base_poses(
    manifest: List[dict],
    base_poses_pkl: Optional[str],
) -> Dict[Tuple[str, str], np.ndarray]:
    if base_poses_pkl is None:
        return {
            (str(it["stage"]), str(it["token"])): np.asarray(it["ltf_poses"], dtype=np.float32)
            for it in manifest
        }

    raw = _load_pickle_compat(Path(base_poses_pkl))
    resolved: Dict[Tuple[str, str], np.ndarray] = {}
    for it in manifest:
        st, tok = str(it["stage"]), str(it["token"])
        stage_map = raw.get(st)
        if not isinstance(stage_map, dict) or tok not in stage_map:
            raise KeyError(
                f"Base poses pickle {base_poses_pkl} is missing stage={st!r}, token={tok!r}"
            )
        resolved[(st, tok)] = np.asarray(stage_map[tok], dtype=np.float32)
    return resolved


def build_variant_specs(
    planner_name: str,
    prior_sigma: float,
    selected_variants: Optional[Sequence[str]] = None,
) -> List[Tuple[str, Optional[str], float]]:
    p = planner_name.strip()
    # Frozen v1.1 default comparison: pre-registered base vs single_calib ONLY
    # (no model selection across multiple variants on test).
    default_specs: List[Tuple[str, Optional[str], float]] = [
        (f"{p}_base", None, float(prior_sigma)),
        (f"{p}_3d_single_calib", "bev_single_calib_u8", float(prior_sigma)),
    ]
    if not selected_variants:
        return default_specs

    all_specs: List[Tuple[str, Optional[str], float]] = [
        (f"{p}_base", None, float(prior_sigma)),
        (f"{p}_3d_single_nocalib", "bev_single_nocalib_u8", float(prior_sigma)),
        (f"{p}_3d_single_calib", "bev_single_calib_u8", float(prior_sigma)),
        (f"{p}_3d_multiframe", "bev_mf_calib_u8", float(prior_sigma)),
    ]
    wanted = set(selected_variants)
    filtered = [s for s in all_specs if s[0] in wanted]
    if not filtered:
        raise ValueError(
            f"None of --variants {sorted(wanted)} match available {[s[0] for s in all_specs]}"
        )
    return filtered


def _load_legacy_bev_lookup(legacy_dir: Path, manifest: List[dict]) -> Dict[Tuple[str, str], torch.Tensor]:
    shards = sorted(legacy_dir.glob("shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"No legacy shard_*.pt files found in {legacy_dir}")
    lookup: Dict[Tuple[str, str], torch.Tensor] = {}
    for sp in shards:
        payload = torch.load(sp, map_location="cpu", weights_only=False)
        bev_u8 = payload["bev_t0_u8"]
        for i, key in enumerate(payload["keys"]):
            lookup[(str(key[0]), str(key[1]))] = bev_u8[i]
    for it in manifest:
        k = (str(it["stage"]), str(it["token"]))
        if k not in lookup:
            raise KeyError(f"Legacy BEV cache {legacy_dir} is missing token {k}")
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plug-and-play calibrated 3D geometric verification for NAVSIM v2"
    )
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--manifest", type=str, default="outputs/navhard/navhard_manifest.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/navhard_3dmf")
    parser.add_argument("--bev-cache-dir", type=str, default=None)
    parser.add_argument(
        "--legacy-bev-cache-dir",
        type=str,
        default=None,
        help="Optional existing bev_t0_u8 cache dir (reused directly for *_base / *_3d_single_calib without recomputing depth)",
    )
    parser.add_argument("--planner-name", type=str, default="ltf")
    parser.add_argument("--base-poses-pkl", type=str, default=None)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--decay", type=float, default=0.45)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--depth-batch-size", type=int, default=16)
    parser.add_argument("--prefetch-workers", type=int, default=4)
    parser.add_argument("--rerank-batch-size", type=int, default=32)
    parser.add_argument("--prior-sigma", type=float, default=2.5)
    parser.add_argument("--allow-legacy-manifest", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-mock-encoders", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.bev_cache_dir) if args.bev_cache_dir else (out_dir / "bev_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    cfg = GeoVerifyConfig.from_yaml(args.config)
    manifest: List[dict] = torch.load(args.manifest, map_location="cpu", weights_only=False)

    base_poses_map = _resolve_base_poses(manifest, args.base_poses_pkl)
    variant_specs = build_variant_specs(
        planner_name=args.planner_name,
        prior_sigma=args.prior_sigma,
        selected_variants=args.variants,
    )
    needed_bev_keys = {bk for _, bk, _ in variant_specs if bk is not None}

    legacy_lookup: Optional[Dict[Tuple[str, str], torch.Tensor]] = None
    if args.legacy_bev_cache_dir:
        unsupported = needed_bev_keys - {"bev_single_calib_u8"}
        if unsupported:
            raise ValueError(
                f"--legacy-bev-cache-dir only contains bev_t0_u8 (single_calib), "
                f"cannot supply {sorted(unsupported)}"
            )
        legacy_lookup = _load_legacy_bev_lookup(Path(args.legacy_bev_cache_dir), manifest)
        print(f"[verify3d] Reusing legacy single_calib BEV cache from {args.legacy_bev_cache_dir} ({len(legacy_lookup)} tokens)")
    elif (
        manifest
        and "ego_poses" not in manifest[0]
        and not args.allow_legacy_manifest
        and not args.use_mock_encoders
    ):
        raise ValueError(
            f"Stale manifest {args.manifest} is missing 'ego_poses'. "
            "Either pass --legacy-bev-cache-dir for frozen single_calib or re-run Phase 1 to dump ego_poses."
        )

    stages = list(dict.fromkeys(str(it["stage"]) for it in manifest))
    poses_by_variant: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        v_name: {st: {} for st in stages} for v_name, _, _ in variant_specs
    }
    stats = {
        (v_name, st): {"total": 0, "changed": 0, "long_only": 0, "lat_swerve": 0}
        for v_name, _, _ in variant_specs
        for st in stages
    }

    H = cfg.encoder.future_horizon
    verifier = GeoEnergyVerifier4D(
        cfg.bev, cfg.model, visual_dim=cfg.encoder.visual_dim, horizon=H
    ).to(device)
    verifier.eval()
    lam_obs, lam_road, _ = verifier.get_lambdas()

    depth_box: List[Optional[MetricDepthWrapper]] = [None]

    def get_depth_encoder() -> MetricDepthWrapper:
        if depth_box[0] is None:
            depth_box[0] = MetricDepthWrapper(cfg.encoder.depth_model_id, device=args.device)
        return depth_box[0]

    print(
        f"[verify3d] planner={args.planner_name} | variants={[v[0] for v in variant_specs]} "
        f"| safety_margin={cfg.bev.safety_margin} | ego_center_offset_x={cfg.bev.ego_center_offset_x}"
    )

    shard_size = max(1, int(args.shard_size))
    r_bs = max(1, int(args.rerank_batch_size))
    shard_ranges = [(s, min(s + shard_size, len(manifest))) for s in range(0, len(manifest), shard_size)]

    for shard_idx, (s_start, s_end) in enumerate(tqdm(shard_ranges, desc="Shards")):
        shard_items = manifest[s_start:s_end]
        expected_keys = [(str(it["stage"]), str(it["token"])) for it in shard_items]
        shard_p = cache_dir / f"shard_{shard_idx:03d}.pt"

        if legacy_lookup is not None:
            shard_data = {
                "bev_single_calib_u8": torch.stack([legacy_lookup[k] for k in expected_keys], dim=0)
            }
        elif _is_valid_shard(shard_p, expected_keys, decay=args.decay, stride=args.stride):
            shard_data = torch.load(shard_p, map_location="cpu", weights_only=False)
        else:
            shard_data = _compute_shard_bevs(
                shard_items=shard_items,
                cfg=cfg,
                decay=args.decay,
                stride=args.stride,
                use_mock_encoders=args.use_mock_encoders,
                get_depth_encoder=get_depth_encoder,
                batch_size=args.batch_size,
                depth_batch_size=args.depth_batch_size,
                prefetch_workers=args.prefetch_workers,
            )
            tmp_p = shard_p.with_suffix(".pt.tmp")
            torch.save(shard_data, tmp_p)
            os.replace(tmp_p, shard_p)

        n_shard = len(shard_items)
        with torch.inference_mode():
            for b0 in range(0, n_shard, r_bs):
                sub = shard_items[b0 : b0 + r_bs]
                b_len = len(sub)
                base_poses_b = torch.stack(
                    [
                        torch.from_numpy(base_poses_map[(str(it["stage"]), str(it["token"]))])
                        for it in sub
                    ],
                    dim=0,
                ).to(device)

                corridor_cache: Dict[float, Tuple[torch.Tensor, torch.Tensor]] = {}
                energy_cache: Dict[Tuple[str, float], Tuple[torch.Tensor, torch.Tensor]] = {}

                for v_name, bev_key, sigma in variant_specs:
                    if bev_key is None:
                        chosen_b = base_poses_b
                    else:
                        if sigma not in corridor_cache:
                            corridor_cache[sigma] = generate_local_corridor_around_base(
                                base_poses_b, prior_sigma=sigma
                            )
                        proposals, base_scores = corridor_cache[sigma]

                        cache_k = (bev_key, sigma)
                        if cache_k not in energy_cache:
                            bev_t0 = _dequantize_u8(shard_data[bev_key][b0 : b0 + b_len], device)
                            probs_static = bev_t0.unsqueeze(1).expand(-1, H, 2, cfg.bev.nx, cfg.bev.ny)
                            e_obs, e_road = verifier.compute_4d_physics_energy(proposals, probs_static)
                            energy_cache[cache_k] = (e_obs, e_road)
                        e_obs, e_road = energy_cache[cache_k]

                        total_scores = base_scores - lam_obs * e_obs - lam_road * e_road
                        best_idx = total_scores.argmax(dim=-1)
                        chosen_b = proposals[torch.arange(b_len, device=device), best_idx]

                    chosen_np = chosen_b.detach().cpu().numpy().astype(np.float32)
                    base_np = base_poses_b.detach().cpu().numpy().astype(np.float32)
                    for i, it in enumerate(sub):
                        st, tok = str(it["stage"]), str(it["token"])
                        sel = chosen_np[i]
                        poses_by_variant[v_name][st][tok] = sel
                        st_rec = stats[(v_name, st)]
                        st_rec["total"] += 1
                        diff = sel - base_np[i]
                        if float(np.linalg.norm(diff[:, :2], axis=-1).mean()) > 1e-3:
                            st_rec["changed"] += 1
                            if abs(float(diff[-1, 1])) > 0.35:
                                st_rec["lat_swerve"] += 1
                            else:
                                st_rec["long_only"] += 1

    print("\n=== Verify3D-MF Intervention Summary ===")
    for v_name, bev_key, _ in variant_specs:
        if bev_key is None:
            continue
        for st in stages:
            r = stats[(v_name, st)]
            tot = max(1, r["total"])
            print(
                f"  {v_name:28s} {st:12s} | changed={r['changed']/tot*100:5.1f}% "
                f"(long_only={r['long_only']/tot*100:4.1f}%, lat_swerve={r['lat_swerve']/tot*100:4.1f}%)"
            )

    for v_name, _, _ in variant_specs:
        out_p = out_dir / f"poses_{v_name}.pkl"
        with open(out_p, "wb") as f:
            pickle.dump(poses_by_variant[v_name], f)
        print(f"[verify3d] Saved {out_p}")


if __name__ == "__main__":
    main()
