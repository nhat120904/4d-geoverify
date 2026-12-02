"""Build a resumable, sharded 5-channel Semantic-3D BEV cache for navhard_two_stage (5,912 tokens)."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from tqdm import tqdm

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.encoders.backbones import MapillarySemanticWrapper, MetricDepthWrapper
from geoverify4d.geometry.lifting import splat_semantic_multiview_to_bev
from geoverify4d.models.drivor_bridge import build_stage2_cam_b0_map, remap_manifest_path

SEM3D_SHARD_SCHEMA_VERSION = 1


def _open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def _save_shard_atomic(shard_path: Path, bev_u8: Dict[str, torch.Tensor], scales: Dict[str, List[float]]) -> None:
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = shard_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "schema_version": SEM3D_SHARD_SCHEMA_VERSION,
            "bev_u8": bev_u8,
            "scales": scales,
        },
        tmp_p,
    )
    os.replace(tmp_p, shard_path)


def load_sem3d_cache_lookup(
    cache_path_or_dir: Path,
    tokens_filter: Optional[Sequence[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Load Semantic-3D BEV uint8 tensors from either a single .pt cache or a sharded directory."""
    want = set(tokens_filter) if tokens_filter is not None else None
    out: Dict[str, torch.Tensor] = {}

    if cache_path_or_dir.is_file():
        files = [cache_path_or_dir]
    elif cache_path_or_dir.is_dir():
        files = sorted(cache_path_or_dir.glob("sem3d_shard_*.pt"))
        if not files:
            single = cache_path_or_dir / "sem3d_bev_cache.pt"
            if single.is_file():
                files = [single]
    else:
        raise FileNotFoundError(f"Semantic-3D cache not found: {cache_path_or_dir}")

    if not files:
        raise FileNotFoundError(f"No sem3d_shard_*.pt or sem3d_bev_cache.pt found under {cache_path_or_dir}")

    for fp in files:
        pl = torch.load(fp, map_location="cpu", weights_only=False)
        bev_u8: Dict[str, torch.Tensor] = pl.get("bev_u8", {})
        if want is None:
            out.update(bev_u8)
        else:
            for k, v in bev_u8.items():
                if k in want:
                    out[k] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sharded Semantic-3D BEV cache for navhard_two_stage")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--dataset-root", type=str, default="/content/navsim_workspace/dataset")
    parser.add_argument("--output-dir", type=str, default="outputs/phase1c_navhard/sem3d_cache")
    parser.add_argument("--seed-cache", type=str, default="outputs/phase0_semantic3d/sem3d_bev_cache.pt")
    parser.add_argument("--scene-pickles-dir", type=str, default=None)
    parser.add_argument("--cam-b0-map-out", type=str, default=None)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--batch-tokens", type=int, default=4)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=0, help="If >0, only process first N tokens")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = GeoVerifyConfig.from_yaml(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_root = Path(args.dataset_root) if args.dataset_root else None

    if args.scene_pickles_dir:
        b0_out = Path(args.cam_b0_map_out) if args.cam_b0_map_out else (out_dir.parent / "stage2_cam_b0_map.json")
        blobs_dir = (dataset_root / "navhard_two_stage" / "sensor_blobs") if dataset_root else None
        b0_map = build_stage2_cam_b0_map(Path(args.scene_pickles_dir), blobs_dir, cache_json=b0_out)
        print(f"[sem3d] Indexed {len(b0_map)} Stage-2 CAM_B0 paths -> {b0_out}", flush=True)

    manifest: List[dict] = torch.load(args.manifest, map_location="cpu", weights_only=False)
    if args.max_tokens > 0:
        manifest = manifest[: args.max_tokens]
    print(f"[sem3d] Target tokens: {len(manifest)} (shard_size={args.shard_size})", flush=True)

    seed_bev_u8: Dict[str, torch.Tensor] = {}
    seed_scales: Dict[str, List[float]] = {}
    if args.seed_cache and Path(args.seed_cache).is_file():
        seed_pl = torch.load(args.seed_cache, map_location="cpu", weights_only=False)
        seed_bev_u8 = dict(seed_pl.get("bev_u8", {}))
        seed_scales = dict(seed_pl.get("scales", {}))
        print(f"[sem3d] Loaded {len(seed_bev_u8)} seed Semantic-3D BEVs from {args.seed_cache}", flush=True)

    n_shards = (len(manifest) + args.shard_size - 1) // args.shard_size
    depth_model: Optional[MetricDepthWrapper] = None
    sem_model: Optional[MapillarySemanticWrapper] = None

    for s_idx in range(n_shards):
        shard_items = manifest[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
        shard_path = out_dir / f"sem3d_shard_{s_idx:03d}.pt"

        bev_u8: Dict[str, torch.Tensor] = {}
        scales: Dict[str, List[float]] = {}
        if args.resume and shard_path.is_file():
            pl = torch.load(shard_path, map_location="cpu", weights_only=False)
            if int(pl.get("schema_version", -1)) == SEM3D_SHARD_SCHEMA_VERSION:
                bev_u8 = dict(pl.get("bev_u8", {}))
                scales = dict(pl.get("scales", {}))

        # Populate any tokens already computed in Phase 0 seed cache
        for it in shard_items:
            tok = str(it["token"])
            if tok not in bev_u8 and tok in seed_bev_u8:
                bev_u8[tok] = seed_bev_u8[tok]
                if tok in seed_scales:
                    scales[tok] = seed_scales[tok]

        todo = [it for it in shard_items if str(it["token"]) not in bev_u8]
        if not todo:
            if not shard_path.is_file():
                _save_shard_atomic(shard_path, bev_u8, scales)
            print(f"[sem3d] Shard {s_idx:03d}/{n_shards - 1:03d} complete ({len(bev_u8)} tokens) [skip]", flush=True)
            continue

        # Validate image paths exist before running GPU inference
        resolved: List[Tuple[dict, List[Path]]] = []
        missing: List[str] = []
        for it in todo:
            cpaths = []
            for ck in ("cam_l0", "cam_f0", "cam_r0"):
                p = remap_manifest_path(str(it["cam_paths"][ck][-1]), dataset_root)
                if not p.is_file():
                    missing.append(str(p))
                cpaths.append(p)
            resolved.append((it, cpaths))
        if missing:
            sample_m = "\n  ".join(missing[:5])
            raise FileNotFoundError(
                f"Shard {s_idx:03d}: missing {len(missing)} camera image(s), e.g.:\n  {sample_m}"
            )

        if depth_model is None or sem_model is None:
            depth_model = MetricDepthWrapper(model_id=cfg.encoder.depth_model_id, device=args.device)
            sem_model = MapillarySemanticWrapper(model_id=cfg.encoder.semantic_model_id, device=args.device)

        bt = max(1, int(args.batch_tokens))
        with ThreadPoolExecutor(max_workers=4) as io_pool:
            pbar = tqdm(range(0, len(resolved), bt), desc=f"Sem3D Shard {s_idx:03d}/{n_shards - 1:03d}")
            for b0 in pbar:
                chunk = resolved[b0 : b0 + bt]
                paths_flat = [p for _, cpaths in chunk for p in cpaths]
                imgs_flat = list(io_pool.map(_open_rgb, paths_flat))

                depths_flat = depth_model.estimate_depths(imgs_flat, batch_size=len(imgs_flat))
                sems_flat = sem_model.segment_groups(imgs_flat, batch_size=min(4, len(imgs_flat)))

                for idx, (it, _) in enumerate(chunk):
                    tok = str(it["token"])
                    d_views = depths_flat[3 * idx : 3 * idx + 3]
                    s_views = sems_flat[3 * idx : 3 * idx + 3]
                    sem_bev, sc = splat_semantic_multiview_to_bev(
                        d_views,
                        s_views,
                        it["Ks"],
                        it["T_c2es"],
                        cfg.bev,
                        stride=args.stride,
                        calibrate_ground=True,
                    )
                    bev_u8[tok] = (torch.from_numpy(sem_bev).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
                    scales[tok] = sc

        _save_shard_atomic(shard_path, bev_u8, scales)
        print(f"[sem3d] Saved shard {s_idx:03d}/{n_shards - 1:03d} ({len(bev_u8)} tokens) -> {shard_path}", flush=True)

    print(f"[sem3d] All {n_shards} shards ready in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
