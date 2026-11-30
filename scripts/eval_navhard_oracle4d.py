"""Diagnostic: measure Oracle 4D EPDMS ceiling on navhard_two_stage using MetricCache GT velocities & future boxes.

Must be executed inside the micromamba 'navsim' env so MetricCache unpickles cleanly.
Privileged diagnostic only (never part of the deployable method).
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from tqdm import tqdm

from geoverify4d.config import BEVConfig, GeoVerifyConfig
from geoverify4d.encoders.backbones import resolve_device
from geoverify4d.models.forecaster_4d import noisy_or_forward_splat
from geoverify4d.models.verifier import GeoEnergyVerifier4D
from geoverify4d.planners.proposals import generate_local_corridor_around_base

VARIANTS = ("ltf_base", "ltf_static3d", "ltf_oracle_flow", "ltf_oracle_4d_gtbox")


def _torch_load_cpu(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _global_to_ego_objects(
    objs: Sequence[Tuple[float, float, float, float, float, float, float]],
    ego_pose_xyh: Tuple[float, float, float],
    max_dist: float = 45.0,
) -> List[Tuple[float, float, float, float, float, float, float]]:
    """Transform global (x, y, heading, l, w, vx, vy) into t=0 ego rear-axle frame."""
    ex, ey, eyaw = map(float, ego_pose_xyh)
    c, s = float(np.cos(eyaw)), float(np.sin(eyaw))
    out: List[Tuple[float, float, float, float, float, float, float]] = []
    for gx_o, gy_o, h_o, length, width, vx_g, vy_g in objs:
        dx = float(gx_o) - ex
        dy = float(gy_o) - ey
        cx = c * dx + s * dy
        cy = -s * dx + c * dy
        if np.hypot(cx, cy) > max_dist:
            continue
        yaw = float(np.arctan2(np.sin(float(h_o) - eyaw), np.cos(float(h_o) - eyaw)))
        vx = c * float(vx_g) + s * float(vy_g)
        vy = -s * float(vx_g) + c * float(vy_g)
        out.append((cx, cy, yaw, float(length), float(width), vx, vy))
    return out


def _rasterize_ego_objects(
    ego_objs: Sequence[Tuple[float, float, float, float, float, float, float]],
    gx: np.ndarray,
    gy: np.ndarray,
    box_pad_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize ego-frame OBBs onto (Nx, Ny) grid; return (occ_mask, vel_map (2, Nx, Ny))."""
    mask = np.zeros(gx.shape, dtype=bool)
    vel_map = np.zeros((2, gx.shape[0], gx.shape[1]), dtype=np.float32)
    for cx, cy, yaw, length, width, vx, vy in ego_objs:
        dx = gx - cx
        dy = gy - cy
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        inside = (np.abs(lx) <= 0.5 * (length + box_pad_m)) & (np.abs(ly) <= 0.5 * (width + box_pad_m))
        if not np.any(inside):
            continue
        mask |= inside
        if float(np.hypot(vx, vy)) >= 0.25:
            vel_map[0, inside] = vx
            vel_map[1, inside] = vy
    return mask, vel_map


def build_oracle_navsim_bevs(
    bev_t0: torch.Tensor,
    ego_pose_xyh: Tuple[float, float, float],
    curr_objects: Sequence[Tuple[float, float, float, float, float, float, float]],
    future_objects_by_step: Sequence[Sequence[Tuple[float, float, float, float, float, float, float]]],
    bev_cfg: BEVConfig,
    horizon: int = 8,
    dt: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build (H, 2, Nx, Ny) BEV tensors for `ltf_oracle_flow` and `ltf_oracle_4d_gtbox`.

    Args:
        bev_t0: (2, Nx, Ny) calibrated camera-lifted BEV at t=0 [obs, gnd].
        ego_pose_xyh: (x, y, heading) of ego rear axle at t=0 in global frame.
        curr_objects: global tuples (x, y, heading, length, width, vx, vy) at t=0.
        future_objects_by_step: length-H sequence of global object tuples at t=0.5s..4.0s.
    Returns:
        probs_oracle_flow:  (H, 2, Nx, Ny) camera t=0 obstacles splatted via GT velocities.
        probs_oracle_gtbox: (H, 2, Nx, Ny) exact GT future obstacle OBBs + camera t=0 ground.
    """
    xs = np.linspace(
        bev_cfg.x_min + 0.5 * bev_cfg.resolution,
        bev_cfg.x_max - 0.5 * bev_cfg.resolution,
        bev_cfg.nx,
        dtype=np.float32,
    )
    ys = np.linspace(
        bev_cfg.y_min + 0.5 * bev_cfg.resolution,
        bev_cfg.y_max - 0.5 * bev_cfg.resolution,
        bev_cfg.ny,
        dtype=np.float32,
    )
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    curr_ego = _global_to_ego_objects(curr_objects, ego_pose_xyh)
    _, vel_map_np = _rasterize_ego_objects(curr_ego, gx, gy, box_pad_m=0.5)

    vel_t = torch.from_numpy(vel_map_np).unsqueeze(0).to(dtype=bev_t0.dtype, device=bev_t0.device)
    taus = (torch.arange(1, horizon + 1, device=bev_t0.device, dtype=bev_t0.dtype) * float(dt)).view(
        1, horizon, 1, 1, 1
    )
    obs_flow = noisy_or_forward_splat(bev_t0[0:1], vel_t.unsqueeze(1) * taus, bev_cfg)[0]
    gnd_rep = bev_t0[1].unsqueeze(0).expand(horizon, bev_cfg.nx, bev_cfg.ny).clamp(0.0, 1.0)
    probs_oracle_flow = torch.stack([obs_flow, gnd_rep], dim=1)

    obs_gt = np.zeros((horizon, bev_cfg.nx, bev_cfg.ny), dtype=np.float32)
    for h in range(horizon):
        objs_h = future_objects_by_step[h] if h < len(future_objects_by_step) else []
        ego_h = _global_to_ego_objects(objs_h, ego_pose_xyh)
        mask_h, _ = _rasterize_ego_objects(ego_h, gx, gy, box_pad_m=0.0)
        obs_gt[h, mask_h] = 0.95
    obs_gt_t = torch.from_numpy(obs_gt).to(dtype=bev_t0.dtype, device=bev_t0.device)
    probs_oracle_gtbox = torch.stack([obs_gt_t, gnd_rep], dim=1)
    return probs_oracle_flow, probs_oracle_gtbox


def _extract_mc_objects(det_track: Any) -> List[Tuple[float, float, float, float, float, float, float]]:
    objs = []
    for o in getattr(det_track, "tracked_objects", []):
        vel = getattr(o, "velocity", None)
        vx = float(vel.x) if vel is not None else 0.0
        vy = float(vel.y) if vel is not None else 0.0
        objs.append(
            (
                float(o.center.x),
                float(o.center.y),
                float(o.center.heading),
                float(o.box.length),
                float(o.box.width),
                vx,
                vy,
            )
        )
    return objs


def _load_bev_t0_lookup(bev_cache_dir: Path) -> Dict[Tuple[str, str], torch.Tensor]:
    shards = sorted(bev_cache_dir.glob("shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.pt found in {bev_cache_dir}")
    lookup: Dict[Tuple[str, str], torch.Tensor] = {}
    for sp in shards:
        payload = _torch_load_cpu(sp)
        keys = payload["keys"]
        bev_u8 = payload["bev_t0_u8"]
        for i, key in enumerate(keys):
            lookup[(str(key[0]), str(key[1]))] = bev_u8[i]
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Oracle 4D EPDMS ceiling on navhard_two_stage")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--manifest", type=str, default="outputs/navhard/navhard_manifest.pt")
    parser.add_argument("--bev-cache-dir", type=str, default="outputs/navhard/bev_cache")
    parser.add_argument("--metric-cache-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/navhard_oracle")
    parser.add_argument("--prior-sigma", type=float, default=2.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    from navsim.common.dataloader import MetricCacheLoader

    cfg = GeoVerifyConfig.from_yaml(args.config)
    device = resolve_device(args.device)
    H = cfg.encoder.future_horizon

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[oracle4d] Loading manifest {args.manifest} and bev_cache {args.bev_cache_dir} ...")
    manifest: List[dict] = _torch_load_cpu(Path(args.manifest))
    bev_lookup = _load_bev_t0_lookup(Path(args.bev_cache_dir))
    loader = MetricCacheLoader(Path(args.metric_cache_path))

    verifier = GeoEnergyVerifier4D(
        cfg.bev, cfg.model, visual_dim=cfg.encoder.visual_dim, horizon=H
    ).to(device)
    verifier.eval()

    poses_by_variant: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        v: {"first_stage": {}, "second_stage": {}} for v in VARIANTS
    }
    stats = {
        (v, st): {"total": 0, "changed": 0}
        for v in VARIANTS
        for st in ("first_stage", "second_stage")
    }

    bs = max(1, int(args.batch_size))
    for start in tqdm(range(0, len(manifest), bs), desc="Oracle 4D Rerank"):
        sub = manifest[start : start + bs]
        b_len = len(sub)

        ltf_poses_b = torch.stack(
            [torch.as_tensor(it["ltf_poses"], dtype=torch.float32) for it in sub], dim=0
        ).to(device)
        command_b = torch.tensor([int(it["command"]) for it in sub], dtype=torch.long, device=device)
        vis_flat_dummy = torch.zeros(b_len, 1, cfg.model.d_model, dtype=torch.float32, device=device)

        bev_static_list, bev_flow_list, bev_gtbox_list = [], [], []
        for it in sub:
            key = (str(it["stage"]), str(it["token"]))
            bev_t0 = bev_lookup[key].to(device=device, dtype=torch.float32) / 255.0
            bev_static = bev_t0.unsqueeze(0).expand(H, 2, cfg.bev.nx, cfg.bev.ny)

            mc = loader.get_from_token(str(it["token"]))
            ra = mc.ego_state.rear_axle
            ego_xyh = (float(ra.x), float(ra.y), float(ra.heading))

            curr_dt = (
                mc.current_tracked_objects[0]
                if isinstance(mc.current_tracked_objects, list)
                else mc.current_tracked_objects
            )
            curr_objs = _extract_mc_objects(curr_dt)
            fut_list = mc.future_tracked_objects or []
            fut_objs = [
                _extract_mc_objects(fut_list[min(h * 5, len(fut_list) - 1)]) if fut_list else []
                for h in range(1, H + 1)
            ]

            p_flow, p_gtbox = build_oracle_navsim_bevs(
                bev_t0, ego_xyh, curr_objs, fut_objs, cfg.bev, horizon=H, dt=0.5
            )
            bev_static_list.append(bev_static)
            bev_flow_list.append(p_flow)
            bev_gtbox_list.append(p_gtbox)

        probs_by_v = {
            "ltf_static3d": torch.stack(bev_static_list, dim=0),
            "ltf_oracle_flow": torch.stack(bev_flow_list, dim=0),
            "ltf_oracle_4d_gtbox": torch.stack(bev_gtbox_list, dim=0),
        }

        with torch.inference_mode():
            proposals, base_scores = generate_local_corridor_around_base(
                ltf_poses_b, prior_sigma=args.prior_sigma
            )
            for v_name in VARIANTS:
                if v_name == "ltf_base":
                    chosen_b = ltf_poses_b
                else:
                    v_out = verifier(
                        proposals,
                        base_scores,
                        probs_by_v[v_name],
                        vis_flat_dummy,
                        command_b,
                        mode_override="physics_only",
                    )
                    best_idx = v_out["total_scores"].argmax(dim=-1)
                    chosen_b = proposals[torch.arange(b_len, device=device), best_idx]

                chosen_np = chosen_b.detach().cpu().numpy().astype(np.float32)
                base_np = ltf_poses_b.detach().cpu().numpy().astype(np.float32)
                for i, it in enumerate(sub):
                    st, tok = str(it["stage"]), str(it["token"])
                    poses_by_variant[v_name][st][tok] = chosen_np[i]
                    stats[(v_name, st)]["total"] += 1
                    if float(np.linalg.norm(chosen_np[i, :, :2] - base_np[i, :, :2], axis=-1).mean()) > 1e-3:
                        stats[(v_name, st)]["changed"] += 1

    print("\n=== Oracle 4D Intervention Summary ===")
    for v_name in VARIANTS:
        if v_name == "ltf_base":
            continue
        for st in ("first_stage", "second_stage"):
            r = stats[(v_name, st)]
            tot = max(1, r["total"])
            print(f"  {v_name:22s} {st:12s} | changed={r['changed']/tot*100:5.1f}%")

    for v_name in VARIANTS:
        out_p = out_dir / f"poses_{v_name}.pkl"
        with open(out_p, "wb") as f:
            pickle.dump(poses_by_variant[v_name], f)
        print(f"[oracle4d] Saved {out_p}")


if __name__ == "__main__":
    main()
