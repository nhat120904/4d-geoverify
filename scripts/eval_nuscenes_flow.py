"""Day 2 Cam4DOcc-style Go/No-Go evaluation with paired bootstrap CIs on nuScenes val."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from geoverify4d.adapters.navsim_agent import _adapt_horizon_state_dict
from geoverify4d.config import BEVConfig, GeoVerifyConfig
from geoverify4d.data.nuscenes_dataset import (
    CachedGeoVerifyDataset,
    NuScenesMiniIndex,
    _pose_to_matrix,
    _yaw_from_matrix,
    collate_geoverify_batch,
    ensure_nuscenes_meta,
)
from geoverify4d.encoders.backbones import resolve_device
from geoverify4d.models.forecaster_4d import (
    GeoForecaster4D,
    anchor_4d_probs_with_t0,
    noisy_or_forward_splat,
)
from geoverify4d.models.verifier import GeoEnergyVerifier4D


def _rasterize_boxes(
    boxes: Sequence[Tuple[float, float, float, float, float]],
    gx: np.ndarray,
    gy: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Rasterize oriented boxes (cx, cy, yaw, l, w) onto BEV grid; return mask and owner index."""
    mask = np.zeros(gx.shape, dtype=bool)
    owner = np.full(gx.shape, -1, dtype=np.int32)
    for idx, (cx, cy, yaw, l, w) in enumerate(boxes):
        dx = gx - float(cx)
        dy = gy - float(cy)
        c, s = np.cos(float(yaw)), np.sin(float(yaw))
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        inside = (np.abs(lx) <= 0.5 * float(l)) & (np.abs(ly) <= 0.5 * float(w))
        mask |= inside
        owner[inside] = idx
    return mask, owner


def _dilate_mask(mask: np.ndarray, radius_cells: int = 2) -> np.ndarray:
    """Binary square dilation via pure NumPy shifted OR."""
    if radius_cells <= 0:
        return mask
    nx, ny = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    padded = np.pad(mask, radius_cells, mode="constant", constant_values=False)
    for dx in range(-radius_cells, radius_cells + 1):
        for dy in range(-radius_cells, radius_cells + 1):
            x0 = radius_cells + dx
            y0 = radius_cells + dy
            out |= padded[x0 : x0 + nx, y0 : y0 + ny]
    return out


def build_gt_dynamic_static_targets(
    sample_id: str,
    horizon: int,
    bev_cfg: BEVConfig,
    gx: np.ndarray,
    gy: np.ndarray,
    index: Optional[NuScenesMiniIndex],
    cached_gt_boxes: Sequence,
    dt: float = 0.5,
    dyn_speed_thresh: float = 0.5,
    max_dist: float = 42.0,
) -> dict:
    """Construct evaluation-only dynamic/static masks and GT ego-frame velocities."""
    dyn_masks = np.zeros((horizon, bev_cfg.nx, bev_cfg.ny), dtype=bool)
    stat_masks = np.zeros((horizon, bev_cfg.nx, bev_cfg.ny), dtype=bool)
    dyn_t0_mask = np.zeros((bev_cfg.nx, bev_cfg.ny), dtype=bool)
    stat_t0_mask = np.zeros((bev_cfg.nx, bev_cfg.ny), dtype=bool)
    gt_vel_t0 = np.zeros((2, bev_cfg.nx, bev_cfg.ny), dtype=np.float32)

    if index is not None and "_" in sample_id:
        sample_token = sample_id.split("_", 1)[1]
        if sample_token in index.tables["sample"]:
            T_ref_to_global = index.get_ego_pose(sample_token)
            T_global_to_ref = np.linalg.inv(T_ref_to_global).astype(np.float32)

            toks = [sample_token]
            cur = sample_token
            for _ in range(horizon):
                nxt = index.tables["sample"].get(cur, {}).get("next", "")
                toks.append(nxt)
                cur = nxt

            inst_tracks: Dict[str, Dict[int, Tuple[float, float, float, float, float]]] = {}
            for step_idx, tok in enumerate(toks):
                if not tok:
                    continue
                for ann in index.anns_by_sample.get(tok, []):
                    inst_tok = ann["instance_token"]
                    inst = index.tables["instance"][inst_tok]
                    cat_name = index.tables["category"][inst["category_token"]]["name"]
                    if not cat_name.startswith(index.OBSTACLE_PREFIXES):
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
                    inst_tracks.setdefault(inst_tok, {})[step_idx] = (cx, cy, yaw, l, w)

            dyn_boxes_by_step: List[List[Tuple[float, float, float, float, float]]] = [[] for _ in range(horizon + 1)]
            stat_boxes_by_step: List[List[Tuple[float, float, float, float, float]]] = [[] for _ in range(horizon + 1)]
            dyn_vels_t0: List[Tuple[float, float]] = []

            for track in inst_tracks.values():
                steps = sorted(track.keys())
                is_dyn = False
                vx, vy = 0.0, 0.0
                if len(steps) >= 2:
                    s0, s1 = steps[0], steps[-1]
                    dt_span = max((s1 - s0) * dt, dt)
                    dx_tot = track[s1][0] - track[s0][0]
                    dy_tot = track[s1][1] - track[s0][1]
                    speed = float(np.hypot(dx_tot, dy_tot) / dt_span)
                    if speed >= dyn_speed_thresh:
                        is_dyn = True
                        if 0 in track:
                            x0, y0 = track[0][0], track[0][1]
                            ts_fit = [s * dt for s in steps if 1 <= s <= min(4, horizon)]
                            if ts_fit:
                                denom = sum(t_s * t_s for t_s in ts_fit)
                                vx = sum(t_s * (track[int(round(t_s / dt))][0] - x0) for t_s in ts_fit) / denom
                                vy = sum(t_s * (track[int(round(t_s / dt))][1] - y0) for t_s in ts_fit) / denom
                            else:
                                vx, vy = dx_tot / dt_span, dy_tot / dt_span

                for s in steps:
                    if is_dyn:
                        dyn_boxes_by_step[s].append(track[s])
                        if s == 0:
                            dyn_vels_t0.append((vx, vy))
                    else:
                        stat_boxes_by_step[s].append(track[s])

            dyn_t0_mask, dyn_owner0 = _rasterize_boxes(dyn_boxes_by_step[0], gx, gy)
            if dyn_vels_t0:
                vel_arr = np.asarray(dyn_vels_t0, dtype=np.float32)
                valid0 = dyn_owner0 >= 0
                gt_vel_t0[0, valid0] = vel_arr[dyn_owner0[valid0], 0]
                gt_vel_t0[1, valid0] = vel_arr[dyn_owner0[valid0], 1]
            stat_t0_mask, _ = _rasterize_boxes(stat_boxes_by_step[0], gx, gy)
            stat_t0_mask &= ~dyn_t0_mask

            for h in range(horizon):
                dm, _ = _rasterize_boxes(dyn_boxes_by_step[h + 1], gx, gy)
                sm, _ = _rasterize_boxes(stat_boxes_by_step[h + 1], gx, gy)
                dyn_masks[h] = dm
                stat_masks[h] = sm & ~dm

            roi_dyn = _dilate_mask(dyn_t0_mask | dyn_masks.any(axis=0), radius_cells=2)
            return {
                "dyn_masks": dyn_masks,
                "stat_masks": stat_masks,
                "dyn_t0_mask": dyn_t0_mask,
                "stat_t0_mask": stat_t0_mask,
                "gt_vel_t0": gt_vel_t0,
                "roi_dyn": roi_dyn,
            }

    # Fallback when nuScenes metadata JSONs are not supplied
    if cached_gt_boxes and len(cached_gt_boxes) >= 2:
        boxes0 = cached_gt_boxes[0]
        boxes_end = cached_gt_boxes[min(horizon - 1, len(cached_gt_boxes) - 1)]
        for h in range(min(horizon, len(cached_gt_boxes))):
            step_boxes = cached_gt_boxes[h]
            dyn_b, stat_b = [], []
            for b in step_boxes:
                dists = [np.hypot(b[0] - b0[0], b[1] - b0[1]) for b0 in boxes0] if boxes0 else []
                min_d = min(dists) if dists else 0.0
                if h >= 1 and min_d >= dyn_speed_thresh * h * dt:
                    dyn_b.append(tuple(b))
                else:
                    stat_b.append(tuple(b))
            dm, _ = _rasterize_boxes(dyn_b, gx, gy)
            sm, _ = _rasterize_boxes(stat_b, gx, gy)
            dyn_masks[h] = dm
            stat_masks[h] = sm & ~dm
        if boxes0 and boxes_end:
            dyn_b0, dyn_v0, stat_b0 = [], [], []
            dt_span = max((min(horizon - 1, len(cached_gt_boxes) - 1)) * dt, dt)
            for b0 in boxes0:
                best = min(boxes_end, key=lambda be: np.hypot(be[0] - b0[0], be[1] - b0[1]))
                disp = np.hypot(best[0] - b0[0], best[1] - b0[1])
                if 1.0 <= disp <= 25.0:
                    dyn_b0.append(tuple(b0))
                    dyn_v0.append(((best[0] - b0[0]) / dt_span, (best[1] - b0[1]) / dt_span))
                else:
                    stat_b0.append(tuple(b0))
            dyn_t0_mask, dyn_owner0 = _rasterize_boxes(dyn_b0, gx, gy)
            if dyn_v0:
                vel_arr = np.asarray(dyn_v0, dtype=np.float32)
                valid0 = dyn_owner0 >= 0
                gt_vel_t0[0, valid0] = vel_arr[dyn_owner0[valid0], 0]
                gt_vel_t0[1, valid0] = vel_arr[dyn_owner0[valid0], 1]
            stat_t0_mask, _ = _rasterize_boxes(stat_b0, gx, gy)
            stat_t0_mask &= ~dyn_t0_mask

    roi_dyn = _dilate_mask(dyn_t0_mask | dyn_masks.any(axis=0), radius_cells=2)
    return {
        "dyn_masks": dyn_masks,
        "stat_masks": stat_masks,
        "dyn_t0_mask": dyn_t0_mask,
        "stat_t0_mask": stat_t0_mask,
        "gt_vel_t0": gt_vel_t0,
        "roi_dyn": roi_dyn,
    }


def _bootstrap_ratio_ci(num: np.ndarray, den: np.ndarray, idx_boot: np.ndarray) -> List[float]:
    n_sum = num[idx_boot].sum(axis=1)
    d_sum = np.maximum(den[idx_boot].sum(axis=1), 1e-8)
    vals = n_sum / d_sum
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


@torch.no_grad()
def evaluate_forecaster_variant(
    label: str,
    forecaster: Optional[GeoForecaster4D],
    forecaster_mode: str,
    val_loader: DataLoader,
    gt_records: List[dict],
    bev_cfg: BEVConfig,
    device: torch.device,
    return_per_window: bool = False,
) -> Any:
    """Compute Cam4DOcc-style Dynamic/Static IoU, Flow EPE, and optional per-window stats."""
    if forecaster is not None:
        forecaster.eval()
    H = int(gt_records[0]["dyn_masks"].shape[0])
    n_win = len(gt_records)

    epe_sum_w = np.zeros(n_win, dtype=np.float64)
    epe_cnt_w = np.zeros(n_win, dtype=np.float64)
    spd_dyn_sum_w = np.zeros(n_win, dtype=np.float64)
    spd_stat_sum_w = np.zeros(n_win, dtype=np.float64)
    spd_stat_cnt_w = np.zeros(n_win, dtype=np.float64)
    dyn2_inter_w = np.zeros(n_win, dtype=np.float64)
    dyn2_union_w = np.zeros(n_win, dtype=np.float64)

    overall_inter, overall_union = 0, 0
    dyn_roi_inter, dyn_roi_union = 0, 0
    dyn_step_inter = np.zeros(H, dtype=np.int64)
    dyn_step_union = np.zeros(H, dtype=np.int64)
    dyn_recall_tp, dyn_recall_tot = 0, 0
    stat_inter, stat_union = 0, 0

    idx_2s = min(H - 1, 3)  # 4th step = t=2.0s at 2Hz
    cursor = 0
    for batch in val_loader:
        B = batch["vis_tokens"].shape[0]
        vis_tokens = batch["vis_tokens"].to(device)
        bev_t0 = batch["bev_t0"].to(device)
        bev_hist = batch["bev_hist"].to(device) if "bev_hist" in batch else None
        vis_t0 = batch["vis_t0"].to(device)
        ego_kin = batch["ego_kin"].to(device)

        if forecaster_mode == "oracle_gt_vel":
            vel_np = np.stack([gt_records[cursor + i]["gt_vel_t0"] for i in range(B)], axis=0).astype(np.float32)
            vel_t = torch.from_numpy(vel_np).to(device=device, dtype=bev_t0.dtype)
            taus = (torch.arange(1, H + 1, device=device, dtype=bev_t0.dtype) * 0.5).view(1, H, 1, 1, 1)
            obs_or = noisy_or_forward_splat(bev_t0[:, 0], vel_t.unsqueeze(1) * taus, bev_cfg)
            gnd_rep = bev_t0[:, 1].unsqueeze(1).expand(B, H, bev_cfg.nx, bev_cfg.ny)
            probs = torch.stack([obs_or, gnd_rep], dim=2)
        elif forecaster_mode == "static_3d" or forecaster is None:
            probs = bev_t0.unsqueeze(1).expand(B, H, 2, bev_cfg.nx, bev_cfg.ny)
            vel_np = np.zeros((B, 2, bev_cfg.nx, bev_cfg.ny), dtype=np.float32)
        else:
            f_out = forecaster(
                vis_tokens, bev_t0, vis_t0, ego_kin, mode_override=forecaster_mode, bev_hist=bev_hist
            )
            probs = f_out["probs"]
            if not forecaster_mode.startswith("flow_4d"):
                probs = anchor_4d_probs_with_t0(probs, bev_t0, vis_t0)
            vel_np = (
                f_out["vel_bev"].detach().cpu().numpy()
                if "vel_bev" in f_out
                else np.zeros((B, 2, bev_cfg.nx, bev_cfg.ny), dtype=np.float32)
            )

        pred_obs = (probs[:, :, 0].detach().cpu().numpy() >= 0.35)
        gt_obs = (batch["bev_future"][:, :, 0].numpy() >= 0.35)
        vis_fut = (batch["vis_future"][:, :, 0].numpy() > 0.5)
        vis0_np = (batch["vis_t0"][:, 0].numpy() > 0.5)

        for i in range(B):
            w_idx = cursor
            gt = gt_records[w_idx]
            cursor += 1
            vf = vis_fut[i]
            po = pred_obs[i]
            go = gt_obs[i]

            overall_inter += int((po & go & vf).sum())
            overall_union += int(((po | go) & vf).sum())

            roi = gt["roi_dyn"][None, :, :] & vf & (~gt["stat_masks"])
            dm = gt["dyn_masks"] & vf
            dyn_roi_inter += int((po & dm).sum())
            dyn_roi_union += int(((po & roi) | dm).sum())
            dyn_recall_tp += int((po & dm).sum())
            dyn_recall_tot += int(dm.sum())

            for h in range(H):
                inter_h = int((po[h] & dm[h]).sum())
                union_h = int(((po[h] & roi[h]) | dm[h]).sum())
                dyn_step_inter[h] += inter_h
                dyn_step_union[h] += union_h
                if h == idx_2s:
                    dyn2_inter_w[w_idx] = inter_h
                    dyn2_union_w[w_idx] = union_h

            sm = gt["stat_masks"] & vf
            stat_roi = (np.broadcast_to(gt["stat_t0_mask"][None, :, :], sm.shape) | gt["stat_masks"]) & vf & (~gt["dyn_masks"])
            stat_inter += int((po & sm).sum())
            stat_union += int(((po & stat_roi) | sm).sum())

            dt0 = gt["dyn_t0_mask"] & vis0_np[i]
            st0 = gt["stat_t0_mask"] & vis0_np[i]
            if np.any(dt0):
                diff = vel_np[i][:, dt0] - gt["gt_vel_t0"][:, dt0]
                epe_arr = np.linalg.norm(diff, axis=0)
                epe_sum_w[w_idx] = float(epe_arr.sum())
                epe_cnt_w[w_idx] = float(epe_arr.size)
                pred_spd = np.hypot(vel_np[i, 0][dt0], vel_np[i, 1][dt0])
                spd_dyn_sum_w[w_idx] = float(pred_spd.sum())
            if np.any(st0):
                pred_spd_s = np.hypot(vel_np[i, 0][st0], vel_np[i, 1][st0])
                spd_stat_sum_w[w_idx] = float(pred_spd_s.sum())
                spd_stat_cnt_w[w_idx] = float(pred_spd_s.size)

    out: Dict[str, Any] = {
        "variant": label,
        "forecaster_mode": forecaster_mode,
        "Overall_Obs_IoU": float(overall_inter / max(overall_union, 1)),
        "GT_Dyn_IoU_ROI": float(dyn_roi_inter / max(dyn_roi_union, 1)),
        "GT_Dyn_Recall": float(dyn_recall_tp / max(dyn_recall_tot, 1)),
        "GT_Stat_IoU": float(stat_inter / max(stat_union, 1)),
        "Dyn_Flow_EPE_mps": float(epe_sum_w.sum() / max(epe_cnt_w.sum(), 1.0)),
        "Mean_Speed_Dyn_mps": float(spd_dyn_sum_w.sum() / max(epe_cnt_w.sum(), 1.0)),
        "Mean_Speed_Stat_mps": float(spd_stat_sum_w.sum() / max(spd_stat_cnt_w.sum(), 1.0)),
        "Eval_Dyn_Cells": int(epe_cnt_w.sum()),
    }
    for sec in (1, 2, 3, 4):
        idx = sec * 2 - 1
        if 0 <= idx < H:
            out[f"GT_Dyn_IoU@{sec}s"] = float(dyn_step_inter[idx] / max(dyn_step_union[idx], 1))

    if not return_per_window:
        return out

    win_stats = {
        "epe_sum": epe_sum_w,
        "epe_cnt": epe_cnt_w,
        "stat_spd_sum": spd_stat_sum_w,
        "stat_spd_cnt": spd_stat_cnt_w,
        "dyn2_inter": dyn2_inter_w,
        "dyn2_union": dyn2_union_w,
    }
    return out, win_stats


def evaluate_go_no_go(
    results: List[Dict[str, Any]],
    win_stats_by_variant: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Attach paired window-bootstrap 95% CIs and evaluate pre-registered Day 2 Go/No-Go criteria."""
    cf_row = next((r for r in results if r.get("forecaster_mode") == "static_3d" or "Copy_Forward" in str(r["variant"])), results[0])
    cf_name = str(cf_row["variant"])

    # Pick primary flow_4d (+ V-JEPA) row
    flow_vjepa = next(
        (r for r in results if r.get("forecaster_mode") == "flow_4d" or "VJEPA2" in str(r["variant"])),
        next((r for r in results if str(r.get("forecaster_mode", "")).startswith("flow_4d")), None),
    )
    flow_novjepa = next(
        (r for r in results if r.get("forecaster_mode") == "flow_4d_no_vjepa" or "NoVJEPA" in str(r["variant"])),
        None,
    )
    flow_histbev = next(
        (r for r in results if r.get("forecaster_mode") == "flow_4d_hist_bev" or "HistBEV" in str(r["variant"])),
        None,
    )

    idx_boot = None
    if win_stats_by_variant and bootstrap_samples > 0:
        first_ws = win_stats_by_variant[cf_name]
        n_win = len(first_ws["epe_sum"])
        if n_win > 1:
            rng = np.random.default_rng(seed)
            idx_boot = rng.integers(0, n_win, size=(bootstrap_samples, n_win))

    for r in results:
        name = str(r["variant"])
        cf_epe = max(float(cf_row["Dyn_Flow_EPE_mps"]), 1e-6)
        red_pct = (cf_epe - float(r["Dyn_Flow_EPE_mps"])) / cf_epe * 100.0
        r["EPE_Reduction_vs_CF_pct"] = float(red_pct)
        if idx_boot is not None and name in win_stats_by_variant:
            ws = win_stats_by_variant[name]
            cf_ws = win_stats_by_variant[cf_name]
            r["Dyn_Flow_EPE_ci95"] = _bootstrap_ratio_ci(ws["epe_sum"], ws["epe_cnt"], idx_boot)
            r["Mean_Speed_Stat_ci95"] = _bootstrap_ratio_ci(ws["stat_spd_sum"], ws["stat_spd_cnt"], idx_boot)
            r["GT_Dyn_IoU@2s_ci95"] = _bootstrap_ratio_ci(ws["dyn2_inter"], ws["dyn2_union"], idx_boot)

            epe_b = ws["epe_sum"][idx_boot].sum(axis=1) / np.maximum(ws["epe_cnt"][idx_boot].sum(axis=1), 1e-8)
            cf_epe_b = np.maximum(cf_ws["epe_sum"][idx_boot].sum(axis=1) / np.maximum(cf_ws["epe_cnt"][idx_boot].sum(axis=1), 1e-8), 1e-6)
            red_b = (cf_epe_b - epe_b) / cf_epe_b * 100.0
            lo, hi = np.percentile(red_b, [2.5, 97.5])
            r["EPE_Reduction_vs_CF_ci95"] = [float(lo), float(hi)]

    checks: Dict[str, Any] = {}
    if flow_vjepa is not None:
        c1 = float(flow_vjepa["EPE_Reduction_vs_CF_pct"]) >= 30.0
        c2 = float(flow_vjepa["Mean_Speed_Stat_mps"]) < 0.50
        c3 = float(flow_vjepa.get("GT_Dyn_IoU@2s", 0.0)) >= float(cf_row.get("GT_Dyn_IoU@2s", 0.0))
        checks["epe_reduction_ge_30pct"] = {
            "pass": bool(c1),
            "value": float(flow_vjepa["EPE_Reduction_vs_CF_pct"]),
            "threshold": ">= 30.0%",
        }
        checks["static_speed_lt_0_5_mps"] = {
            "pass": bool(c2),
            "value": float(flow_vjepa["Mean_Speed_Stat_mps"]),
            "threshold": "< 0.50 m/s",
        }
        checks["dyn_iou_2s_ge_copy_forward"] = {
            "pass": bool(c3),
            "value": float(flow_vjepa.get("GT_Dyn_IoU@2s", 0.0)),
            "threshold": f">= {float(cf_row.get('GT_Dyn_IoU@2s', 0.0)):.4f}",
        }
        if flow_novjepa is not None:
            c4 = float(flow_vjepa["Dyn_Flow_EPE_mps"]) < float(flow_novjepa["Dyn_Flow_EPE_mps"])
            checks["vjepa_beats_no_vjepa_epe"] = {
                "pass": bool(c4),
                "value": float(flow_vjepa["Dyn_Flow_EPE_mps"]),
                "threshold": f"< {float(flow_novjepa['Dyn_Flow_EPE_mps']):.4f}",
            }
        else:
            c4 = True

        # Diagnostic comparison vs fair 3-frame history BEV baseline (recorded clearly in report)
        hist_diag: Dict[str, Any] = {}
        if flow_histbev is not None:
            delta_hist = float(flow_histbev["Dyn_Flow_EPE_mps"]) - float(flow_vjepa["Dyn_Flow_EPE_mps"])
            hist_diag = {
                "vjepa_beats_hist_bev_epe": bool(delta_hist > 0.0),
                "epe_improvement_vs_hist_bev_mps": delta_hist,
            }
            if idx_boot is not None and str(flow_vjepa["variant"]) in win_stats_by_variant and str(flow_histbev["variant"]) in win_stats_by_variant:
                w_vj = win_stats_by_variant[str(flow_vjepa["variant"])]
                w_hb = win_stats_by_variant[str(flow_histbev["variant"])]
                e_vj = w_vj["epe_sum"][idx_boot].sum(axis=1) / np.maximum(w_vj["epe_cnt"][idx_boot].sum(axis=1), 1e-8)
                e_hb = w_hb["epe_sum"][idx_boot].sum(axis=1) / np.maximum(w_hb["epe_cnt"][idx_boot].sum(axis=1), 1e-8)
                lo, hi = np.percentile(e_hb - e_vj, [2.5, 97.5])
                hist_diag["epe_improvement_ci95_mps"] = [float(lo), float(hi)]

        verdict = "GO" if (c1 and c2 and c3 and c4) else "NO-GO"
        return {
            "verdict": verdict,
            "primary_variant": str(flow_vjepa["variant"]),
            "checks": checks,
            "hist_bev_comparison": hist_diag,
        }

    return {"verdict": "NO-GO", "primary_variant": None, "checks": checks, "hist_bev_comparison": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 4D occupancy & flow vs Copy-Forward on nuScenes val")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--cache-dir", type=str, default="data/cache/nuscenes_trainval_h8")
    parser.add_argument("--meta-dir", type=str, default=None)
    parser.add_argument("--meta-tgz", type=str, default=None)
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--checkpoints", nargs="*", default=[], help="List of label=checkpoint.pt pairs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dyn-speed-thresh", type=float, default=0.5)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default="outputs/nuscenes_flow_eval.json")
    args = parser.parse_args()

    cfg = GeoVerifyConfig.from_yaml(args.config)
    device = resolve_device(args.device)
    meta_root = ensure_nuscenes_meta(args.meta_dir, args.meta_tgz, args.version)
    val_ds = CachedGeoVerifyDataset(
        args.cache_dir, split="val", meta_dir=meta_root, version=args.version, bev_cfg=cfg.bev
    )
    sample0 = val_ds[0]
    horizon = int(sample0["bev_future"].shape[0])
    vis_dim = int(sample0["vis_tokens"].shape[-1])
    cfg.encoder.future_horizon = horizon

    index = NuScenesMiniIndex(meta_root, version=args.version, front_cameras=cfg.bev.front_cameras) if meta_root else None

    xs = np.linspace(cfg.bev.x_min + 0.5 * cfg.bev.resolution, cfg.bev.x_max - 0.5 * cfg.bev.resolution, cfg.bev.nx, dtype=np.float32)
    ys = np.linspace(cfg.bev.y_min + 0.5 * cfg.bev.resolution, cfg.bev.y_max - 0.5 * cfg.bev.resolution, cfg.bev.ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    print(f"[eval_flow] Building GT dynamic/static evaluation targets for {len(val_ds)} val windows (meta={'yes' if index else 'fallback'})...")
    gt_records = [
        build_gt_dynamic_static_targets(
            sample_id=val_ds[i]["sample_id"],
            horizon=horizon,
            bev_cfg=cfg.bev,
            gx=gx,
            gy=gy,
            index=index,
            cached_gt_boxes=val_ds[i]["gt_boxes"],
            dyn_speed_thresh=args.dyn_speed_thresh,
        )
        for i in range(len(val_ds))
    ]
    n_dyn_win = sum(1 for r in gt_records if np.any(r["dyn_masks"]))
    print(f"[eval_flow] Val windows with >=1 moving object: {n_dyn_win}/{len(gt_records)}")

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_geoverify_batch)

    results: List[Dict[str, Any]] = []
    win_stats_by_variant: Dict[str, Dict[str, np.ndarray]] = {}

    cf_res, cf_ws = evaluate_forecaster_variant(
        "Copy_Forward (Static 3D)", None, "static_3d", val_loader, gt_records, cfg.bev, device, return_per_window=True
    )
    results.append(cf_res)
    win_stats_by_variant[str(cf_res["variant"])] = cf_ws

    or_res, or_ws = evaluate_forecaster_variant(
        "Oracle_GT_Vel (Ceiling)", None, "oracle_gt_vel", val_loader, gt_records, cfg.bev, device, return_per_window=True
    )
    results.append(or_res)
    win_stats_by_variant[str(or_res["variant"])] = or_ws

    for spec in args.checkpoints:
        if "=" in spec:
            label, ckpt_str = spec.split("=", 1)
        else:
            ckpt_str = spec
            label = Path(ckpt_str).parent.name
        ckpt = torch.load(ckpt_str, map_location="cpu", weights_only=False)
        f_mode = ckpt.get("config", {}).get("model", {}).get("forecaster_mode", cfg.model.forecaster_mode)
        c_cfg = GeoVerifyConfig.from_yaml(args.config)
        c_cfg.encoder.future_horizon = horizon
        c_cfg.model.forecaster_mode = f_mode
        ckpt_vis_dim = int(ckpt["forecaster"]["vis_proj.1.weight"].shape[1]) if "vis_proj.1.weight" in ckpt["forecaster"] else vis_dim
        forecaster = GeoForecaster4D(
            c_cfg.bev, c_cfg.model, visual_dim=ckpt_vis_dim, horizon=horizon, num_cams=len(c_cfg.bev.front_cameras)
        ).to(device)
        verifier = GeoEnergyVerifier4D(c_cfg.bev, c_cfg.model, visual_dim=ckpt_vis_dim, horizon=horizon).to(device)
        _adapt_horizon_state_dict(forecaster, verifier, ckpt["forecaster"], ckpt["verifier"])
        res, ws = evaluate_forecaster_variant(
            label, forecaster, f_mode, val_loader, gt_records, c_cfg.bev, device, return_per_window=True
        )
        results.append(res)
        win_stats_by_variant[label] = ws

    go_no_go = evaluate_go_no_go(
        results, win_stats_by_variant, bootstrap_samples=args.bootstrap_samples
    )

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"results": results, "go_no_go": go_no_go}, f, indent=2)

    cols = [
        "variant",
        "Overall_Obs_IoU",
        "GT_Dyn_IoU_ROI",
        "GT_Dyn_IoU@2s",
        "GT_Stat_IoU",
        "Dyn_Flow_EPE_mps",
        "EPE_Reduction_vs_CF_pct",
        "Mean_Speed_Dyn_mps",
        "Mean_Speed_Stat_mps",
    ]
    md_lines = [
        "# nuScenes Val — Cam4DOcc Day 2 Go/No-Go Evaluation",
        "",
        f"Windows: `{len(val_ds)}` (`{n_dyn_win}` with dynamic objects) | Paired Bootstrap: `{args.bootstrap_samples}` resamples.",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for r in results:
        row_strs = [str(r["variant"])]
        for c in cols[1:]:
            v = float(r.get(c, 0.0))
            if c == "Dyn_Flow_EPE_mps" and "Dyn_Flow_EPE_ci95" in r:
                lo, hi = r["Dyn_Flow_EPE_ci95"]
                row_strs.append(f"{v:.3f} [{lo:.3f}, {hi:.3f}]")
            elif c == "EPE_Reduction_vs_CF_pct" and "EPE_Reduction_vs_CF_ci95" in r:
                lo, hi = r["EPE_Reduction_vs_CF_ci95"]
                row_strs.append(f"{v:+.1f}% [{lo:+.1f}, {hi:+.1f}]")
            elif c == "Mean_Speed_Stat_mps" and "Mean_Speed_Stat_ci95" in r:
                lo, hi = r["Mean_Speed_Stat_ci95"]
                row_strs.append(f"{v:.3f} [{lo:.3f}, {hi:.3f}]")
            elif c == "GT_Dyn_IoU@2s" and "GT_Dyn_IoU@2s_ci95" in r:
                lo, hi = r["GT_Dyn_IoU@2s_ci95"]
                row_strs.append(f"{v:.4f} [{lo:.4f}, {hi:.4f}]")
            else:
                row_strs.append(f"{v:.4f}")
        md_lines.append("| " + " | ".join(row_strs) + " |")

    md_lines.extend(["", f"## Pre-Registered Day 2 Verdict: **{go_no_go['verdict']}** (`{go_no_go.get('primary_variant')}`)"])
    for cname, cinfo in go_no_go.get("checks", {}).items():
        status_str = "PASS" if cinfo["pass"] else "FAIL"
        md_lines.append(f"- `{cname}`: **{status_str}** (`{cinfo['value']:.4f}`, criterion `{cinfo['threshold']}`)")
    if go_no_go.get("hist_bev_comparison"):
        hc = go_no_go["hist_bev_comparison"]
        ci_str = f", 95% CI {hc['epe_improvement_ci95_mps']}" if "epe_improvement_ci95_mps" in hc else ""
        md_lines.append(
            f"- `vjepa_vs_fair_hist_bev` (diagnostic): EPE diff (HistBEV - VJEPA2) = "
            f"`{hc['epe_improvement_vs_hist_bev_mps']:+.4f} m/s`{ci_str}"
        )

    md_text = "\n".join(md_lines) + "\n"
    md_p = out_p.with_suffix(".md")
    md_p.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
