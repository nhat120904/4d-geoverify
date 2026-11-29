"""Evaluation metrics for trajectory planning (L2, SAT OBB Collision, Progress) and 4D BEV."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from geoverify4d.config import BEVConfig
from geoverify4d.geometry.lifting import check_obb_collision_sat


def evaluate_predictions(
    selected_trajs: np.ndarray,
    expert_trajs: np.ndarray,
    gt_boxes_batch: Sequence[List[List[List[float]]]],
    bev_cfg: BEVConfig,
    pred_bev_probs: np.ndarray | None = None,
    gt_bev_future: np.ndarray | None = None,
    vis_future: np.ndarray | None = None,
    dt: float = 0.5,
) -> Dict[str, float]:
    """Compute open-loop L2, SAT OBB collision rates, progress ratio, and 4D BEV IoU."""
    B, H, _ = selected_trajs.shape

    l2_per_step = np.linalg.norm(selected_trajs[..., :2] - expert_trajs[..., :2], axis=-1)  # (B, H)

    coll_per_step = np.zeros((B, H), dtype=np.float32)
    for b in range(B):
        boxes = gt_boxes_batch[b] if b < len(gt_boxes_batch) else [[] for _ in range(H)]
        if boxes:
            coll_per_step[b] = check_obb_collision_sat(
                selected_trajs[b],
                boxes,
                ego_length=bev_cfg.ego_length,
                ego_width=bev_cfg.ego_width,
            ).astype(np.float32)

    # Cumulative collision within t seconds ("any collision up to horizon t")
    cum_coll = np.maximum.accumulate(coll_per_step, axis=1)

    sel_disp = np.linalg.norm(selected_trajs[:, -1, :2], axis=-1)
    exp_disp = np.maximum(np.linalg.norm(expert_trajs[:, -1, :2], axis=-1), 0.5)
    progress_ratio = float(np.mean(np.minimum(sel_disp / exp_disp, 1.5)))

    metrics: Dict[str, float] = {
        "L2_avg": float(l2_per_step.mean()),
        "Collision_any_pct": float(cum_coll[:, -1].mean() * 100.0),
        "Collision_step_avg_pct": float(coll_per_step.mean() * 100.0),
        "Progress_ratio": progress_ratio,
    }

    for sec in (1, 2, 3):
        idx = int(round(sec / dt)) - 1
        if 0 <= idx < H:
            metrics[f"L2@{sec}s"] = float(l2_per_step[:, : idx + 1].mean())
            metrics[f"Coll@{sec}s_pct"] = float(cum_coll[:, idx].mean() * 100.0)

    if pred_bev_probs is not None and gt_bev_future is not None and vis_future is not None:
        vis = vis_future[:, :, 0] > 0.5
        for ch_idx, ch_name in ((0, "Obs"), (1, "Gnd")):
            pred_bin = (pred_bev_probs[:, :, ch_idx] >= 0.35) & vis
            gt_bin = (gt_bev_future[:, :, ch_idx] >= 0.35) & vis
            inter = np.logical_and(pred_bin, gt_bin).sum()
            union = np.logical_or(pred_bin, gt_bin).sum()
            metrics[f"4D_{ch_name}_IoU"] = float(inter / max(union, 1))

    return metrics
