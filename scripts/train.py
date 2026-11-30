"""Training and evaluation entry point for 4D-GeoVerify v2."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.data.counterfactuals import generate_counterfactual_negatives
from geoverify4d.data.nuscenes_dataset import (
    CachedGeoVerifyDataset,
    collate_geoverify_batch,
    ensure_nuscenes_meta,
)
from geoverify4d.data.synthetic import SyntheticDynamicTrafficDataset
from geoverify4d.encoders.backbones import resolve_device
from geoverify4d.eval.metrics import evaluate_predictions
from geoverify4d.models.forecaster_4d import GeoForecaster4D, compute_4d_flow_loss, compute_4d_geo_loss
from geoverify4d.models.verifier import GeoEnergyVerifier4D, compute_verifier_loss
from geoverify4d.planners.proposals import (
    BaseImitationScorer,
    KinematicLatticeProposalGenerator,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_datasets(
    dataset_type: str,
    cfg: GeoVerifyConfig,
    cache_dir: str | None = None,
    syn_train: int = 240,
    syn_val: int = 80,
    meta_dir: str | Path | None = None,
    version: str = "v1.0-trainval",
) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, int]:
    """Return (train_ds, val_ds, visual_dim)."""
    if dataset_type == "synthetic":
        vis_dim = 128
        train_ds = SyntheticDynamicTrafficDataset(
            num_samples=syn_train,
            split="train",
            bev_cfg=cfg.bev,
            horizon=cfg.encoder.future_horizon,
            visual_dim=vis_dim,
            seed=cfg.train.seed,
        )
        val_ds = SyntheticDynamicTrafficDataset(
            num_samples=syn_val,
            split="val",
            bev_cfg=cfg.bev,
            horizon=cfg.encoder.future_horizon,
            visual_dim=vis_dim,
            seed=cfg.train.seed,
        )
        return train_ds, val_ds, vis_dim

    if dataset_type == "nuscenes_cache":
        if cache_dir is None:
            raise ValueError("--cache-dir is required for dataset=nuscenes_cache")
        train_ds = CachedGeoVerifyDataset(cache_dir, split="train", meta_dir=meta_dir, version=version, bev_cfg=cfg.bev)
        val_ds = CachedGeoVerifyDataset(cache_dir, split="val", meta_dir=meta_dir, version=version, bev_cfg=cfg.bev)
        sample0 = train_ds[0]
        vis_dim = int(sample0["vis_tokens"].shape[-1])
        cfg.encoder.future_horizon = int(sample0["expert_traj"].shape[0])
        return train_ds, val_ds, vis_dim

    raise ValueError(f"Unknown dataset type: {dataset_type}")


def train_base_planner(
    train_loader: DataLoader,
    cfg: GeoVerifyConfig,
    device: torch.device,
    epochs: int = 12,
) -> BaseImitationScorer:
    """Train the imitation-only base planner once so all verifier ablations share identical base proposals."""
    set_seed(cfg.train.seed)
    prop_gen = KinematicLatticeProposalGenerator(
        horizon=cfg.encoder.future_horizon,
        num_proposals=cfg.train.num_proposals,
    )
    base_scorer = BaseImitationScorer(d_model=cfg.model.d_model, horizon=cfg.encoder.future_horizon).to(device)
    opt = torch.optim.AdamW(base_scorer.parameters(), lr=1e-3, weight_decay=1e-4)

    base_scorer.train()
    for _ in range(max(4, epochs)):
        for batch in train_loader:
            ego_kin = batch["ego_kin"].to(device)
            expert_traj = batch["expert_traj"].to(device)
            command = batch["command"].to(device)

            proposals = prop_gen.generate(ego_kin)
            scores = base_scorer(proposals, ego_kin, command)
            loss = base_scorer.imitation_loss(proposals, scores, expert_traj)

            opt.zero_grad()
            loss.backward()
            opt.step()

    base_scorer.eval()
    for p in base_scorer.parameters():
        p.requires_grad_(False)
    return base_scorer


@torch.no_grad()
def evaluate_model(
    val_loader: DataLoader,
    forecaster: GeoForecaster4D,
    verifier: GeoEnergyVerifier4D,
    base_scorer: BaseImitationScorer,
    prop_gen: KinematicLatticeProposalGenerator,
    cfg: GeoVerifyConfig,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate reranked trajectories and 4D occupancy prediction on validation split."""
    forecaster.eval()
    verifier.eval()

    all_sel = []
    all_exp = []
    all_boxes = []
    all_pred_bev = []
    all_gt_bev = []
    all_vis_fut = []
    latencies_ms = []

    for batch in val_loader:
        vis_tokens = batch["vis_tokens"].to(device)
        bev_t0 = batch["bev_t0"].to(device)
        bev_hist = batch["bev_hist"].to(device) if "bev_hist" in batch else None
        vis_t0 = batch["vis_t0"].to(device)
        ego_kin = batch["ego_kin"].to(device)
        expert_traj = batch["expert_traj"].to(device)
        command = batch["command"].to(device)

        t0 = time.perf_counter()
        proposals = prop_gen.generate(ego_kin)
        base_scores = base_scorer(proposals, ego_kin, command)
        f_out = forecaster(vis_tokens, bev_t0, vis_t0, ego_kin, bev_hist=bev_hist)
        v_out = verifier(
            proposals,
            base_scores,
            f_out["probs"],
            f_out["vis_flat"],
            command,
        )
        best_idx = v_out["total_scores"].argmax(dim=-1)  # (B,)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / vis_tokens.shape[0]
        latencies_ms.append(elapsed_ms)

        gather_idx = best_idx.view(-1, 1, 1, 1).expand(-1, 1, cfg.encoder.future_horizon, 3)
        selected = torch.gather(proposals, dim=1, index=gather_idx).squeeze(1)

        all_sel.append(selected.cpu().numpy())
        all_exp.append(expert_traj.cpu().numpy())
        all_boxes.extend(batch["gt_boxes"])
        all_pred_bev.append(f_out["probs"].cpu().numpy())
        all_gt_bev.append(batch["bev_future"].cpu().numpy())
        all_vis_fut.append(batch["vis_future"].cpu().numpy())

    metrics = evaluate_predictions(
        selected_trajs=np.concatenate(all_sel, axis=0),
        expert_trajs=np.concatenate(all_exp, axis=0),
        gt_boxes_batch=all_boxes,
        bev_cfg=cfg.bev,
        pred_bev_probs=np.concatenate(all_pred_bev, axis=0),
        gt_bev_future=np.concatenate(all_gt_bev, axis=0),
        vis_future=np.concatenate(all_vis_fut, axis=0),
    )

    n_params = sum(p.numel() for p in forecaster.parameters() if p.requires_grad) + sum(
        p.numel() for p in verifier.parameters() if p.requires_grad
    )
    metrics["Latency_ms"] = float(np.mean(latencies_ms))
    metrics["Trainable_Params_M"] = float(n_params / 1e6)
    return metrics


def train_and_evaluate(
    cfg: GeoVerifyConfig,
    train_ds: torch.utils.data.Dataset,
    val_ds: torch.utils.data.Dataset,
    visual_dim: int,
    device: torch.device,
    shared_base_scorer: BaseImitationScorer | None = None,
    verbose: bool = True,
) -> Tuple[Dict[str, float], Dict[str, list], GeoForecaster4D, GeoEnergyVerifier4D, BaseImitationScorer]:
    """Train GeoForecaster4D + GeoEnergyVerifier4D and return evaluation metrics + history."""
    cfg = copy.deepcopy(cfg)
    set_seed(cfg.train.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_geoverify_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_geoverify_batch,
    )

    prop_gen = KinematicLatticeProposalGenerator(
        horizon=cfg.encoder.future_horizon,
        num_proposals=cfg.train.num_proposals,
    )
    if shared_base_scorer is None:
        base_scorer = train_base_planner(train_loader, cfg, device, epochs=cfg.train.epochs)
    else:
        base_scorer = shared_base_scorer

    forecaster = GeoForecaster4D(
        bev_cfg=cfg.bev,
        model_cfg=cfg.model,
        visual_dim=visual_dim,
        horizon=cfg.encoder.future_horizon,
        num_cams=len(cfg.bev.front_cameras),
    ).to(device)

    verifier = GeoEnergyVerifier4D(
        bev_cfg=cfg.bev,
        model_cfg=cfg.model,
        visual_dim=visual_dim,
        horizon=cfg.encoder.future_horizon,
    ).to(device)

    history: Dict[str, list] = {"loss_total": [], "loss_4d": [], "loss_cf": [], "loss_jepa": []}

    # If base_only, no verifier/forecaster training needed
    if cfg.model.verifier_mode == "base_only":
        metrics = evaluate_model(val_loader, forecaster, verifier, base_scorer, prop_gen, cfg, device)
        return metrics, history, forecaster, verifier, base_scorer

    params = [p for p in list(forecaster.parameters()) + list(verifier.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.train.epochs), eta_min=cfg.train.lr * 0.05
    )
    warmup_epochs = max(1, cfg.train.epochs // 3)

    for epoch in range(1, cfg.train.epochs + 1):
        forecaster.train()
        verifier.train()
        ep_tot, ep_4d, ep_cf, ep_jepa, n_steps = 0.0, 0.0, 0.0, 0.0, 0

        for batch in train_loader:
            vis_tokens = batch["vis_tokens"].to(device)
            z_fut_pooled = batch["z_fut_pooled"].to(device)
            bev_t0 = batch["bev_t0"].to(device)
            bev_hist = batch["bev_hist"].to(device) if "bev_hist" in batch else None
            vis_t0 = batch["vis_t0"].to(device)
            bev_future = batch["bev_future"].to(device)
            vis_future = batch["vis_future"].to(device)
            ego_kin = batch["ego_kin"].to(device)
            expert_traj = batch["expert_traj"].to(device)
            command = batch["command"].to(device)

            with torch.no_grad():
                proposals = prop_gen.generate(ego_kin)
                neg_trajs, severity = generate_counterfactual_negatives(
                    expert_traj,
                    bev_future,
                    vis_future,
                    proposals,
                    cfg.bev,
                    num_neg=cfg.train.num_negatives,
                )
                base_exp = base_scorer(expert_traj.unsqueeze(1), ego_kin, command).squeeze(1)
                base_neg = base_scorer(neg_trajs, ego_kin, command)

            f_out = forecaster(vis_tokens, bev_t0, vis_t0, ego_kin, bev_hist=bev_hist)

            loss = torch.tensor(0.0, device=device)
            geo_stats = {"loss_4d_total": 0.0}
            if cfg.model.forecaster_mode in ("flow_4d", "flow_4d_no_vjepa", "flow_4d_hist_bev"):
                l_4d, geo_stats = compute_4d_flow_loss(
                    f_out["probs"],
                    f_out["vel_bev"],
                    bev_t0,
                    vis_t0,
                    bev_future,
                    vis_future,
                    cfg.bev,
                )
                loss = loss + cfg.train.w_4d_geo * l_4d
            elif cfg.model.forecaster_mode != "static_3d":
                l_4d, geo_stats = compute_4d_geo_loss(
                    f_out["logits"], f_out["probs"], bev_future, vis_future, cfg.bev
                )
                loss = loss + cfg.train.w_4d_geo * l_4d

            bev_probs_in = f_out["probs"].detach() if epoch <= warmup_epochs else f_out["probs"]
            l_ver, ver_stats = compute_verifier_loss(
                verifier=verifier,
                expert_traj=expert_traj,
                neg_trajs=neg_trajs,
                severity=severity,
                bev_probs=bev_probs_in,
                vis_flat=f_out["vis_flat"],
                command=command,
                z_fut_pooled=z_fut_pooled,
                base_expert_score=base_exp,
                base_neg_scores=base_neg,
            )
            loss = loss + cfg.train.w_cf * l_ver

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
            optimizer.step()

            ep_tot += float(loss.detach().item())
            ep_4d += geo_stats["loss_4d_total"]
            ep_cf += ver_stats["loss_cf_margin"] + 0.5 * ver_stats["loss_cf_nce"]
            ep_jepa += ver_stats["loss_jepa"]
            n_steps += 1

        scheduler.step()
        history["loss_total"].append(ep_tot / max(n_steps, 1))
        history["loss_4d"].append(ep_4d / max(n_steps, 1))
        history["loss_cf"].append(ep_cf / max(n_steps, 1))
        history["loss_jepa"].append(ep_jepa / max(n_steps, 1))
        if verbose and (epoch == 1 or epoch == cfg.train.epochs or epoch % 4 == 0):
            print(
                f"  Epoch {epoch:02d}/{cfg.train.epochs:02d} | "
                f"loss={history['loss_total'][-1]:.4f} | "
                f"4d={history['loss_4d'][-1]:.4f} | "
                f"cf={history['loss_cf'][-1]:.4f} | "
                f"jepa={history['loss_jepa'][-1]:.4f}"
            )

    metrics = evaluate_model(val_loader, forecaster, verifier, base_scorer, prop_gen, cfg, device)
    return metrics, history, forecaster, verifier, base_scorer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate 4D-GeoVerify v2")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "nuscenes_cache"])
    parser.add_argument("--cache-dir", type=str, default="data/cache/nuscenes_mini")
    parser.add_argument("--meta-dir", type=str, default=None)
    parser.add_argument("--meta-tgz", type=str, default=None)
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--forecaster-mode", type=str, default=None)
    parser.add_argument("--verifier-mode", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs/run")
    args = parser.parse_args()

    cfg = GeoVerifyConfig.from_yaml(args.config)
    if args.forecaster_mode:
        cfg.model.forecaster_mode = args.forecaster_mode
    if args.verifier_mode:
        cfg.model.verifier_mode = args.verifier_mode
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size

    device = resolve_device(args.device)
    print(f"[train] Device: {device} | Dataset: {args.dataset} | Mode: {cfg.model.forecaster_mode}/{cfg.model.verifier_mode}")

    meta_root = ensure_nuscenes_meta(args.meta_dir, args.meta_tgz, args.version) if args.dataset == "nuscenes_cache" else None
    train_ds, val_ds, vis_dim = build_datasets(
        args.dataset, cfg, cache_dir=args.cache_dir, meta_dir=meta_root, version=args.version
    )
    metrics, history, forecaster, verifier, base_scorer = train_and_evaluate(
        cfg, train_ds, val_ds, vis_dim, device
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "forecaster": forecaster.state_dict(),
            "verifier": verifier.state_dict(),
            "base_scorer": base_scorer.state_dict(),
            "config": cfg.to_dict(),
        },
        out_dir / "checkpoint.pt",
    )
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "history": history}, f, indent=2)

    print("[eval] Results:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
