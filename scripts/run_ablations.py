"""Run the 4-way ablation suite for 4D-GeoVerify v2."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch.utils.data import DataLoader

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.data.nuscenes_dataset import collate_geoverify_batch
from geoverify4d.encoders.backbones import resolve_device
from scripts.train import build_datasets, train_and_evaluate, train_base_planner


ABLATION_VARIANTS = [
    ("Base Only (Imitation)", "static_3d", "base_only"),
    ("+ V-JEPA 2D Semantic", "vjepa_only", "semantic_2d_only"),
    ("+ Static 3D (t=0 only)", "static_3d", "physics_only"),
    ("4D-GeoVerify v2 (Full)", "full_4d", "full_factorized"),
]


def format_markdown_table(rows: List[Dict[str, object]]) -> str:
    headers = [
        "Variant",
        "L2_avg (m)",
        "Coll_any (%)",
        "Coll@2s (%)",
        "Progress",
        "4D_Obs_IoU",
        "4D_Gnd_IoU",
        "Params (M)",
        "Latency (ms)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:" for _ in headers[1:]]) + " |",
    ]
    for r in rows:
        m = r["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["name"]),
                    f"{m.get('L2_avg', 0.0):.3f}",
                    f"{m.get('Collision_any_pct', 0.0):.2f}",
                    f"{m.get('Coll@2s_pct', 0.0):.2f}",
                    f"{m.get('Progress_ratio', 0.0):.3f}",
                    f"{m.get('4D_Obs_IoU', 0.0):.3f}",
                    f"{m.get('4D_Gnd_IoU', 0.0):.3f}",
                    f"{m.get('Trainable_Params_M', 0.0):.2f}",
                    f"{m.get('Latency_ms', 0.0):.2f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-way ablation suite for 4D-GeoVerify v2")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "nuscenes_cache"])
    parser.add_argument("--cache-dir", type=str, default="data/cache/nuscenes_mini")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default="outputs/ablation_results.json")
    args = parser.parse_args()

    cfg = GeoVerifyConfig.from_yaml(args.config)
    cfg.train.epochs = args.epochs
    cfg.train.batch_size = args.batch_size

    device = resolve_device(args.device)
    print(f"[ablation] Device: {device} | Dataset: {args.dataset} | Epochs: {args.epochs}")

    train_ds, val_ds, vis_dim = build_datasets(args.dataset, cfg, cache_dir=args.cache_dir)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_geoverify_batch,
    )
    shared_base = train_base_planner(train_loader, cfg, device, epochs=cfg.train.epochs)

    results = []
    for name, f_mode, v_mode in ABLATION_VARIANTS:
        print(f"\n=== Running: {name} ({f_mode} / {v_mode}) ===")
        v_cfg = copy.deepcopy(cfg)
        v_cfg.model.forecaster_mode = f_mode
        v_cfg.model.verifier_mode = v_mode
        metrics, history, _, _, _ = train_and_evaluate(
            v_cfg,
            train_ds,
            val_ds,
            vis_dim,
            device,
            shared_base_scorer=shared_base,
            verbose=True,
        )
        results.append(
            {
                "name": name,
                "forecaster_mode": f_mode,
                "verifier_mode": v_mode,
                "metrics": metrics,
                "history": history,
            }
        )

    table_md = format_markdown_table(results)
    print("\n" + table_md + "\n")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "results": results}, f, indent=2)
    print(f"[ablation] Saved JSON results to {out_path}")


if __name__ == "__main__":
    main()
