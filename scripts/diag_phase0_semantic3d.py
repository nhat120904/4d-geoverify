"""Phase 0 Go/No-Go Falsification Gate: Semantic-3D BEV vs Height-Bin BEV & Drive-JEPA Uncertainty on navhard."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.encoders.backbones import MapillarySemanticWrapper, MetricDepthWrapper
from geoverify4d.geometry.lifting import splat_semantic_multiview_to_bev
from geoverify4d.models.verifier import GeoEnergyVerifier4D, compute_semantic_bev_energies

SEM3D_CACHE_SCHEMA_VERSION = 1
TARGET_NAMES = ("NC<1", "DAC<1", "DDC<1", "LK<1", "NC|DAC", "AnyMult")


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC handling ties accurately via average ranks; NaN if single class."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks_sorted = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        i = j
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = ranks_sorted
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Precision-recall average precision (step function, descending score order)."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order].astype(np.float64)
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((precision * y_sorted).sum() / n_pos)


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute AUROC, 95% stratified-free bootstrap CI (skipping degenerate draws), and AP."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    val = compute_auroc(y, s)
    ap = compute_average_precision(y, s)
    n = len(y)
    n_pos = int(y.sum())
    if np.isnan(val) or n < 4:
        return {"auroc": None if np.isnan(val) else val, "ci95": None, "ap": None if np.isnan(ap) else ap, "n": n, "n_pos": n_pos}

    rng = np.random.default_rng(seed)
    boot_vals: List[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.all() or (~yb).all():
            continue
        boot_vals.append(compute_auroc(yb, s[idx]))

    ci = (
        [float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))]
        if len(boot_vals) >= 10
        else None
    )
    return {"auroc": float(val), "ci95": ci, "ap": None if np.isnan(ap) else float(ap), "n": n, "n_pos": n_pos}


def compute_oof_zscore_fusion(
    components: Sequence[np.ndarray],
    weights: Sequence[float],
    n_folds: int = 5,
) -> np.ndarray:
    """Combine multiple risk signals cleanly via 5-fold out-of-fold train z-scoring."""
    arrs = [np.asarray(c, dtype=np.float64) for c in components]
    n = len(arrs[0])
    out = np.zeros(n, dtype=np.float64)
    folds = min(max(2, n_folds), n) if n >= 2 else 1
    if folds < 2:
        for a, w in zip(arrs, weights):
            std = float(a.std())
            out += float(w) * (a - float(a.mean())) / (std if std > 1e-8 else 1.0)
        return out

    idx_all = np.arange(n)
    for f in range(folds):
        val_mask = (idx_all % folds) == f
        tr_mask = ~val_mask
        for a, w in zip(arrs, weights):
            mu = float(a[tr_mask].mean())
            sd = float(a[tr_mask].std())
            out[val_mask] += float(w) * (a[val_mask] - mu) / (sd if sd > 1e-8 else 1.0)
    return out


def evaluate_phase0_signals(
    signals_by_name: Dict[str, np.ndarray],
    targets_by_name: Dict[str, np.ndarray],
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Dict[str, Any]]:
    """Compute AUROC + 95% CI + AP for every (signal, failure target) pair."""
    out: Dict[str, Dict[str, Any]] = {}
    for s_idx, (sig_name, sig_arr) in enumerate(signals_by_name.items()):
        out[sig_name] = {}
        for t_idx, (tgt_name, tgt_arr) in enumerate(targets_by_name.items()):
            out[sig_name][tgt_name] = bootstrap_auroc_ci(
                tgt_arr, sig_arr, n_boot=n_boot, seed=seed + 31 * s_idx + t_idx
            )
    return out


def compute_phase0_verdict(stage2_metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Apply strict Stage-2 Go/No-Go falsification gate comparing Semantic-3D vs Old Height-Bin."""
    dac_cands = ("sem_e_offroad", "sem_e_road_deficit", "sem_e_dac_combo")
    cand_scores: Dict[str, float] = {}
    for name in dac_cands:
        v = stage2_metrics.get(name, {}).get("DAC<1", {}).get("auroc")
        if v is not None:
            cand_scores[name] = float(v)

    if not cand_scores:
        return {
            "verdict": "NO-GO",
            "reason": "Missing valid DAC<1 AUROC values on Stage-2",
            "best_sem_dac_signal": None,
            "best_sem_dac_auroc": None,
            "old_e_road_dac_auroc": None,
            "dac_auroc_gain": None,
            "sem_e_obs_nc_auroc": None,
        }

    best_name = max(cand_scores, key=lambda k: cand_scores[k])
    best_dac = float(cand_scores[best_name])
    old_road_dac = stage2_metrics.get("old_e_road", {}).get("DAC<1", {}).get("auroc")
    old_road_dac_f = float(old_road_dac) if old_road_dac is not None else 0.50
    sem_obs_nc = stage2_metrics.get("sem_e_obs", {}).get("NC<1", {}).get("auroc")
    sem_obs_nc_f = float(sem_obs_nc) if sem_obs_nc is not None else 0.0
    dac_gain = best_dac - old_road_dac_f

    if best_dac >= 0.72 and dac_gain >= 0.20 and sem_obs_nc_f >= 0.68:
        verdict = "GO"
        reason = "Semantic-3D cleanly unlocks DAC detection (>=0.72 AUROC, >=+0.20 vs old E_road) while preserving NC>=0.68."
    elif best_dac >= 0.65 and dac_gain >= 0.15:
        verdict = "BORDERLINE"
        reason = "Semantic-3D improves DAC noticeably (>=0.65, >=+0.15 vs old E_road) but misses strict GO threshold."
    else:
        verdict = "NO-GO"
        reason = "Semantic-3D failed to reach GO/BORDERLINE separation on 3DGS Stage-2 images."

    return {
        "verdict": verdict,
        "reason": reason,
        "best_sem_dac_signal": best_name,
        "best_sem_dac_auroc": best_dac,
        "old_e_road_dac_auroc": old_road_dac_f,
        "dac_auroc_gain": dac_gain,
        "sem_e_obs_nc_auroc": sem_obs_nc_f,
    }


def _fmt_cell(entry: Optional[Dict[str, Any]]) -> str:
    if not entry or entry.get("auroc") is None:
        return "—"
    v = entry["auroc"]
    ci = entry.get("ci95")
    if ci:
        return f"{v:.3f} [{ci[0]:.3f},{ci[1]:.3f}]"
    return f"{v:.3f}"


def format_phase0_markdown(report: Dict[str, Any]) -> str:
    gv = report["gate"]
    lines = [
        "# Phase 0 Go/No-Go Report: Semantic-3D BEV vs Height-Bin BEV & Drive-JEPA Uncertainty",
        "",
        f"- **Stage-2 tokens evaluated:** `{report['n_stage2']}` | **Stage-1 tokens evaluated:** `{report['n_stage1']}`",
        f"- **Verdict:** **`{gv['verdict']}`** — {gv['reason']}",
        f"- **Key Stage-2 Check:** `{gv['best_sem_dac_signal']}` DAC AUROC = `{gv['best_sem_dac_auroc']:.3f}` vs old `E_road` = `{gv['old_e_road_dac_auroc']:.3f}` (`{gv['dac_auroc_gain']:+.3f}`); `sem_e_obs` NC AUROC = `{gv['sem_e_obs_nc_auroc']:.3f}`",
        "",
    ]

    for split_key, title in (("stage2", "Stage-2 (OOD 3DGS Pose Shifts)"), ("stage1", "Stage-1 (Real Camera Frames)")):
        if split_key not in report or not report[split_key]:
            continue
        metrics = report[split_key]
        lines.append(f"## {title}")
        lines.append("")
        hdr = "| Signal | " + " | ".join(TARGET_NAMES) + " |"
        sep = "|---|" + "|".join(["---:"] * len(TARGET_NAMES)) + "|"
        lines.extend([hdr, sep])
        for sig_name, tgt_map in metrics.items():
            row = f"| `{sig_name}` | " + " | ".join(_fmt_cell(tgt_map.get(t)) for t in TARGET_NAMES) + " |"
            lines.append(row)
        lines.append("")
    return "\n".join(lines) + "\n"


def _remap_dataset_path(orig_path: str, dataset_root: Optional[Path]) -> Path:
    p = Path(orig_path)
    if p.is_file() or dataset_root is None:
        return p
    marker = "/content/navsim_workspace/dataset/"
    if marker in orig_path:
        rel = orig_path.split(marker, 1)[1]
        cand = dataset_root / rel
        if cand.is_file():
            return cand
        # Some navhard Stage-1 restores place files directly under sensor_blobs/test without extra prefix
        if rel.startswith("sensor_blobs/test/") and (dataset_root / rel).is_file():
            return dataset_root / rel
        return cand
    return p


def _load_old_bev_lookup(bev_dir: Path) -> Dict[str, torch.Tensor]:
    shards = sorted(bev_dir.glob("shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.pt found in {bev_dir}")
    lookup: Dict[str, torch.Tensor] = {}
    for sp in shards:
        pl = torch.load(sp, map_location="cpu", weights_only=False)
        bu = pl.get("bev_single_calib_u8", pl.get("bev_t0_u8"))
        for i, k in enumerate(pl["keys"]):
            lookup[str(k[1])] = bu[i]
    return lookup


def _load_csv_by_stage(csv_path: Path) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    s1: Dict[str, dict] = {}
    s2: Dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tok = str(row.get("token", ""))
            if not tok or "extended_pdm_score" in tok:
                continue
            if row.get("no_at_fault_collisions_stage_one", "") != "":
                s1[tok] = row
            if row.get("no_at_fault_collisions_stage_two", "") != "":
                s2[tok] = row
    return s1, s2


def _extract_failure_targets(rows: Sequence[dict], suf: str) -> Dict[str, np.ndarray]:
    nc = np.array([float(r["no_at_fault_collisions" + suf]) < 1.0 for r in rows], dtype=bool)
    dac = np.array([float(r["drivable_area_compliance" + suf]) < 1.0 for r in rows], dtype=bool)
    ddc = np.array([float(r["driving_direction_compliance" + suf]) < 1.0 for r in rows], dtype=bool)
    lk = np.array([float(r["lane_keeping" + suf]) < 1.0 for r in rows], dtype=bool)
    return {
        "NC<1": nc,
        "DAC<1": dac,
        "DDC<1": ddc,
        "LK<1": lk,
        "NC|DAC": nc | dac,
        "AnyMult": nc | dac | ddc | np.array([float(r["traffic_light_compliance" + suf]) < 1.0 for r in rows], dtype=bool),
    }


def _open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def _save_sem_cache(cache_path: Path, bev_u8: Dict[str, torch.Tensor], scales: Dict[str, list[float]]) -> None:
    tmp_p = cache_path.with_suffix(".pt.tmp")
    torch.save(
        {"schema_version": SEM3D_CACHE_SCHEMA_VERSION, "bev_u8": bev_u8, "scales": scales},
        tmp_p,
    )
    os.replace(tmp_p, cache_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 Go/No-Go diagnostic: Semantic-3D vs Height-Bin BEV on navhard")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--proposals-pkl", type=str, required=True)
    parser.add_argument("--score-csv", type=str, required=True)
    parser.add_argument("--old-bev-cache-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--dataset-root", type=str, default="/content/navsim_workspace/dataset")
    parser.add_argument("--n-stage2", type=int, default=400)
    parser.add_argument("--n-stage1", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--flush-every", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GeoVerifyConfig.from_yaml(args.config)
    dataset_root = Path(args.dataset_root) if args.dataset_root else None

    print("[phase0] Loading manifest, proposals, scores CSV, and old BEV cache ...", flush=True)
    manifest: List[dict] = torch.load(args.manifest, map_location="cpu", weights_only=False)
    props_raw = pickle.loads(Path(args.proposals_pkl).read_bytes())
    csv_s1, csv_s2 = _load_csv_by_stage(Path(args.score_csv))
    old_bev_lookup = _load_old_bev_lookup(Path(args.old_bev_cache_dir))

    manifest_s1 = {
        str(it["token"]): it
        for it in manifest
        if it.get("stage") == "first_stage"
        and str(it["token"]) in csv_s1
        and str(it["token"]) in props_raw.get("first_stage", {})
        and str(it["token"]) in old_bev_lookup
    }
    manifest_s2 = {
        str(it["token"]): it
        for it in manifest
        if it.get("stage") == "second_stage"
        and str(it["token"]) in csv_s2
        and str(it["token"]) in props_raw.get("second_stage", {})
        and str(it["token"]) in old_bev_lookup
    }

    rng = np.random.default_rng(args.seed)
    s2_keys = sorted(manifest_s2.keys())
    s1_keys = sorted(manifest_s1.keys())
    sel_s2 = sorted(rng.choice(s2_keys, size=min(args.n_stage2, len(s2_keys)), replace=False).tolist())
    sel_s1 = sorted(rng.choice(s1_keys, size=min(args.n_stage1, len(s1_keys)), replace=False).tolist())
    sampled_items: List[Tuple[str, dict]] = [("second_stage", manifest_s2[t]) for t in sel_s2] + [
        ("first_stage", manifest_s1[t]) for t in sel_s1
    ]
    print(f"[phase0] Sampled tokens: stage2={len(sel_s2)}, stage1={len(sel_s1)}", flush=True)

    # Load or initialize resume-safe Semantic-3D BEV cache
    sem_cache_p = out_dir / "sem3d_bev_cache.pt"
    sem_bev_u8: Dict[str, torch.Tensor] = {}
    sem_scales: Dict[str, list[float]] = {}
    if sem_cache_p.is_file():
        cached = torch.load(sem_cache_p, map_location="cpu", weights_only=False)
        if int(cached.get("schema_version", -1)) == SEM3D_CACHE_SCHEMA_VERSION:
            sem_bev_u8 = dict(cached.get("bev_u8", {}))
            sem_scales = dict(cached.get("scales", {}))
            print(f"[phase0] Loaded {len(sem_bev_u8)} cached Semantic-3D BEVs -> {sem_cache_p}", flush=True)

    todo = [(st, it) for st, it in sampled_items if str(it["token"]) not in sem_bev_u8]
    if todo:
        # Validate image files exist upfront before downloading/running heavy models
        resolved_imgs: List[Tuple[str, dict, List[Path]]] = []
        missing_paths: List[str] = []
        for st, it in todo:
            cam_paths = []
            for cam_key in ("cam_l0", "cam_f0", "cam_r0"):
                p = _remap_dataset_path(str(it["cam_paths"][cam_key][-1]), dataset_root)
                if not p.is_file():
                    missing_paths.append(str(p))
                cam_paths.append(p)
            resolved_imgs.append((st, it, cam_paths))
        if missing_paths:
            sample_miss = "\n  ".join(missing_paths[:5])
            raise FileNotFoundError(
                f"Missing {len(missing_paths)} camera image(s) needed for Phase 0 Semantic-3D:\n  {sample_miss}\n"
                "Restore navsim_v2.2_navhard_two_stage_curr_sensors.tar.gz and navhard_stage1_front_cameras.tar.gz first."
            )

        depth_model = MetricDepthWrapper(model_id=cfg.encoder.depth_model_id, device=args.device)
        sem_model = MapillarySemanticWrapper(model_id=cfg.encoder.semantic_model_id, device=args.device)

        batch_tok = max(1, min(4, args.flush_every))
        processed_since_flush = 0
        for b0 in tqdm(range(0, len(resolved_imgs), batch_tok), desc="Phase 0 Sem-3D Lift"):
            chunk = resolved_imgs[b0 : b0 + batch_tok]
            imgs_flat: List[Image.Image] = []
            for _, _, cpaths in chunk:
                for p in cpaths:
                    imgs_flat.append(_open_rgb(p))

            depths_flat = depth_model.estimate_depths(imgs_flat, batch_size=len(imgs_flat))
            sems_flat = sem_model.segment_groups(imgs_flat, batch_size=min(4, len(imgs_flat)))

            for idx, (_, it, _) in enumerate(chunk):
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
                sem_bev_u8[tok] = (torch.from_numpy(sem_bev).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
                sem_scales[tok] = sc
                processed_since_flush += 1

            if processed_since_flush >= args.flush_every:
                _save_sem_cache(sem_cache_p, sem_bev_u8, sem_scales)
                processed_since_flush = 0

        _save_sem_cache(sem_cache_p, sem_bev_u8, sem_scales)
        print(f"[phase0] Saved {len(sem_bev_u8)} Semantic-3D BEVs -> {sem_cache_p}", flush=True)

    # Evaluate old Height-Bin BEV, Drive-JEPA uncertainty, and Semantic-3D signals identically
    ver = GeoEnergyVerifier4D(cfg.bev, cfg.model, horizon=cfg.encoder.future_horizon)
    ver.eval()
    eval_results: Dict[str, Dict[str, Any]] = {}

    for st_name, suf, toks, csv_map in (
        ("stage2", "_stage_two", sel_s2, csv_s2),
        ("stage1", "_stage_one", sel_s1, csv_s1),
    ):
        if not toks:
            continue
        pdict = props_raw["second_stage" if st_name == "stage2" else "first_stage"]
        rows = [csv_map[t] for t in toks]
        targets = _extract_failure_targets(rows, suf)

        # Base trajectories & Drive-JEPA internal uncertainties
        base_trajs_list = []
        dj_low_max = np.zeros(len(toks), dtype=np.float64)
        dj_top5_disp = np.zeros(len(toks), dtype=np.float64)
        for i, t in enumerate(toks):
            sc = np.asarray(pdict[t]["pdm_score"], dtype=np.float64)
            pr = np.asarray(pdict[t]["proposals"], dtype=np.float32)
            idx_sort = np.argsort(sc)[::-1]
            base_trajs_list.append(pr[idx_sort[0]])
            dj_low_max[i] = 1.0 - float(sc[idx_sort[0]])
            top5 = pr[idx_sort[:5], -1, :2]
            dj_top5_disp[i] = float(np.mean(np.linalg.norm(top5 - top5[0], axis=-1)))

        base_trajs = torch.from_numpy(np.stack(base_trajs_list, axis=0)).unsqueeze(1)  # (N, 1, 8, 3)
        old_bevs = (
            torch.stack([old_bev_lookup[t].to(torch.float32) / 255.0 for t in toks], dim=0)
            .unsqueeze(1)
            .expand(-1, cfg.encoder.future_horizon, 2, cfg.bev.nx, cfg.bev.ny)
        )
        sem_bevs = torch.stack([sem_bev_u8[t].to(torch.float32) / 255.0 for t in toks], dim=0)

        with torch.inference_mode():
            old_e_obs, old_e_road = ver.compute_4d_physics_energy(base_trajs, old_bevs)
            sem_out = compute_semantic_bev_energies(base_trajs, sem_bevs, cfg.bev, dt=0.5)

        old_obs_np = old_e_obs[:, 0].numpy().astype(np.float64)
        old_road_np = old_e_road[:, 0].numpy().astype(np.float64)
        sem_off_np = sem_out["e_sem_offroad"][:, 0].numpy().astype(np.float64)
        sem_def_np = sem_out["e_sem_road_deficit"][:, 0].numpy().astype(np.float64)
        sem_lane_np = sem_out["e_sem_lane"][:, 0].numpy().astype(np.float64)
        sem_obs_np = sem_out["e_sem_obs"][:, 0].numpy().astype(np.float64)
        sem_dac_combo = sem_off_np + sem_def_np

        signals = {
            "old_e_obs": old_obs_np,
            "old_e_road": old_road_np,
            "dj_low_max_score": dj_low_max,
            "dj_top5_disp": dj_top5_disp,
            "sem_e_offroad": sem_off_np,
            "sem_e_road_deficit": sem_def_np,
            "sem_e_dac_combo": sem_dac_combo,
            "sem_e_lane": sem_lane_np,
            "sem_e_obs": sem_obs_np,
            "fusion_dac": compute_oof_zscore_fusion([dj_low_max, sem_dac_combo], [0.5, 0.5]),
            "fusion_nc_dac": compute_oof_zscore_fusion([dj_low_max, sem_dac_combo, sem_obs_np], [0.4, 0.35, 0.25]),
        }
        eval_results[st_name] = evaluate_phase0_signals(signals, targets, n_boot=args.n_boot, seed=args.seed)

    gate = compute_phase0_verdict(eval_results.get("stage2", {}))
    report = {
        "n_stage2": len(sel_s2),
        "n_stage1": len(sel_s1),
        "seed": int(args.seed),
        "gate": gate,
        "stage2": eval_results.get("stage2", {}),
        "stage1": eval_results.get("stage1", {}),
    }

    (out_dir / "phase0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = format_phase0_markdown(report)
    (out_dir / "phase0_report.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
