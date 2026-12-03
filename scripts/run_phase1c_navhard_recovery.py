"""Phase 1C: Full-scale & 500-token navhard recovery benchmark comparing Drive-JEPA, TOAD (DrivoR CEM), Unconditional Sem3D, and Ours (TOAD -> Cross-Log OOF CRC -> Trust-Modulated Sem3D CEM)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from tqdm import tqdm

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.models.conformal_gate import ConformalGateConfig, SplitConformalGate
from geoverify4d.models.drivor_bridge import (
    DrivoRCEMConfig,
    build_drivor_features_from_manifest_item,
    build_stage2_cam_b0_map,
    extract_log_name_from_item,
    load_portable_drivor,
    make_factorized_drivor_score_fns,
    run_drivor_cem_variants,
)
from geoverify4d.models.recovery_cem import RecoveryCEMConfig, TrustModulatedCEMRecovery
from geoverify4d.models.verifier import compute_semantic_bev_energies
from scripts.build_navhard_sem3d_cache import load_sem3d_cache_lookup

DRIVOR_CKPT_SCHEMA_VERSION = 2


def _load_stage_csv(csv_path: Path) -> Dict[str, Tuple[str, dict]]:
    out: Dict[str, Tuple[str, dict]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tok = str(r.get("token", ""))
            if not tok or "extended_pdm_score" in tok:
                continue
            if r.get("no_at_fault_collisions_stage_two", "") != "":
                out[tok] = ("second_stage", r)
            elif r.get("no_at_fault_collisions_stage_one", "") != "":
                out[tok] = ("first_stage", r)
    return out


def compute_cross_log_oof_gates(
    u_plan: np.ndarray,
    e_offroad: np.ndarray,
    e_obs: np.ndarray,
    safe_loss: np.ndarray,
    log_names: Sequence[str],
    alphas: Sequence[float],
    n_folds: int = 5,
    use_uncertainty_modulation: bool = True,
) -> Tuple[Dict[float, np.ndarray], Dict[str, Any]]:
    """Run strict cross-log out-of-fold Split Conformal Risk Control (zero same-log leakage)."""
    logs_arr = np.asarray(list(log_names), dtype=object)
    uniq_logs = sorted(set(logs_arr.tolist()))
    k_folds = min(max(2, int(n_folds)), len(uniq_logs)) if len(uniq_logs) >= 2 else 1
    log_to_fold = {lg: (i % k_folds) for i, lg in enumerate(uniq_logs)}
    fold_ids = np.array([log_to_fold[lg] for lg in logs_arr], dtype=np.int64)

    n = len(u_plan)
    masks_by_alpha: Dict[float, np.ndarray] = {}
    stats_by_alpha: Dict[str, Any] = {}

    for alpha in alphas:
        a = float(alpha)
        gate_mask = np.zeros(n, dtype=bool)
        fold_logs: List[Dict[str, Any]] = []
        for f in range(k_folds):
            val_m = (fold_ids == f) if k_folds >= 2 else np.ones(n, dtype=bool)
            cal_m = (~val_m) if k_folds >= 2 else np.ones(n, dtype=bool)
            cal_uniq_logs = len(set(logs_arr[cal_m].tolist()))
            # Use log-clustered CRC whenever calibration has enough logs for B/(G+1) <= alpha
            use_log_unit = (1.0 / float(cal_uniq_logs + 1)) <= a + 1e-12

            gate = SplitConformalGate(
                ConformalGateConfig(alpha=a, use_uncertainty_modulation=use_uncertainty_modulation)
            )
            gate.fit_normalizer(u_plan[cal_m], e_offroad[cal_m], e_obs[cal_m])
            r_cal = gate.compute_risk_scores(u_plan[cal_m], e_offroad[cal_m], e_obs[cal_m])
            cal_res = gate.calibrate(
                r_cal,
                safe_loss[cal_m],
                alpha=a,
                log_ids=logs_arr[cal_m] if use_log_unit else None,
            )
            r_val = gate.compute_risk_scores(u_plan[val_m], e_offroad[val_m], e_obs[val_m])
            gate_mask[val_m] = gate.should_intervene(r_val)
            fold_logs.append(
                {
                    "fold": f,
                    "unit": cal_res.unit,
                    "n_cal_units": cal_res.n_cal,
                    "n_cal_logs": cal_uniq_logs,
                    "lambda_hat": None if np.isinf(cal_res.lambda_hat) else round(float(cal_res.lambda_hat), 4),
                    "cal_emp_risk": round(float(cal_res.empirical_risk), 4),
                    "cal_trig_rate": round(float(cal_res.trigger_rate), 4),
                }
            )
        masks_by_alpha[a] = gate_mask
        stats_by_alpha[f"{a:.2f}"] = {
            "alpha": a,
            "n_unique_logs": len(uniq_logs),
            "n_folds": k_folds,
            "overall_trigger_rate": round(float(gate_mask.mean()), 4),
            "folds": fold_logs,
        }
    return masks_by_alpha, stats_by_alpha


def _alpha_tag(alpha: float) -> str:
    return f"a{int(round(float(alpha) * 100)):02d}"


def _save_poses_pickle(
    out_path: Path,
    tokens: Sequence[str],
    stages: Sequence[str],
    trajs_np: np.ndarray,
) -> None:
    payload: Dict[str, Dict[str, np.ndarray]] = {"first_stage": {}, "second_stage": {}}
    for i, (tok, st) in enumerate(zip(tokens, stages)):
        payload[st][str(tok)] = np.asarray(trajs_np[i], dtype=np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".pkl.tmp")
    with open(tmp_p, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    os.replace(tmp_p, out_path)


def _save_drivor_ckpt_atomic(ckpt_path: Path, done_map: Dict[str, Dict[str, Any]]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"schema_version": DRIVOR_CKPT_SCHEMA_VERSION, "records": done_map}, tmp_p)
    os.replace(tmp_p, ckpt_path)


def _compute_batch_sem_energies(
    trajs_np: np.ndarray,
    bevs_u8_t: torch.Tensor,
    cfg: GeoVerifyConfig,
    dev: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    e_off_parts, e_obs_parts = [], []
    with torch.inference_mode():
        for b0 in range(0, len(trajs_np), batch_size):
            tr_b = torch.from_numpy(trajs_np[b0 : b0 + batch_size]).to(device=dev, dtype=torch.float32)
            bv_b = bevs_u8_t[b0 : b0 + batch_size].to(device=dev, dtype=torch.float32) / 255.0
            sem = compute_semantic_bev_energies(tr_b.unsqueeze(1), bv_b, cfg.bev, dt=0.5)
            e_off_parts.append(sem["e_sem_offroad"][:, 0].cpu().numpy())
            e_obs_parts.append(sem["e_sem_obs"][:, 0].cpu().numpy())
    return (
        np.concatenate(e_off_parts, axis=0).astype(np.float64),
        np.concatenate(e_obs_parts, axis=0).astype(np.float64),
    )


def _summarize_variant(
    name: str,
    trajs_np: np.ndarray,
    ref_np: np.ndarray,
    bevs_u8_t: torch.Tensor,
    cfg: GeoVerifyConfig,
    stages_arr: np.ndarray,
    dac_fail: np.ndarray,
    nc_fail: np.ndarray,
    safe_arr: np.ndarray,
    dev: torch.device,
) -> Dict[str, Any]:
    changed = np.linalg.norm(trajs_np[:, :, :2] - ref_np[:, :, :2], axis=-1).mean(axis=-1) > 1e-4
    mean_disp_changed = (
        float(np.linalg.norm(trajs_np[changed, :, :2] - ref_np[changed, :, :2], axis=-1).mean())
        if changed.any()
        else 0.0
    )
    fin_off, fin_obs = _compute_batch_sem_energies(trajs_np, bevs_u8_t, cfg, dev)

    s1_clean = (stages_arr == "first_stage") & safe_arr
    s2_all = stages_arr == "second_stage"
    s2_dac = s2_all & dac_fail
    s2_nc = s2_all & nc_fail
    return {
        "variant": name,
        "changed_rate_all": float(changed.mean()),
        "mean_disp_m_when_changed": round(mean_disp_changed, 3),
        "s1_clean_trig_rate": float(changed[s1_clean].mean()) if s1_clean.any() else 0.0,
        "safe_false_trig_rate": float(changed[safe_arr].mean()) if safe_arr.any() else 0.0,
        "s2_dac_trig_rate": float(changed[s2_dac].mean()) if s2_dac.any() else 0.0,
        "s2_nc_trig_rate": float(changed[s2_nc].mean()) if s2_nc.any() else 0.0,
        "mean_e_offroad_on_s2_dac_fail": float(fin_off[s2_dac].mean()) if s2_dac.any() else 0.0,
        "pct_s2_dac_lt_005": float((fin_off[s2_dac] < 0.05).mean()) if s2_dac.any() else 0.0,
        "mean_e_obs_on_s2_nc_fail": float(fin_obs[s2_nc].mean()) if s2_nc.any() else 0.0,
        "pct_s2_nc_lt_005": float((fin_obs[s2_nc] < 0.05).mean()) if s2_nc.any() else 0.0,
    }


def format_phase1c_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Phase 1C Report: Drive-JEPA + TOAD (DrivoR CEM) + Conformal-Gated Semantic-3D Recovery",
        "",
        f"- **Tokens evaluated:** `{report['n_tokens']}` (`Stage-2={report['n_stage2']}`, `Stage-1={report['n_stage1']}`, `unique_logs={report['n_unique_logs']}`)",
        f"- **DrivoR enabled:** `{report['drivor_enabled']}` | **Real CAM_B0 coverage:** `{report['real_cam_b0_count']}/{report['n_tokens']}` | **DrivoR avg ms/tok:** `{report.get('drivor_ms_per_token', 'N/A')}`",
        "",
        "| Variant | S1-Clean Trig% | Safe False-Trig% | S2-DAC Trig% | Mean Disp (m) | E_offroad (DAC=0) | S2-DAC<0.05% | E_obs (NC<1) | S2-NC<0.05% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report["variants"].values():
        lines.append(
            f"| `{m['variant']}` | "
            f"{m['s1_clean_trig_rate']*100:.1f}% | "
            f"{m['safe_false_trig_rate']*100:.1f}% | "
            f"{m['s2_dac_trig_rate']*100:.1f}% | "
            f"{m['mean_disp_m_when_changed']:.2f} | "
            f"{m['mean_e_offroad_on_s2_dac_fail']:.3f} | "
            f"{m['pct_s2_dac_lt_005']*100:.1f}% | "
            f"{m['mean_e_obs_on_s2_nc_fail']:.3f} | "
            f"{m['pct_s2_nc_lt_005']*100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1C navhard recovery pipeline with real DrivoR/TOAD & Cross-Log CRC")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--proposals-pkl", type=str, required=True)
    parser.add_argument("--score-csv", type=str, required=True)
    parser.add_argument("--sem3d-cache", type=str, required=True, help="Single .pt file or sharded dir of Semantic-3D BEVs")
    parser.add_argument("--dataset-root", type=str, default="/content/navsim_workspace/dataset")
    parser.add_argument("--scene-pickles-dir", type=str, default=None)
    parser.add_argument("--toad-root", type=str, default="/content/navsim_workspace/TOAD")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/drivor")
    parser.add_argument("--output-dir", type=str, default="outputs/phase1c_navhard")
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.08, 0.12, 0.15])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--drivor-batch-size", type=int, default=4, help="GPU batch size for DrivoR + CEM (auto 1 on CPU)")
    parser.add_argument("--checkpoint-every", type=int, default=160)
    parser.add_argument(
        "--reuse-toad-ckpt",
        type=str,
        default=None,
        help="Reuse precomputed toad_drivor from phase1c_drivor_ckpt_v2.pt and run v3 factorized recovery ONLY on CRC-triggered tokens (~6x faster)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-drivor", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--save-subset-json", action="store_true")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GeoVerifyConfig.from_yaml(args.config)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    dataset_root = Path(args.dataset_root) if args.dataset_root else None

    print("[phase1c] Loading manifest, proposals, scores CSV, and Semantic-3D BEV cache ...", flush=True)
    manifest_raw: List[dict] = torch.load(args.manifest, map_location="cpu", weights_only=False)
    manifest_by_tok = {str(it["token"]): it for it in manifest_raw}
    props_raw = pickle.loads(Path(args.proposals_pkl).read_bytes())
    csv_map = _load_stage_csv(Path(args.score_csv))
    bev_lookup = load_sem3d_cache_lookup(Path(args.sem3d_cache))

    tokens: List[str] = []
    stages: List[str] = []
    log_names: List[str] = []
    items: List[dict] = []
    prop_list: List[np.ndarray] = []
    score_list: List[np.ndarray] = []
    bev_u8_list: List[torch.Tensor] = []
    y_dac_fail: List[bool] = []
    y_nc_fail: List[bool] = []
    y_safe: List[bool] = []

    for tok in sorted(bev_lookup.keys()):
        if tok not in manifest_by_tok or tok not in csv_map:
            continue
        st, row = csv_map[tok]
        p_entry = props_raw.get(st, {}).get(tok)
        if p_entry is None:
            continue
        it = manifest_by_tok[tok]
        tokens.append(tok)
        stages.append(st)
        log_names.append(extract_log_name_from_item(it))
        items.append(it)
        prop_list.append(np.asarray(p_entry["proposals"], dtype=np.float32))
        score_list.append(np.asarray(p_entry["pdm_score"], dtype=np.float32))
        bev_u8_list.append(bev_lookup[tok])
        if st == "second_stage":
            nc_ok = float(row["no_at_fault_collisions_stage_two"]) >= 1.0 - 1e-6
            dac_ok = float(row["drivable_area_compliance_stage_two"]) >= 1.0 - 1e-6
        else:
            nc_ok = float(row["no_at_fault_collisions_stage_one"]) >= 1.0 - 1e-6
            dac_ok = float(row["drivable_area_compliance_stage_one"]) >= 1.0 - 1e-6
        y_dac_fail.append(not dac_ok)
        y_nc_fail.append(not nc_ok)
        y_safe.append(nc_ok and dac_ok)

    n = len(tokens)
    if n == 0:
        raise RuntimeError("No overlapping tokens across manifest, proposals, CSV, and Semantic-3D cache.")

    proposals_np = np.stack(prop_list, axis=0)  # (N, 32, 8, 3)
    pscores_np = np.stack(score_list, axis=0)  # (N, 32)
    bevs_u8_t = torch.stack(bev_u8_list, dim=0)  # (N, 5, Nx, Ny) on CPU
    base_idx = pscores_np.argmax(axis=-1)
    base_np = proposals_np[np.arange(n), base_idx].copy()  # (N, 8, 3)

    stages_arr = np.asarray(stages, dtype=object)
    dac_fail = np.asarray(y_dac_fail, dtype=bool)
    nc_fail = np.asarray(y_nc_fail, dtype=bool)
    safe_arr = np.asarray(y_safe, dtype=bool)

    e_off_base, e_obs_base = _compute_batch_sem_energies(base_np, bevs_u8_t, cfg, dev)
    u_plan_np = (1.0 - pscores_np[np.arange(n), base_idx]).astype(np.float64)

    alphas = sorted(set(float(a) for a in args.alphas))
    base_masks_by_alpha, base_crc_stats = compute_cross_log_oof_gates(
        u_plan=u_plan_np,
        e_offroad=e_off_base,
        e_obs=e_obs_base,
        safe_loss=safe_arr.astype(np.float64),
        log_names=log_names,
        alphas=alphas,
        n_folds=args.n_folds,
        use_uncertainty_modulation=True,
    )
    union_base_gate = np.zeros(n, dtype=bool)
    for m in base_masks_by_alpha.values():
        union_base_gate |= m

    print(
        f"[phase1c] Ready: n={n} (S2={(stages_arr=='second_stage').sum()}, S1={(stages_arr=='first_stage').sum()}, "
        f"logs={len(set(log_names))}) | base_union_triggered={int(union_base_gate.sum())}/{n}",
        flush=True,
    )

    variant_trajs: Dict[str, np.ndarray] = {"drivejepa_base": base_np}
    variant_ref: Dict[str, np.ndarray] = {"drivejepa_base": base_np}

    # 1. Lightweight Semantic-3D-Only Trust-Modulated CEM (no DrivoR backbone needed)
    poly_cem = TrustModulatedCEMRecovery(RecoveryCEMConfig())
    poly_cand = base_np.copy()
    trig_indices = np.nonzero(union_base_gate)[0]
    if trig_indices.size > 0:
        with torch.inference_mode():
            for b0 in range(0, trig_indices.size, 128):
                idxs = trig_indices[b0 : b0 + 128]
                p_b = torch.from_numpy(proposals_np[idxs]).to(device=dev, dtype=torch.float32)
                s_b = torch.from_numpy(pscores_np[idxs]).to(device=dev, dtype=torch.float32)
                bv_b = bevs_u8_t[idxs].to(device=dev, dtype=torch.float32) / 255.0
                u_b = torch.from_numpy(u_plan_np[idxs]).to(device=dev, dtype=torch.float32)
                res_p = poly_cem.optimize(
                    proposals=p_b,
                    proposal_scores=s_b,
                    sem_bev=bv_b,
                    bev_cfg=cfg.bev,
                    u_plan=u_b,
                    gate_mask=torch.ones(len(idxs), device=dev, dtype=torch.bool),
                    ablation_mode="ours",
                    seed=args.seed,
                )
                poly_cand[idxs] = res_p["trajectory"].detach().cpu().numpy().astype(np.float32)
    for a in alphas:
        gm = base_masks_by_alpha[a]
        vn = f"ours_sem3d_only_{_alpha_tag(a)}"
        variant_trajs[vn] = np.where(gm[:, None, None], poly_cand, base_np)
        variant_ref[vn] = base_np

    # 2. Real DrivoR + TOAD kinematic-bicycle CEM (with bf16 autocast, async image prefetch, and TOAD -> CRC -> Ours)
    drivor_enabled = not args.skip_drivor
    real_cam_b0_count = 0
    drivor_ms_per_token: Optional[float] = None
    toad_crc_stats: Optional[Dict[str, Any]] = None

    if drivor_enabled:
        cam_b0_map: Dict[str, str] = {}
        b0_cache_json = out_dir / "stage2_cam_b0_map.json"
        if args.scene_pickles_dir:
            blobs_dir = (dataset_root / "navhard_two_stage" / "sensor_blobs") if dataset_root else None
            cam_b0_map = build_stage2_cam_b0_map(Path(args.scene_pickles_dir), blobs_dir, cache_json=b0_cache_json)
        elif b0_cache_json.is_file():
            cam_b0_map = json.loads(b0_cache_json.read_text(encoding="utf-8"))
        print(f"[phase1c] Stage-2 CAM_B0 index size: {len(cam_b0_map)}", flush=True)

        drivor_model, dcs, cem_utils, drivor_cfg = load_portable_drivor(
            toad_root=Path(args.toad_root),
            ckpt_dir=Path(args.ckpt_dir),
            device=str(dev),
        )
        img_size = (int(drivor_cfg["image_size"][0]), int(drivor_cfg["image_size"][1]))
        dr_cfg = DrivoRCEMConfig(use_bf16=not args.no_bf16)
        use_amp = (dev.type == "cuda") and dr_cfg.use_bf16 and torch.cuda.is_bf16_supported()
        dr_bs = max(1, int(args.drivor_batch_size)) if dev.type == "cuda" else 1

        def _load_one_cpu(idx: int) -> Tuple[int, torch.Tensor, torch.Tensor, bool]:
            feat, used_b0 = build_drivor_features_from_manifest_item(
                item=items[idx],
                dataset_root=dataset_root,
                cam_b0_map=cam_b0_map,
                image_size=img_size,
                device=None,
                dt=dr_cfg.dt,
            )
            return idx, feat["drivor_image"], feat["drivor_ego_status"], used_b0

        if args.reuse_toad_ckpt and Path(args.reuse_toad_ckpt).is_file():
            # Fast v3 triggered-only mode: reuse TOAD trajectories, compute Cross-Log OOF CRC masks,
            # and run factorized comfort-feasible progress-preserving recovery ONLY on union-triggered tokens!
            v2_raw = torch.load(args.reuse_toad_ckpt, map_location="cpu", weights_only=False)
            v2_recs = v2_raw.get("records", v2_raw)
            missing_v2 = [t for t in tokens if t not in v2_recs]
            if missing_v2:
                raise RuntimeError(f"--reuse-toad-ckpt missing {len(missing_v2)} tokens (e.g. {missing_v2[0]})")

            toad_arr = np.stack([v2_recs[t]["toad_drivor"] for t in tokens], axis=0).astype(np.float32)
            uncond_arr = np.stack([v2_recs[t]["uncond_sem3d_drivor"] for t in tokens], axis=0).astype(np.float32)
            real_cam_b0_count = sum(1 for t in tokens if v2_recs[t].get("used_real_cam_b0", False))

            e_off_toad, e_obs_toad = _compute_batch_sem_energies(toad_arr, bevs_u8_t, cfg, dev)
            toad_masks_by_alpha, toad_crc_stats = compute_cross_log_oof_gates(
                u_plan=u_plan_np,
                e_offroad=e_off_toad,
                e_obs=e_obs_toad,
                safe_loss=safe_arr.astype(np.float64),
                log_names=log_names,
                alphas=alphas,
                n_folds=args.n_folds,
                use_uncertainty_modulation=True,
            )
            union_toad_gate = np.zeros(n, dtype=bool)
            for m in toad_masks_by_alpha.values():
                union_toad_gate |= m
            trig_target_indices = np.nonzero(union_toad_gate)[0].tolist()

            v3_ckpt_p = out_dir / "phase1c_ours_v3_ckpt.pt"
            v3_done: Dict[str, np.ndarray] = {}
            if args.resume and v3_ckpt_p.is_file():
                loaded_v3 = torch.load(v3_ckpt_p, map_location="cpu", weights_only=False)
                if isinstance(loaded_v3, dict) and int(loaded_v3.get("schema_version", -1)) == 3:
                    v3_done = dict(loaded_v3.get("records", {}))
                    print(f"[phase1c-v3] Resumed {len(v3_done)}/{len(trig_target_indices)} triggered tokens from {v3_ckpt_p}", flush=True)

            pending_indices = [i for i in trig_target_indices if tokens[i] not in v3_done]
            batches = [pending_indices[k : k + dr_bs] for k in range(0, len(pending_indices), dr_bs)]
            print(
                f"[phase1c-v3] Reused {n} TOAD trajectories -> running factorized HC+EP-safe recovery ONLY on "
                f"{len(pending_indices)}/{len(trig_target_indices)} CRC-triggered tokens (bs={dr_bs}, bf16={use_amp})",
                flush=True,
            )

            t_dr_start = time.perf_counter()
            n_computed_now = 0
            next_ckpt_at = max(1, int(args.checkpoint_every))
            if batches:
                with ThreadPoolExecutor(max_workers=min(4, dr_bs)) as io_pool:
                    pbar = tqdm(total=len(pending_indices), desc="Phase 1C v3 Triggered-Only Recovery")
                    next_futs = [io_pool.submit(_load_one_cpu, idx) for idx in batches[0]]
                    for b_pos in range(len(batches)):
                        loaded = [f.result() for f in next_futs]
                        if b_pos + 1 < len(batches):
                            next_futs = [io_pool.submit(_load_one_cpu, idx) for idx in batches[b_pos + 1]]

                        b_idxs = [x[0] for x in loaded]
                        img_cpu = torch.cat([x[1] for x in loaded], dim=0)
                        ego_cpu = torch.cat([x[2] for x in loaded], dim=0)
                        del loaded

                        features = {
                            "drivor_image": img_cpu.to(device=dev, non_blocking=True),
                            "drivor_ego_status": ego_cpu.to(device=dev, non_blocking=True),
                        }
                        del img_cpu, ego_cpu

                        p_t = torch.from_numpy(proposals_np[b_idxs]).to(device=dev, dtype=torch.float32)
                        b_t = torch.from_numpy(base_np[b_idxs]).to(device=dev, dtype=torch.float32)
                        toad_t = torch.from_numpy(toad_arr[b_idxs]).to(device=dev, dtype=torch.float32)
                        bv_t = bevs_u8_t[b_idxs].to(device=dev, dtype=torch.float32) / 255.0
                        u_t = torch.from_numpy(u_plan_np[b_idxs]).to(device=dev, dtype=torch.float32)

                        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
                        with torch.inference_mode(), amp_ctx:
                            full_fn, split_fn = make_factorized_drivor_score_fns(drivor_model, features)
                            res_dr = run_drivor_cem_variants(
                                base_score_fn=full_fn,
                                cem_utils=cem_utils,
                                ego_status=features["drivor_ego_status"],
                                proposals=p_t,
                                best_traj=b_t,
                                sem_bev=bv_t,
                                bev_cfg=cfg.bev,
                                u_plan=u_t,
                                cfg=dr_cfg,
                                run_toad=False,
                                run_uncond_sem3d=False,
                                run_ours=True,
                                split_score_fn=split_fn,
                                precomputed_toad_traj=toad_t,
                                seed=args.seed,
                            )

                        ours_b = res_dr["ours_drivor"]["trajectory"].float().cpu().numpy().astype(np.float32)
                        del features, p_t, b_t, toad_t, bv_t, u_t, full_fn, split_fn, res_dr

                        for j, idx in enumerate(b_idxs):
                            v3_done[tokens[idx]] = ours_b[j]
                        n_computed_now += len(b_idxs)
                        pbar.update(len(b_idxs))
                        if n_computed_now >= next_ckpt_at:
                            tmp_v3 = v3_ckpt_p.with_suffix(".pt.tmp")
                            torch.save({"schema_version": 3, "records": v3_done}, tmp_v3)
                            os.replace(tmp_v3, v3_ckpt_p)
                            next_ckpt_at = n_computed_now + max(1, int(args.checkpoint_every))
                    pbar.close()

            if n_computed_now > 0:
                tmp_v3 = v3_ckpt_p.with_suffix(".pt.tmp")
                torch.save({"schema_version": 3, "records": v3_done}, tmp_v3)
                os.replace(tmp_v3, v3_ckpt_p)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                drivor_ms_per_token = round(((time.perf_counter() - t_dr_start) * 1000.0) / n_computed_now, 2)

            ours_v3_arr = toad_arr.copy()
            for i in trig_target_indices:
                ours_v3_arr[i] = v3_done[tokens[i]]

            variant_trajs["toad_drivor"] = toad_arr
            variant_ref["toad_drivor"] = base_np
            variant_trajs["uncond_sem3d_drivor"] = uncond_arr
            variant_ref["uncond_sem3d_drivor"] = toad_arr
            for a in alphas:
                gm_toad = toad_masks_by_alpha[a]
                vn_v3 = f"ours_toad_v3_crc_{_alpha_tag(a)}"
                variant_trajs[vn_v3] = np.where(gm_toad[:, None, None], ours_v3_arr, toad_arr)
                variant_ref[vn_v3] = toad_arr
        else:
            ckpt_p = out_dir / "phase1c_drivor_ckpt_v2.pt"
            done_map: Dict[str, Dict[str, Any]] = {}
            if args.resume and ckpt_p.is_file():
                loaded_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                if isinstance(loaded_ckpt, dict) and int(loaded_ckpt.get("schema_version", -1)) == DRIVOR_CKPT_SCHEMA_VERSION:
                    done_map = dict(loaded_ckpt.get("records", {}))
                    print(f"[phase1c] Resumed {len(done_map)}/{n} DrivoR v2 tokens from {ckpt_p}", flush=True)

            pending_indices = [i for i in range(n) if tokens[i] not in done_map]
            real_cam_b0_count = sum(1 for t in tokens if t in done_map and done_map[t].get("used_real_cam_b0", False))

            batches = [pending_indices[k : k + dr_bs] for k in range(0, len(pending_indices), dr_bs)]
            print(
                f"[phase1c] Running DrivoR/TOAD + Ours (v3 factorized) on {len(pending_indices)} pending tokens "
                f"(batch_size={dr_bs}, bf16={use_amp}, bounded 1-batch prefetch)",
                flush=True,
            )

            t_dr_start = time.perf_counter()
            n_computed_now = 0
            next_ckpt_at = max(1, int(args.checkpoint_every))

            if batches:
                # Strictly bounded 1-batch-ahead prefetch (<= dr_bs items in flight -> <300 MB peak RAM, zero OOM risk)
                with ThreadPoolExecutor(max_workers=min(4, dr_bs)) as io_pool:
                    pbar = tqdm(total=len(pending_indices), desc="Phase 1C DrivoR/TOAD + Ours")
                    next_futs = [io_pool.submit(_load_one_cpu, idx) for idx in batches[0]]
                    for b_pos in range(len(batches)):
                        loaded = [f.result() for f in next_futs]
                        if b_pos + 1 < len(batches):
                            next_futs = [io_pool.submit(_load_one_cpu, idx) for idx in batches[b_pos + 1]]

                        b_idxs = [x[0] for x in loaded]
                        img_cpu = torch.cat([x[1] for x in loaded], dim=0)
                        ego_cpu = torch.cat([x[2] for x in loaded], dim=0)
                        b0_flags = [x[3] for x in loaded]
                        del loaded

                        features = {
                            "drivor_image": img_cpu.to(device=dev, non_blocking=True),
                            "drivor_ego_status": ego_cpu.to(device=dev, non_blocking=True),
                        }
                        del img_cpu, ego_cpu

                        p_t = torch.from_numpy(proposals_np[b_idxs]).to(device=dev, dtype=torch.float32)
                        b_t = torch.from_numpy(base_np[b_idxs]).to(device=dev, dtype=torch.float32)
                        bv_t = bevs_u8_t[b_idxs].to(device=dev, dtype=torch.float32) / 255.0
                        u_t = torch.from_numpy(u_plan_np[b_idxs]).to(device=dev, dtype=torch.float32)

                        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
                        with torch.inference_mode(), amp_ctx:
                            full_fn, split_fn = make_factorized_drivor_score_fns(drivor_model, features)
                            res_dr = run_drivor_cem_variants(
                                base_score_fn=full_fn,
                                cem_utils=cem_utils,
                                ego_status=features["drivor_ego_status"],
                                proposals=p_t,
                                best_traj=b_t,
                                sem_bev=bv_t,
                                bev_cfg=cfg.bev,
                                u_plan=u_t,
                                cfg=dr_cfg,
                                run_toad=True,
                                run_uncond_sem3d=True,
                                run_ours=True,
                                split_score_fn=split_fn,
                                seed=args.seed,
                            )

                        toad_b = res_dr["toad_drivor"]["trajectory"].float().cpu().numpy().astype(np.float32)
                        uncond_b = res_dr["uncond_sem3d_drivor"]["trajectory"].float().cpu().numpy().astype(np.float32)
                        ours_b = res_dr["ours_drivor"]["trajectory"].float().cpu().numpy().astype(np.float32)
                        del features, p_t, b_t, bv_t, u_t, full_fn, split_fn, res_dr

                        for j, idx in enumerate(b_idxs):
                            tok = tokens[idx]
                            if b0_flags[j]:
                                real_cam_b0_count += 1
                            done_map[tok] = {
                                "used_real_cam_b0": bool(b0_flags[j]),
                                "toad_drivor": toad_b[j],
                                "uncond_sem3d_drivor": uncond_b[j],
                                "ours_drivor": ours_b[j],
                            }
                        n_computed_now += len(b_idxs)
                        pbar.update(len(b_idxs))
                        if n_computed_now >= next_ckpt_at:
                            _save_drivor_ckpt_atomic(ckpt_p, done_map)
                            next_ckpt_at = n_computed_now + max(1, int(args.checkpoint_every))
                    pbar.close()

            if n_computed_now > 0:
                _save_drivor_ckpt_atomic(ckpt_p, done_map)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                drivor_ms_per_token = round(((time.perf_counter() - t_dr_start) * 1000.0) / n_computed_now, 2)

            toad_arr = np.stack([done_map[t]["toad_drivor"] for t in tokens], axis=0)
            uncond_arr = np.stack([done_map[t]["uncond_sem3d_drivor"] for t in tokens], axis=0)
            ours_cand_arr = np.stack([done_map[t]["ours_drivor"] for t in tokens], axis=0)

            variant_trajs["toad_drivor"] = toad_arr
            variant_ref["toad_drivor"] = base_np
            variant_trajs["uncond_sem3d_drivor"] = uncond_arr
            variant_ref["uncond_sem3d_drivor"] = toad_arr

            # Primary method: evaluate Semantic-3D on TOAD's own trajectory and apply strict 5-fold cross-log OOF CRC
            e_off_toad, e_obs_toad = _compute_batch_sem_energies(toad_arr, bevs_u8_t, cfg, dev)
            toad_masks_by_alpha, toad_crc_stats = compute_cross_log_oof_gates(
                u_plan=u_plan_np,
                e_offroad=e_off_toad,
                e_obs=e_obs_toad,
                safe_loss=safe_arr.astype(np.float64),
                log_names=log_names,
                alphas=alphas,
                n_folds=args.n_folds,
                use_uncertainty_modulation=True,
            )
            for a in alphas:
                gm_toad = toad_masks_by_alpha[a]
                vn_primary = f"ours_toad_v3_crc_{_alpha_tag(a)}"
                variant_trajs[vn_primary] = np.where(gm_toad[:, None, None], ours_cand_arr, toad_arr)
                variant_ref[vn_primary] = toad_arr

    variant_metrics: Dict[str, Any] = {}
    for vname, vtraj in variant_trajs.items():
        _save_poses_pickle(out_dir / f"poses_{vname}.pkl", tokens, stages, vtraj)
        variant_metrics[vname] = _summarize_variant(
            vname, vtraj, variant_ref[vname], bevs_u8_t, cfg, stages_arr, dac_fail, nc_fail, safe_arr, dev
        )

    if args.save_subset_json or n < 5912:
        subset_payload = {
            "tokens": tokens,
            "stages": stages,
            "log_names": log_names,
            "variants": {k: v.tolist() for k, v in variant_trajs.items()},
        }
        tmp_j = out_dir / "subset_trajs.json.tmp"
        tmp_j.write_text(json.dumps(subset_payload), encoding="utf-8")
        os.replace(tmp_j, out_dir / "subset_trajs.json")

    report = {
        "n_tokens": n,
        "n_stage2": int((stages_arr == "second_stage").sum()),
        "n_stage1": int((stages_arr == "first_stage").sum()),
        "n_unique_logs": len(set(log_names)),
        "drivor_enabled": drivor_enabled,
        "real_cam_b0_count": real_cam_b0_count,
        "drivor_ms_per_token": drivor_ms_per_token,
        "cross_log_oof_crc_base": base_crc_stats,
        "cross_log_oof_crc_toad": toad_crc_stats,
        "variants": variant_metrics,
    }
    rep_stem = "phase1c_v3_report" if args.reuse_toad_ckpt else "phase1c_report"
    (out_dir / f"{rep_stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = format_phase1c_markdown(report)
    (out_dir / f"{rep_stem}.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
