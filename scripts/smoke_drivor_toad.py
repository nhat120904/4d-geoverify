"""Phase 1B smoke test: verify DrivoR/TOAD portable installation and benchmark 4-way CEM recovery ablations."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.models.conformal_gate import ConformalGateConfig, SplitConformalGate
from geoverify4d.models.recovery_cem import RecoveryCEMConfig, TrustModulatedCEMRecovery
from geoverify4d.models.verifier import compute_semantic_bev_energies


def _probe_drivor_toad(toad_root: Optional[Path], ckpt_dir: Optional[Path]) -> Dict[str, Any]:
    portable_root = (toad_root / "drivor_cem_portable") if toad_root else None
    ckpt_p = (ckpt_dir / "nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth") if ckpt_dir else None
    dino_dir = (ckpt_dir / "vit_small_patch14_reg4_dinov2.lvd142m") if ckpt_dir else None
    info: Dict[str, Any] = {
        "toad_root_exists": bool(toad_root and toad_root.is_dir()),
        "portable_root_exists": bool(portable_root and portable_root.is_dir()),
        "ckpt_dir_exists": bool(ckpt_dir and ckpt_dir.is_dir()),
        "drivor_ckpt_found": bool(ckpt_p and ckpt_p.is_file()),
        "dinov2_found": bool(
            dino_dir and ((dino_dir / "model.safetensors").is_file() or (dino_dir / "pytorch_model.bin").is_file())
        ),
        "portable_module": None,
        "model_loaded": False,
        "load_error": None,
    }
    if not info["portable_root_exists"]:
        if info["toad_root_exists"]:
            info["load_error"] = f"Missing drivor_cem_portable under {toad_root}"
        return info

    dino_weights = ""
    if dino_dir:
        if (dino_dir / "model.safetensors").is_file():
            dino_weights = str((dino_dir / "model.safetensors").resolve())
        elif (dino_dir / "pytorch_model.bin").is_file():
            dino_weights = str((dino_dir / "pytorch_model.bin").resolve())

    probe_code = """
import json, sys, time, timm, torch
from pathlib import Path

_orig_create_model = timm.create_model
def _compat_create_model(model_name, *args, **kwargs):
    if isinstance(model_name, str) and model_name.startswith("timm/"):
        bare = model_name[len("timm/"):]
        model_name = bare if timm.is_model(bare) else f"hf-hub:{model_name}"
    return _orig_create_model(model_name, *args, **kwargs)
timm.create_model = _compat_create_model

from navsim.agents.utils import drivor_cem_standalone as dcs

ckpt_path = sys.argv[1]
dino_weights = sys.argv[2]
out = {
    "portable_module": "navsim.agents.utils.drivor_cem_standalone",
    "model_loaded": False,
    "load_error": None,
}
if ckpt_path and dino_weights:
    overrides = dict(dcs.DEFAULT_DRIVOR_OVERRIDES)
    ib = dict(overrides.get("image_backbone", {}) or {})
    ib["model_weights"] = dino_weights
    overrides["image_backbone"] = ib
    t0 = time.perf_counter()
    model = dcs.load_drivor(ckpt_path=ckpt_path, overrides=overrides)
    out["load_time_s"] = round(time.perf_counter() - t0, 3)
    out["model_loaded"] = model is not None
    dev = next(model.parameters()).device
    out["device"] = str(dev)
    with torch.inference_mode():
        features, _, _ = dcs._toy_features(model, 1, dcs.DEFAULT_DRIVOR_CONFIG_PATH)
        score_fn = dcs.make_score_fn(model, features)
        dummy_trajs = torch.zeros(1, 32, int(model.poses_num), 3, device=dev)
        dummy_trajs[..., 0] = torch.linspace(2.0, 16.0, int(model.poses_num), device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        scores = score_fn(dummy_trajs)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        out["score_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)
        out["score_shape"] = list(scores.shape)
        out["score_min"] = round(float(scores.min().item()), 4)
        out["score_max"] = round(float(scores.max().item()), 4)
print("PROBE_JSON:" + json.dumps(out))
"""
    env = dict(os.environ)
    # Isolate PYTHONPATH strictly to drivor_cem_portable so TOAD/navsim never shadows portable navsim.
    env["DRIVOR_CEM_ROOT"] = str(portable_root.resolve())
    env["PYTHONPATH"] = str(portable_root.resolve())
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    ckpt_arg = str(ckpt_p.resolve()) if info["drivor_ckpt_found"] and ckpt_p is not None else ""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, ckpt_arg, dino_weights],
            env=env,
            cwd=str(portable_root.resolve()),
            capture_output=True,
            text=True,
            timeout=180,
        )
        parsed = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROBE_JSON:"):
                parsed = json.loads(line[len("PROBE_JSON:") :])
        if parsed is not None:
            info.update(parsed)
        elif proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            info["load_error"] = " | ".join(err[-6:]) if err else f"exit={proc.returncode}"
    except Exception as exc:
        info["load_error"] = f"{type(exc).__name__}: {exc}"
    return info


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


def run_offline_ablation_smoke(
    phase0_cache: Path,
    proposals_pkl: Path,
    score_csv: Path,
    cfg: GeoVerifyConfig,
    conformal_alpha: float = 0.15,
    device: str = "auto",
) -> Dict[str, Any]:
    """Run 5-fold OOF Conformal-Gated 4-way ablation benchmark on cached Phase 0 Semantic-3D BEVs."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    cache = torch.load(phase0_cache, map_location="cpu", weights_only=False)
    bev_u8: Dict[str, torch.Tensor] = cache["bev_u8"]
    props_raw = pickle.loads(proposals_pkl.read_bytes())
    csv_map = _load_stage_csv(score_csv)

    toks = sorted([t for t in bev_u8.keys() if t in csv_map])
    stages = []
    prop_list, score_list, bev_list = [], [], []
    y_dac_fail, y_nc_fail, y_safe = [], [], []

    for t in toks:
        st, row = csv_map[t]
        p_entry = props_raw[st].get(t)
        if p_entry is None:
            continue
        stages.append(st)
        prop_list.append(np.asarray(p_entry["proposals"], dtype=np.float32))
        score_list.append(np.asarray(p_entry["pdm_score"], dtype=np.float32))
        bev_list.append(bev_u8[t].to(torch.float32) / 255.0)
        if st == "second_stage":
            nc_ok = float(row["no_at_fault_collisions_stage_two"]) >= 1.0 - 1e-6
            dac_ok = float(row["drivable_area_compliance_stage_two"]) >= 1.0 - 1e-6
        else:
            nc_ok = float(row["no_at_fault_collisions_stage_one"]) >= 1.0 - 1e-6
            dac_ok = float(row["drivable_area_compliance_stage_one"]) >= 1.0 - 1e-6
        y_dac_fail.append(not dac_ok)
        y_nc_fail.append(not nc_ok)
        y_safe.append(nc_ok and dac_ok)

    n = len(stages)
    if n == 0:
        raise RuntimeError("No overlapping tokens found across Phase 0 cache, proposals, and score CSV.")

    proposals_t = torch.from_numpy(np.stack(prop_list, axis=0)).to(dev)  # (N, 32, 8, 3)
    pscores_t = torch.from_numpy(np.stack(score_list, axis=0)).to(dev)  # (N, 32)
    bevs_t = torch.stack(bev_list, dim=0).to(dev)  # (N, 5, Nx, Ny)
    stages_arr = np.asarray(stages, dtype=object)
    dac_fail = np.asarray(y_dac_fail, dtype=bool)
    nc_fail = np.asarray(y_nc_fail, dtype=bool)
    safe_arr = np.asarray(y_safe, dtype=bool)

    ar = torch.arange(n, device=dev)
    base_idx = pscores_t.argmax(dim=-1)
    anchor_t = proposals_t[ar, base_idx]
    with torch.inference_mode():
        base_sem = compute_semantic_bev_energies(anchor_t.unsqueeze(1), bevs_t, cfg.bev, dt=0.5)
    u_plan_np = (1.0 - pscores_t[ar, base_idx]).detach().cpu().numpy().astype(np.float64)
    e_off_np = base_sem["e_sem_offroad"][:, 0].detach().cpu().numpy().astype(np.float64)
    e_obs_np = base_sem["e_sem_obs"][:, 0].detach().cpu().numpy().astype(np.float64)

    # 5-fold OOF Split Conformal Risk Control gate controlling false intervention on safe frames <= alpha
    gate_mask_np = np.zeros(n, dtype=bool)
    fold_bounds = []
    idx_all = np.arange(n)
    safe_loss = safe_arr.astype(np.float64)
    for f in range(5):
        val_m = (idx_all % 5) == f
        cal_m = ~val_m
        gate = SplitConformalGate(ConformalGateConfig(alpha=conformal_alpha))
        gate.fit_normalizer(u_plan_np[cal_m], e_off_np[cal_m], e_obs_np[cal_m])
        r_cal = gate.compute_risk_scores(u_plan_np[cal_m], e_off_np[cal_m], e_obs_np[cal_m])
        cal_res = gate.calibrate(r_cal, safe_loss[cal_m], alpha=conformal_alpha)
        r_val = gate.compute_risk_scores(u_plan_np[val_m], e_off_np[val_m], e_obs_np[val_m])
        gate_mask_np[val_m] = gate.should_intervene(r_val)
        fold_bounds.append(
            {
                "fold": f,
                "lambda_hat": None if np.isinf(cal_res.lambda_hat) else round(cal_res.lambda_hat, 4),
                "cal_emp_risk": round(cal_res.empirical_risk, 4),
                "cal_trig_rate": round(cal_res.trigger_rate, 4),
            }
        )

    gate_mask_t = torch.from_numpy(gate_mask_np).to(dev)
    u_plan_t = torch.from_numpy(u_plan_np).to(device=dev, dtype=torch.float32)

    cem = TrustModulatedCEMRecovery(RecoveryCEMConfig())
    modes = ("base", "toad", "unconditional_sem3d", "ours")
    mode_results: Dict[str, Any] = {}

    s1_clean = (stages_arr == "first_stage") & safe_arr
    s2_dac = (stages_arr == "second_stage") & dac_fail
    s2_nc = (stages_arr == "second_stage") & nc_fail
    s2_all = stages_arr == "second_stage"

    for mode in modes:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        with torch.inference_mode():
            res = cem.optimize(
                proposals=proposals_t,
                proposal_scores=pscores_t,
                sem_bev=bevs_t,
                bev_cfg=cfg.bev,
                u_plan=u_plan_t,
                gate_mask=gate_mask_t if mode == "ours" else None,
                ablation_mode=mode,
                seed=42,
            )
            fin_sem = compute_semantic_bev_energies(res["trajectory"].unsqueeze(1), bevs_t, cfg.bev, dt=0.5)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        intervened = res["intervened"].detach().cpu().numpy().astype(bool)
        fin_off = fin_sem["e_sem_offroad"][:, 0].detach().cpu().numpy()
        fin_obs = fin_sem["e_sem_obs"][:, 0].detach().cpu().numpy()

        mode_results[mode] = {
            "total_ms": round(elapsed_ms, 2),
            "ms_per_token": round(elapsed_ms / n, 3),
            "trigger_rate_stage1_clean": float(intervened[s1_clean].mean()) if s1_clean.any() else 0.0,
            "trigger_rate_stage2_all": float(intervened[s2_all].mean()) if s2_all.any() else 0.0,
            "trigger_rate_stage2_dac_fail": float(intervened[s2_dac].mean()) if s2_dac.any() else 0.0,
            "trigger_rate_stage2_nc_fail": float(intervened[s2_nc].mean()) if s2_nc.any() else 0.0,
            "false_trigger_rate_all_safe": float(intervened[safe_arr].mean()) if safe_arr.any() else 0.0,
            "mean_e_offroad_on_s2_dac_fail": float(fin_off[s2_dac].mean()) if s2_dac.any() else 0.0,
            "mean_e_obs_on_s2_nc_fail": float(fin_obs[s2_nc].mean()) if s2_nc.any() else 0.0,
            "pct_s2_dac_reduced_to_safe": float((fin_off[s2_dac] < 0.05).mean()) if s2_dac.any() else 0.0,
            "pct_s2_nc_reduced_to_safe": float((fin_obs[s2_nc] < 0.05).mean()) if s2_nc.any() else 0.0,
        }

    return {
        "n_tokens": n,
        "n_stage2": int(s2_all.sum()),
        "n_stage1": int((stages_arr == "first_stage").sum()),
        "conformal_alpha": conformal_alpha,
        "oof_conformal_folds": fold_bounds,
        "modes": mode_results,
    }


def format_smoke_markdown(report: Dict[str, Any]) -> str:
    dr = report["drivor_toad_probe"]
    ab = report["ablation_smoke"]
    lines = [
        "# Phase 1B Smoke Report: DrivoR/TOAD Setup & Conformal-Gated CEM Ablation",
        "",
        "## 1. DrivoR & TOAD Installation Check",
        f"- `toad_root_exists`: `{dr['toad_root_exists']}` | `drivor_ckpt_found`: `{dr['drivor_ckpt_found']}` | `dinov2_found`: `{dr['dinov2_found']}`",
        f"- `portable_module`: `{dr['portable_module']}` | `model_loaded`: `{dr['model_loaded']}` | `load_error`: `{dr['load_error']}`",
    ]
    if dr.get("model_loaded"):
        lines.append(
            f"- `device`: `{dr.get('device')}` | `load_time_s`: `{dr.get('load_time_s')}` | "
            f"`score_ms`: `{dr.get('score_ms')}` | `score_range`: `[{dr.get('score_min')}, {dr.get('score_max')}]`"
        )
    lines += [
        "",
        f"## 2. 4-Way CEM Recovery Smoke Benchmark (5-fold OOF CRC alpha={ab['conformal_alpha']}, n={ab['n_tokens']})",
        "",
        "| Mode | ms/tok | S1-Clean Trig% | Safe False-Trig% | S2-DAC Trig% | E_offroad (DAC=0) | S2-DAC<0.05% | E_obs (NC<1) | S2-NC<0.05% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, m in ab["modes"].items():
        lines.append(
            f"| `{mode}` | {m['ms_per_token']:.2f} | "
            f"{m['trigger_rate_stage1_clean']*100:.1f}% | "
            f"{m['false_trigger_rate_all_safe']*100:.1f}% | "
            f"{m['trigger_rate_stage2_dac_fail']*100:.1f}% | "
            f"{m['mean_e_offroad_on_s2_dac_fail']:.3f} | "
            f"{m['pct_s2_dac_reduced_to_safe']*100:.1f}% | "
            f"{m['mean_e_obs_on_s2_nc_fail']:.3f} | "
            f"{m['pct_s2_nc_reduced_to_safe']*100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1B DrivoR/TOAD smoke setup & 4-way CEM ablation benchmark")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--toad-root", type=str, default="/content/navsim_workspace/TOAD")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/drivor")
    parser.add_argument("--phase0-cache", type=str, required=True)
    parser.add_argument("--proposals-pkl", type=str, required=True)
    parser.add_argument("--score-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/phase1_smoke")
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GeoVerifyConfig.from_yaml(args.config)

    dr_probe = _probe_drivor_toad(Path(args.toad_root) if args.toad_root else None, Path(args.ckpt_dir) if args.ckpt_dir else None)
    ab = run_offline_ablation_smoke(
        phase0_cache=Path(args.phase0_cache),
        proposals_pkl=Path(args.proposals_pkl),
        score_csv=Path(args.score_csv),
        cfg=cfg,
        conformal_alpha=args.alpha,
        device=args.device,
    )
    report = {"drivor_toad_probe": dr_probe, "ablation_smoke": ab}
    (out_dir / "phase1_smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = format_smoke_markdown(report)
    (out_dir / "phase1_smoke_report.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
