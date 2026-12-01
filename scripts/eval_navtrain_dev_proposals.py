"""Controlled navtrain_dev evaluation: Oracle-32 headroom, scene-matched 3D geometry vs controls, and log-clustered CIs."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from tqdm import tqdm

from geoverify4d.config import GeoVerifyConfig
from geoverify4d.models.verifier import GeoEnergyVerifier4D

METRIC_COLS = ("NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC")
PROPOSAL_CACHE_VERSION = 2
MIN_LOGS_FOR_CONFIRMED_GO = 10
WEIGHT_GRID: Tuple[Tuple[float, float], ...] = (
    (0.05, 0.025),
    (0.10, 0.05),
    (0.20, 0.10),
    (0.50, 0.25),
    (1.00, 0.50),
)


def _torch_load_cpu(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def select_speed_matched_cross_log_permutation(
    speeds: np.ndarray,
    log_names: Sequence[str],
    k_pool: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """For each token i, pick a random token j from the top-k closest ego speeds in a DIFFERENT log."""
    n = len(speeds)
    if n < 2:
        return np.zeros(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    logs = np.asarray(list(log_names), dtype=object)
    perm = np.empty(n, dtype=np.int64)

    for i in range(n):
        diff_mask = logs != logs[i]
        if not np.any(diff_mask):
            diff_mask = np.arange(n) != i
        cand_idx = np.flatnonzero(diff_mask)
        diffs = np.abs(speeds[cand_idx] - speeds[i]).astype(np.float64)
        # Break equal-speed ties randomly so stopped/constant-speed tokens distribute across logs
        diffs_jittered = diffs + rng.uniform(0.0, 1e-6, size=len(cand_idx))
        k = min(max(1, int(k_pool)), len(cand_idx))
        nearest_k = cand_idx[np.argpartition(diffs_jittered, k - 1)[:k]]
        perm[i] = int(rng.choice(nearest_k))
    return perm


def _find_best_shorter_proposals(
    base_indices: np.ndarray,
    pdm_scores: np.ndarray,
    proposals: np.ndarray,
    min_dist_reduction_m: float = 0.5,
) -> np.ndarray:
    """Return index of highest-pdm_score strictly shorter proposal per token, or -1 if none."""
    n = proposals.shape[0]
    end_dists = np.linalg.norm(proposals[:, :, -1, :2], axis=-1)
    base_dists = end_dists[np.arange(n), base_indices]
    shorter_mask = end_dists < (base_dists[:, None] - float(min_dist_reduction_m))
    best_shorter = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        cands = np.flatnonzero(shorter_mask[i])
        if len(cands) > 0:
            best_shorter[i] = int(cands[int(np.argmax(pdm_scores[i, cands]))])
    return best_shorter


def select_matched_rate_slowdown(
    base_indices: np.ndarray,
    pdm_scores: np.ndarray,
    proposals: np.ndarray,
    target_mask: np.ndarray,
    mode: str = "random",
    min_dist_reduction_m: float = 0.5,
    seed: int = 0,
    eval_indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Control policy matching intervention count without 3D geometry by picking shorter proposals.

    Args:
        base_indices:  (N,) argmax(pdm_score) base indices.
        pdm_scores:    (N, M) planner scores.
        proposals:     (N, M, H, 3) trajectories [x, y, yaw].
        target_mask:   (N,) boolean mask of tokens where the 3D policy intervened.
        mode:          'random' (sample k random tokens among eligible) or 'same_tokens' (use target_mask).
        eval_indices:  Optional subset indices; when set in 'random' mode, matches the intervention
                       count strictly within eval_indices separately from non-eval tokens.
    """
    n = proposals.shape[0]
    chosen = base_indices.copy()
    best_shorter = _find_best_shorter_proposals(
        base_indices, pdm_scores, proposals, min_dist_reduction_m=min_dist_reduction_m
    )

    if mode == "same_tokens":
        for i in np.flatnonzero(target_mask):
            if best_shorter[i] >= 0:
                chosen[i] = best_shorter[i]
        return chosen

    if mode == "random":
        rng = np.random.default_rng(seed)
        if eval_indices is None:
            k_target = int(np.sum(target_mask))
            if k_target == 0:
                return chosen
            eligible = np.flatnonzero(best_shorter >= 0)
            k_pick = min(k_target, len(eligible))
            if k_pick > 0:
                picked = rng.choice(eligible, size=k_pick, replace=False)
                chosen[picked] = best_shorter[picked]
            return chosen

        is_eval = np.zeros(n, dtype=bool)
        is_eval[np.asarray(eval_indices, dtype=np.int64)] = True
        for subset_mask in (is_eval, ~is_eval):
            k_sub = int(np.sum(target_mask & subset_mask))
            if k_sub == 0:
                continue
            elig_sub = np.flatnonzero(subset_mask & (best_shorter >= 0))
            k_pick = min(k_sub, len(elig_sub))
            if k_pick > 0:
                picked = rng.choice(elig_sub, size=k_pick, replace=False)
                chosen[picked] = best_shorter[picked]
        return chosen

    raise ValueError(f"Unsupported slowdown control mode: {mode}")


def compute_policy_metrics_and_epdms(
    chosen_idx: np.ndarray,
    eval_indices: np.ndarray,
    prev_indices: np.ndarray,
    metrics_8: np.ndarray,
    sim_states: Optional[np.ndarray],
    comfort_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate per-token NAVSIM v2 EPDMS and submetrics for a discrete 32-proposal selection policy."""
    n_eval = len(eval_indices)
    sel_curr = chosen_idx[eval_indices]
    m_eval = metrics_8[eval_indices, sel_curr]  # (N_eval, 8)

    if sim_states is not None and comfort_fn is not None:
        sel_prev = chosen_idx[prev_indices]
        overlap_start = 5  # 0.5s at 0.1s dt
        s1 = sim_states[prev_indices, sel_prev][:, overlap_start:, :].astype(np.float64)
        s2 = sim_states[eval_indices, sel_curr][:, :-overlap_start, :].astype(np.float64)
        time_point_s = np.arange(s1.shape[1], dtype=np.float64) * 0.1
        ec = comfort_fn(s1, s2, time_point_s).astype(np.float64)
    else:
        ec = np.ones(n_eval, dtype=np.float64)

    mult = m_eval[:, 0] * m_eval[:, 1] * m_eval[:, 2] * m_eval[:, 3]
    weighted = (
        5.0 * m_eval[:, 4]
        + 5.0 * m_eval[:, 5]
        + 2.0 * m_eval[:, 6]
        + 2.0 * m_eval[:, 7]
        + 2.0 * ec
    ) / 16.0
    epdms = mult * weighted

    out = {"EPDMS": epdms, "EC": ec}
    for j, col in enumerate(METRIC_COLS):
        out[col] = m_eval[:, j].astype(np.float64)
    return out


def log_clustered_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    log_ids: Sequence[str],
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Paired cluster bootstrap resampling whole driving logs (unit of independence)."""
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    logs_arr = np.asarray(list(log_ids), dtype=object)
    uniq_logs = list(dict.fromkeys(logs_arr.tolist()))
    g = len(uniq_logs)

    log_sums = np.array([diffs[logs_arr == l].sum() for l in uniq_logs], dtype=np.float64)
    log_cnts = np.array([int(np.sum(logs_arr == l)) for l in uniq_logs], dtype=np.float64)
    log_means = np.array([float(diffs[logs_arr == l].mean()) for l in uniq_logs], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(int(n_boot), g))
    boot_means = log_sums[idx].sum(axis=1) / np.maximum(log_cnts[idx].sum(axis=1), 1.0)

    return {
        "delta_mean": float(diffs.mean()),
        "ci95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        "n_logs": g,
        "logs_better": int((log_means > 1e-9).sum()),
        "logs_worse": int((log_means < -1e-9).sum()),
        "logs_same": int((np.abs(log_means) <= 1e-9).sum()),
    }


def _ci_bundle(
    a_map: Dict[str, np.ndarray],
    b_map: Dict[str, np.ndarray],
    log_ids: Sequence[str],
    n_boot: int,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    return {
        col: log_clustered_bootstrap_ci(a_map[col], b_map[col], log_ids, n_boot=n_boot, seed=seed)
        for col in ("EPDMS", "NC", "DAC", "TTC", "EP", "EC")
    }


def evaluate_proposal_experiments(
    pdm_scores: np.ndarray,
    proposals: np.ndarray,
    metrics_8: np.ndarray,
    e_obs: np.ndarray,
    e_road: np.ndarray,
    e_obs_shuf: np.ndarray,
    e_road_shuf: np.ndarray,
    eval_indices: np.ndarray,
    prev_indices: np.ndarray,
    eval_log_ids: Sequence[str],
    sim_states: Optional[np.ndarray] = None,
    comfort_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
    weight_grid: Sequence[Tuple[float, float]] = WEIGHT_GRID,
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run Experiment 1 (Oracle-32 headroom) & Experiment 2 (Scene-matched 3D vs controls with 5-fold cross-log OOF)."""
    base_idx = np.argmax(pdm_scores, axis=-1).astype(np.int64)
    best_shorter_all = _find_best_shorter_proposals(base_idx, pdm_scores, proposals)
    has_shorter_eval = best_shorter_all[eval_indices] >= 0
    b_e = compute_policy_metrics_and_epdms(
        base_idx, eval_indices, prev_indices, metrics_8, sim_states, comfort_fn
    )

    # --- Experiment 1: Oracle-32 headroom ---
    mult_all = metrics_8[:, :, 0] * metrics_8[:, :, 1] * metrics_8[:, :, 2] * metrics_8[:, :, 3]
    score_1f = mult_all * (
        5.0 * metrics_8[:, :, 4] + 5.0 * metrics_8[:, :, 5] + 2.0 * metrics_8[:, :, 6] + 2.0 * metrics_8[:, :, 7]
    ) / 14.0
    oracle_idx = np.argmax(score_1f, axis=-1).astype(np.int64)
    oracle_res = compute_policy_metrics_and_epdms(
        oracle_idx, eval_indices, prev_indices, metrics_8, sim_states, comfort_fn
    )

    m_e = metrics_8[eval_indices]  # (N_eval, 32, 8)
    nc_fail = b_e["NC"] < 1.0 - 1e-6
    dac_fail = b_e["DAC"] < 1.0 - 1e-6
    any_fail = nc_fail | dac_fail

    safe_mask = (m_e[:, :, 0] >= 1.0 - 1e-6) & (m_e[:, :, 1] >= 1.0 - 1e-6)
    safe_prog_mask = safe_mask & (m_e[:, :, 4] >= (b_e["EP"][:, None] - 0.10))
    has_safe_any = np.any(safe_mask, axis=-1)
    has_safe_prog_any = np.any(safe_prog_mask, axis=-1)

    exp1 = {
        "n_eval_tokens": int(len(eval_indices)),
        "base": {k: float(v.mean()) for k, v in b_e.items()},
        "oracle_32": {k: float(v.mean()) for k, v in oracle_res.items()},
        "oracle_32_vs_base": _ci_bundle(oracle_res, b_e, eval_log_ids, n_boot=n_boot, seed=seed),
        "failure_headroom": {
            "n_base_nc_fail": int(nc_fail.sum()),
            "pct_nc_fail_fixable_safe": float(has_safe_any[nc_fail].mean()) if nc_fail.any() else 0.0,
            "n_base_dac_fail": int(dac_fail.sum()),
            "pct_dac_fail_fixable_safe": float(has_safe_any[dac_fail].mean()) if dac_fail.any() else 0.0,
            "n_base_nc_or_dac_fail": int(any_fail.sum()),
            "pct_fail_fixable_safe": float(has_safe_any[any_fail].mean()) if any_fail.any() else 0.0,
            "pct_fail_fixable_safe_with_ep": float(has_safe_prog_any[any_fail].mean()) if any_fail.any() else 0.0,
        },
    }

    # --- Experiment 2: Scene-matched 3D geometry vs Speed-Matched Shuffled 3D vs Matched Slowdowns ---
    grid_results = []
    per_grid_raw = []
    for w_obs, w_road in weight_grid:
        geo_scores = pdm_scores - float(w_obs) * e_obs - float(w_road) * e_road
        geo_idx = np.argmax(geo_scores, axis=-1).astype(np.int64)
        chg_mask_all = geo_idx != base_idx
        chg_mask_eval = chg_mask_all[eval_indices]

        shuf_scores = pdm_scores - float(w_obs) * e_obs_shuf - float(w_road) * e_road_shuf
        shuf_idx = np.argmax(shuf_scores, axis=-1).astype(np.int64)

        slow_rand_idx = select_matched_rate_slowdown(
            base_idx, pdm_scores, proposals, chg_mask_all,
            mode="random", seed=seed + 1, eval_indices=eval_indices,
        )
        slow_same_idx = select_matched_rate_slowdown(
            base_idx, pdm_scores, proposals, chg_mask_all,
            mode="same_tokens", seed=seed + 2, eval_indices=eval_indices,
        )

        geo_res = compute_policy_metrics_and_epdms(
            geo_idx, eval_indices, prev_indices, metrics_8, sim_states, comfort_fn
        )
        shuf_res = compute_policy_metrics_and_epdms(
            shuf_idx, eval_indices, prev_indices, metrics_8, sim_states, comfort_fn
        )
        sr_res = compute_policy_metrics_and_epdms(
            slow_rand_idx, eval_indices, prev_indices, metrics_8, sim_states, comfort_fn
        )
        ss_res = compute_policy_metrics_and_epdms(
            slow_same_idx, eval_indices, prev_indices, metrics_8, sim_states, comfort_fn
        )

        shuf_chg_eval = shuf_idx[eval_indices] != base_idx[eval_indices]
        sr_chg_eval = slow_rand_idx[eval_indices] != base_idx[eval_indices]
        ss_chg_eval = slow_same_idx[eval_indices] != base_idx[eval_indices]
        pct_shorter = float(has_shorter_eval[chg_mask_eval].mean()) if chg_mask_eval.any() else 0.0

        per_grid_raw.append(
            {
                "geo": geo_res,
                "shuffled_3d": shuf_res,
                "slowdown_rand": sr_res,
                "slowdown_same": ss_res,
                "geo_chg": chg_mask_eval,
                "shuf_chg": shuf_chg_eval,
                "sr_chg": sr_chg_eval,
                "ss_chg": ss_chg_eval,
            }
        )

        def _bundle(res_map):
            return {k: float(v.mean()) for k, v in res_map.items()}

        grid_results.append(
            {
                "w_obs": float(w_obs),
                "w_road": float(w_road),
                "geo_change_rate": float(chg_mask_eval.mean()),
                "shuf_change_rate": float(shuf_chg_eval.mean()),
                "slowdown_rand_change_rate": float(sr_chg_eval.mean()),
                "slowdown_same_change_rate": float(ss_chg_eval.mean()),
                "pct_geo_interventions_with_shorter_cand": pct_shorter,
                "geo": _bundle(geo_res),
                "shuffled_3d": _bundle(shuf_res),
                "slowdown_rand": _bundle(sr_res),
                "slowdown_same": _bundle(ss_res),
                "geo_vs_base": _ci_bundle(geo_res, b_e, eval_log_ids, n_boot=n_boot, seed=seed),
                "geo_vs_shuffled_3d": _ci_bundle(geo_res, shuf_res, eval_log_ids, n_boot=n_boot, seed=seed),
                "geo_vs_slowdown_rand": _ci_bundle(geo_res, sr_res, eval_log_ids, n_boot=n_boot, seed=seed),
                "geo_vs_slowdown_same": _ci_bundle(geo_res, ss_res, eval_log_ids, n_boot=n_boot, seed=seed),
            }
        )

    # Full-dev best config (descriptive / in-sample)
    valid_cands = [
        r
        for r in grid_results
        if r["geo_vs_base"]["DAC"]["delta_mean"] >= -0.005
        and r["geo_vs_base"]["EC"]["delta_mean"] >= -0.02
    ]
    best_cand = max(valid_cands or grid_results, key=lambda r: r["geo"]["EPDMS"])

    # --- Cross-log Out-Of-Fold (OOF) weight selection to prevent grid-search overfitting ---
    logs_arr = np.asarray(list(eval_log_ids), dtype=object)
    uniq_logs = list(dict.fromkeys(logs_arr.tolist()))
    n_folds = min(5, len(uniq_logs))
    n_eval = len(eval_indices)

    def _empty_policy_map():
        return {k: np.zeros(n_eval, dtype=np.float64) for k in b_e.keys()}

    oof_policies = {name: _empty_policy_map() for name in ("geo", "shuffled_3d", "slowdown_rand", "slowdown_same")}
    oof_chgs = {name: np.zeros(n_eval, dtype=bool) for name in ("geo_chg", "shuf_chg", "sr_chg", "ss_chg")}
    fold_selections = []
    oof_available = n_folds >= 2

    if oof_available:
        for f_idx in range(n_folds):
            val_logs = set(uniq_logs[f_idx::n_folds])
            val_mask = np.array([l in val_logs for l in logs_arr], dtype=bool)
            train_mask = ~val_mask

            train_valid_idx = [
                gi
                for gi, raw in enumerate(per_grid_raw)
                if float((raw["geo"]["DAC"][train_mask] - b_e["DAC"][train_mask]).mean()) >= -0.005
                and float((raw["geo"]["EC"][train_mask] - b_e["EC"][train_mask]).mean()) >= -0.02
            ]
            cand_indices = train_valid_idx or list(range(len(per_grid_raw)))
            chosen_gi = max(cand_indices, key=lambda gi: float(per_grid_raw[gi]["geo"]["EPDMS"][train_mask].mean()))
            raw_g = per_grid_raw[chosen_gi]

            for pol_name in oof_policies:
                for col, arr in raw_g[pol_name].items():
                    oof_policies[pol_name][col][val_mask] = arr[val_mask]
            for chg_name in oof_chgs:
                oof_chgs[chg_name][val_mask] = raw_g[chg_name][val_mask]

            fold_selections.append(
                {
                    "fold": int(f_idx),
                    "n_val_logs": int(len(val_logs)),
                    "n_val_tokens": int(val_mask.sum()),
                    "w_obs": float(grid_results[chosen_gi]["w_obs"]),
                    "w_road": float(grid_results[chosen_gi]["w_road"]),
                    "train_geo_epdms": float(raw_g["geo"]["EPDMS"][train_mask].mean()),
                }
            )
    else:
        best_gi = grid_results.index(best_cand)
        raw_g = per_grid_raw[best_gi]
        for pol_name in oof_policies:
            for col, arr in raw_g[pol_name].items():
                oof_policies[pol_name][col][:] = arr
        for chg_name in oof_chgs:
            oof_chgs[chg_name][:] = raw_g[chg_name]

    oof_vs_base = _ci_bundle(oof_policies["geo"], b_e, eval_log_ids, n_boot=n_boot, seed=seed)
    oof_vs_shuf = _ci_bundle(oof_policies["geo"], oof_policies["shuffled_3d"], eval_log_ids, n_boot=n_boot, seed=seed)
    oof_vs_sr = _ci_bundle(oof_policies["geo"], oof_policies["slowdown_rand"], eval_log_ids, n_boot=n_boot, seed=seed)
    oof_vs_ss = _ci_bundle(oof_policies["geo"], oof_policies["slowdown_same"], eval_log_ids, n_boot=n_boot, seed=seed)

    oof_pct_shorter = float(has_shorter_eval[oof_chgs["geo_chg"]].mean()) if oof_chgs["geo_chg"].any() else 0.0
    oof_eval = {
        "oof_available": bool(oof_available),
        "n_eval_logs": int(len(uniq_logs)),
        "n_folds": int(n_folds),
        "fold_selections": fold_selections,
        "geo_change_rate": float(oof_chgs["geo_chg"].mean()),
        "shuf_change_rate": float(oof_chgs["shuf_chg"].mean()),
        "slowdown_rand_change_rate": float(oof_chgs["sr_chg"].mean()),
        "slowdown_same_change_rate": float(oof_chgs["ss_chg"].mean()),
        "pct_geo_interventions_with_shorter_cand": oof_pct_shorter,
        "geo": {k: float(v.mean()) for k, v in oof_policies["geo"].items()},
        "shuffled_3d": {k: float(v.mean()) for k, v in oof_policies["shuffled_3d"].items()},
        "slowdown_rand": {k: float(v.mean()) for k, v in oof_policies["slowdown_rand"].items()},
        "slowdown_same": {k: float(v.mean()) for k, v in oof_policies["slowdown_same"].items()},
        "geo_vs_base": oof_vs_base,
        "geo_vs_shuffled_3d": oof_vs_shuf,
        "geo_vs_slowdown_rand": oof_vs_sr,
        "geo_vs_slowdown_same": oof_vs_ss,
    }

    # 3-tier statistically gated verdict evaluated strictly on OOF predictions
    constraints_ok = bool(
        oof_vs_base["DAC"]["delta_mean"] >= -0.005
        and oof_vs_base["EC"]["delta_mean"] >= -0.02
    )
    point_positive = bool(
        constraints_ok
        and oof_vs_base["EPDMS"]["delta_mean"] > 0.0
        and oof_vs_shuf["EPDMS"]["delta_mean"] > 0.0
        and oof_vs_sr["EPDMS"]["delta_mean"] > 0.0
        and oof_vs_ss["EPDMS"]["delta_mean"] > 0.0
    )
    ci_confirmed = bool(
        oof_available
        and len(uniq_logs) >= MIN_LOGS_FOR_CONFIRMED_GO
        and oof_vs_base["EPDMS"]["ci95"][0] > 0.0
        and oof_vs_shuf["EPDMS"]["ci95"][0] > 0.0
    )
    if point_positive and ci_confirmed:
        verdict = "CONFIRMED_GO"
    elif point_positive:
        verdict = "EXPLORATORY_SIGNAL"
    else:
        verdict = "NO-GO"

    return {
        "exp1_headroom": exp1,
        "exp2_grid": grid_results,
        "oof_eval": oof_eval,
        "selected_config": {
            "w_obs": best_cand["w_obs"],
            "w_road": best_cand["w_road"],
            "epdms_geo": oof_eval["geo"]["EPDMS"],
            "epdms_base": exp1["base"]["EPDMS"],
            "epdms_shuffled_3d": oof_eval["shuffled_3d"]["EPDMS"],
            "epdms_slowdown_rand": oof_eval["slowdown_rand"]["EPDMS"],
            "epdms_slowdown_same": oof_eval["slowdown_same"]["EPDMS"],
            "insample_best_epdms_geo": best_cand["geo"]["EPDMS"],
            "dEPDMS_vs_base": oof_vs_base["EPDMS"],
            "dEPDMS_vs_shuffled": oof_vs_shuf["EPDMS"],
            "dEPDMS_vs_slowdown": oof_vs_sr["EPDMS"],
            "dEPDMS_vs_slowdown_same": oof_vs_ss["EPDMS"],
            "verdict": verdict,
        },
    }


def _score_all_proposals_in_navsim(
    all_tokens: Sequence[str],
    proposals: np.ndarray,
    metric_cache_path: Path,
    cache_out_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact NAVSIM v2 per-proposal 1-frame metrics & simulated states for all 32 proposals."""
    if cache_out_path.is_file():
        cached = pickle.loads(cache_out_path.read_bytes())
        if (
            list(cached.get("tokens", [])) == list(all_tokens)
            and cached.get("cache_version") == PROPOSAL_CACHE_VERSION
            and cached.get("scoring_mode") == "pairwise_official"
        ):
            print(f"[navtrain-dev] Reusing cached 32-proposal scores -> {cache_out_path}", flush=True)
            return cached["metrics_8"], cached["sim_states"]

    from navsim.common.dataclasses import Trajectory
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    traj_sampling = TrajectorySampling(time_horizon=4, interval_length=0.5)
    proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator = PDMSimulator(proposal_sampling)
    scorer = PDMScorer(proposal_sampling, PDMScorerConfig(human_penalty_filter=True))
    traffic_policy = LogReplayTrafficAgents(proposal_sampling)
    loader = MetricCacheLoader(metric_cache_path)

    n_tok, m_prop, _, _ = proposals.shape
    metrics_8 = np.zeros((n_tok, m_prop, 8), dtype=np.float32)
    sim_states = np.zeros((n_tok, m_prop, 41, 11), dtype=np.float32)

    col_names = (
        "no_at_fault_collisions",
        "drivable_area_compliance",
        "driving_direction_compliance",
        "traffic_light_compliance",
        "ego_progress",
        "time_to_collision_within_bound",
        "lane_keeping",
        "history_comfort",
    )

    for i, tok in enumerate(tqdm(all_tokens, desc="PDM-Score 32 proposals")):
        mc = loader.get_from_token(str(tok))
        init_ego = mc.ego_state
        pdm_states = get_trajectory_as_array(mc.trajectory, proposal_sampling, init_ego.time_point)

        prop_states_list = [
            get_trajectory_as_array(
                transform_trajectory(Trajectory(proposals[i, m], traj_sampling), init_ego),
                proposal_sampling,
                init_ego.time_point,
            )
            for m in range(m_prop)
        ]
        batch_states = np.stack([pdm_states] + prop_states_list, axis=0)
        sim_all = simulator.simulate_proposals(batch_states, init_ego)  # (1+M, 41, 11)
        sim_states[i] = sim_all[1:].astype(np.float32)

        det_tracks = traffic_policy.simulate_environment(sim_all[1], mc)

        # Match NAVSIM human_penalty_filter for ORIGINAL frames
        human_zero_cols = set()
        if mc.scene_type == SceneFrameType.ORIGINAL:
            h_states = get_trajectory_as_array(
                transform_trajectory(mc.human_trajectory, init_ego),
                proposal_sampling,
                init_ego.time_point,
            )
            h_sim = simulator.simulate_proposals(np.stack([pdm_states, h_states], axis=0), init_ego)
            h_det = traffic_policy.simulate_environment(h_sim[1], mc)
            h_res = scorer.score_proposals(
                h_sim,
                mc.observation,
                mc.centerline,
                mc.route_lane_ids,
                mc.drivable_area_map,
                mc.map_parameters,
                h_det,
            )[1]
            for c_name in col_names:
                if float(h_res[c_name].iloc[0]) == 0.0:
                    human_zero_cols.add(c_name)

        # Score each proposal pairwise [ref, prop_m] so ego_progress normalization matches official pdm_score
        for m in range(m_prop):
            pair_res = scorer.score_proposals(
                sim_all[[0, 1 + m]],
                mc.observation,
                mc.centerline,
                mc.route_lane_ids,
                mc.drivable_area_map,
                mc.map_parameters,
                det_tracks if m == 0 else None,
                mc.past_human_trajectory,
            )
            row = pair_res[1]
            for c_idx, c_name in enumerate(col_names):
                val = 1.0 if c_name in human_zero_cols else float(row[c_name].iloc[0])
                metrics_8[i, m, c_idx] = val

    tmp_p = cache_out_path.with_suffix(".pkl.tmp")
    with open(tmp_p, "wb") as f:
        pickle.dump(
            {
                "cache_version": PROPOSAL_CACHE_VERSION,
                "scoring_mode": "pairwise_official",
                "tokens": list(all_tokens),
                "metrics_8": metrics_8,
                "sim_states": sim_states,
            },
            f,
        )
    os.replace(tmp_p, cache_out_path)
    return metrics_8, sim_states


def _load_bev_t0_lookup(bev_cache_dir: Path) -> Dict[str, torch.Tensor]:
    shards = sorted(bev_cache_dir.glob("shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.pt found in {bev_cache_dir}")
    lookup: Dict[str, torch.Tensor] = {}
    for sp in shards:
        payload = _torch_load_cpu(sp)
        bev_u8 = payload.get("bev_single_calib_u8", payload.get("bev_t0_u8"))
        for i, key in enumerate(payload["keys"]):
            lookup[str(key[1])] = bev_u8[i]
    return lookup


def _format_markdown_report(report: Dict[str, Any]) -> str:
    e1 = report["exp1_headroom"]
    fh = e1["failure_headroom"]
    lines = [
        "# navtrain_dev Controlled 3-Experiment Report (Drive-JEPA 32 Proposals)",
        "",
        f"- **Evaluated consecutive tokens:** `{e1['n_eval_tokens']}`",
        "",
        "## Experiment 1: Oracle-32 Proposal Headroom",
        "",
        "| Policy | EPDMS | NC | DAC | TTC | EP | EC |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `drivejepa_base` | {e1['base']['EPDMS']*100:.2f} | {e1['base']['NC']*100:.2f} | {e1['base']['DAC']*100:.2f} | {e1['base']['TTC']*100:.2f} | {e1['base']['EP']*100:.2f} | {e1['base']['EC']*100:.2f} |",
        f"| `oracle_32` | {e1['oracle_32']['EPDMS']*100:.2f} | {e1['oracle_32']['NC']*100:.2f} | {e1['oracle_32']['DAC']*100:.2f} | {e1['oracle_32']['TTC']*100:.2f} | {e1['oracle_32']['EP']*100:.2f} | {e1['oracle_32']['EC']*100:.2f} |",
        "",
        f"- Base NC failures: `{fh['n_base_nc_fail']}` -> fixable within 32 proposals (NC=1 & DAC=1): `{fh['pct_nc_fail_fixable_safe']*100:.1f}%`",
        f"- Base DAC failures: `{fh['n_base_dac_fail']}` -> fixable within 32 proposals (NC=1 & DAC=1): `{fh['pct_dac_fail_fixable_safe']*100:.1f}%`",
        f"- Base NC|DAC failures: `{fh['n_base_nc_or_dac_fail']}` -> fixable safe: `{fh['pct_fail_fixable_safe']*100:.1f}%` | safe + progress: `{fh['pct_fail_fixable_safe_with_ep']*100:.1f}%`",
        "",
        "## Experiment 2: Scene-Matched 3D Geometry vs Controls (In-Sample Grid, Log-Clustered 95% CIs)",
        "",
        "| (w_obs, w_road) | chg% (Geo/Shuf/SlowR/SlowS) | %Shorter | Base | Scene-3D | Shuf-3D | Slow-R | Slow-S | Δ vs Base [CI] | Δ vs Shuf-3D [CI] | Δ vs Slow-R [CI] | Δ vs Slow-S [CI] | ΔDAC | ΔEC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|",
    ]
    for r in report["exp2_grid"]:
        db = r["geo_vs_base"]["EPDMS"]
        ds = r["geo_vs_shuffled_3d"]["EPDMS"]
        dr = r["geo_vs_slowdown_rand"]["EPDMS"]
        dl = r["geo_vs_slowdown_same"]["EPDMS"]
        lines.append(
            f"| ({r['w_obs']:.2f}, {r['w_road']:.3f}) | "
            f"{r['geo_change_rate']*100:.1f}/{r['shuf_change_rate']*100:.1f}/{r['slowdown_rand_change_rate']*100:.1f}/{r['slowdown_same_change_rate']*100:.1f}% | "
            f"{r['pct_geo_interventions_with_shorter_cand']*100:.1f}% | "
            f"{e1['base']['EPDMS']*100:.2f} | {r['geo']['EPDMS']*100:.2f} | "
            f"{r['shuffled_3d']['EPDMS']*100:.2f} | {r['slowdown_rand']['EPDMS']*100:.2f} | {r['slowdown_same']['EPDMS']*100:.2f} | "
            f"{db['delta_mean']*100:+.2f} [{db['ci95'][0]*100:+.2f}, {db['ci95'][1]*100:+.2f}] | "
            f"{ds['delta_mean']*100:+.2f} [{ds['ci95'][0]*100:+.2f}, {ds['ci95'][1]*100:+.2f}] | "
            f"{dr['delta_mean']*100:+.2f} [{dr['ci95'][0]*100:+.2f}, {dr['ci95'][1]*100:+.2f}] | "
            f"{dl['delta_mean']*100:+.2f} [{dl['ci95'][0]*100:+.2f}, {dl['ci95'][1]*100:+.2f}] | "
            f"{r['geo_vs_base']['DAC']['delta_mean']*100:+.2f} | {r['geo_vs_base']['EC']['delta_mean']*100:+.2f} |"
        )
    oof = report["oof_eval"]
    sc = report["selected_config"]
    odb = oof["geo_vs_base"]["EPDMS"]
    ods = oof["geo_vs_shuffled_3d"]["EPDMS"]
    odr = oof["geo_vs_slowdown_rand"]["EPDMS"]
    odl = oof["geo_vs_slowdown_same"]["EPDMS"]
    lines.extend(
        [
            "",
            f"## Out-of-Fold Cross-Log Selection ({oof['n_folds']}-fold OOF)",
            "",
            f"- Realized OOF intervention rates: `geo={oof['geo_change_rate']*100:.1f}%`, `shuf={oof['shuf_change_rate']*100:.1f}%`, `slow_rand={oof['slowdown_rand_change_rate']*100:.1f}%`, `slow_same={oof['slowdown_same_change_rate']*100:.1f}%` (`{oof['pct_geo_interventions_with_shorter_cand']*100:.1f}%` of geo interventions had a shorter candidate)",
            f"- OOF EPDMS: `Scene-3D={oof['geo']['EPDMS']*100:.2f}` | `Base={e1['base']['EPDMS']*100:.2f}` | `Shuf-3D={oof['shuffled_3d']['EPDMS']*100:.2f}` | `Slow-R={oof['slowdown_rand']['EPDMS']*100:.2f}` | `Slow-S={oof['slowdown_same']['EPDMS']*100:.2f}`",
            f"- OOF Δ vs Base: `{odb['delta_mean']*100:+.2f} [{odb['ci95'][0]*100:+.2f}, {odb['ci95'][1]*100:+.2f}]` | Δ vs Shuf-3D: `{ods['delta_mean']*100:+.2f} [{ods['ci95'][0]*100:+.2f}, {ods['ci95'][1]*100:+.2f}]`",
            f"- OOF Δ vs Slow-R: `{odr['delta_mean']*100:+.2f} [{odr['ci95'][0]*100:+.2f}, {odr['ci95'][1]*100:+.2f}]` | Δ vs Slow-S: `{odl['delta_mean']*100:+.2f} [{odl['ci95'][0]*100:+.2f}, {odl['ci95'][1]*100:+.2f}]`",
            f"- OOF ΔDAC: `{oof['geo_vs_base']['DAC']['delta_mean']*100:+.2f}` | OOF ΔEC: `{oof['geo_vs_base']['EC']['delta_mean']*100:+.2f}`",
            "",
            f"## Verdict: **{sc['verdict']}** (full-dev descriptive `(w_obs={sc['w_obs']}, w_road={sc['w_road']})`; gated on {oof['n_folds']}-fold OOF CIs, requires >={MIN_LOGS_FOR_CONFIRMED_GO} logs for CONFIRMED_GO)",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 1 & 2 on navtrain_dev for Drive-JEPA 32 proposals")
    parser.add_argument("--config", type=str, default="configs/navsim_v2.yaml")
    parser.add_argument("--dev-split-json", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--proposals-pkl", type=str, required=True)
    parser.add_argument("--bev-cache-dir", type=str, required=True)
    parser.add_argument("--metric-cache-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GeoVerifyConfig.from_yaml(args.config)
    dev_meta = json.loads(Path(args.dev_split_json).read_text(encoding="utf-8"))
    manifest: List[dict] = _torch_load_cpu(Path(args.manifest))
    props_raw = pickle.loads(Path(args.proposals_pkl).read_bytes())["first_stage"]
    bev_lookup = _load_bev_t0_lookup(Path(args.bev_cache_dir))

    all_tokens = [str(it["token"]) for it in manifest]
    tok_to_idx = {t: i for i, t in enumerate(all_tokens)}
    log_names = [str(dev_meta["token_to_log"][t]) for t in all_tokens]
    speeds = np.array([float(np.linalg.norm(it["ego_kin"][-1, :2])) for it in manifest], dtype=np.float32)

    proposals = np.stack([props_raw[t]["proposals"] for t in all_tokens], axis=0).astype(np.float32)
    pdm_scores = np.stack([props_raw[t]["pdm_score"] for t in all_tokens], axis=0).astype(np.float32)

    token_to_prev: Dict[str, str] = dev_meta["token_to_prev"]
    eval_indices_list, prev_indices_list, eval_log_ids = [], [], []
    for t in dev_meta["eval_tokens"]:
        p = token_to_prev.get(t)
        if t in tok_to_idx and p in tok_to_idx:
            eval_indices_list.append(tok_to_idx[t])
            prev_indices_list.append(tok_to_idx[p])
            eval_log_ids.append(dev_meta["token_to_log"][t])

    eval_indices = np.asarray(eval_indices_list, dtype=np.int64)
    prev_indices = np.asarray(prev_indices_list, dtype=np.int64)

    # Stage A: Batched official NAVSIM PDM scoring on all 32 proposals
    metrics_8, sim_states = _score_all_proposals_in_navsim(
        all_tokens=all_tokens,
        proposals=proposals,
        metric_cache_path=Path(args.metric_cache_path),
        cache_out_path=out_dir / "proposal_scores_cache.pkl",
    )

    # Compute 3D energies for scene-matched & speed-matched cross-log shuffled BEVs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    H = cfg.encoder.future_horizon
    verifier = GeoEnergyVerifier4D(cfg.bev, cfg.model, visual_dim=cfg.encoder.visual_dim, horizon=H).to(device)
    verifier.eval()

    perm = select_speed_matched_cross_log_permutation(speeds, log_names, k_pool=5, seed=0)
    n_all = len(all_tokens)
    e_obs = np.zeros((n_all, proposals.shape[1]), dtype=np.float32)
    e_road = np.zeros((n_all, proposals.shape[1]), dtype=np.float32)
    e_obs_shuf = np.zeros((n_all, proposals.shape[1]), dtype=np.float32)
    e_road_shuf = np.zeros((n_all, proposals.shape[1]), dtype=np.float32)

    bs = 64
    with torch.inference_mode():
        for b0 in range(0, n_all, bs):
            b1 = min(b0 + bs, n_all)
            props_t = torch.from_numpy(proposals[b0:b1]).to(device)
            bev_matched = torch.stack(
                [bev_lookup[all_tokens[idx]].to(dtype=torch.float32) / 255.0 for idx in range(b0, b1)],
                dim=0,
            ).to(device).unsqueeze(1).expand(-1, H, 2, cfg.bev.nx, cfg.bev.ny)
            bev_shuf = torch.stack(
                [bev_lookup[all_tokens[int(perm[idx])]].to(dtype=torch.float32) / 255.0 for idx in range(b0, b1)],
                dim=0,
            ).to(device).unsqueeze(1).expand(-1, H, 2, cfg.bev.nx, cfg.bev.ny)

            eo, er = verifier.compute_4d_physics_energy(props_t, bev_matched)
            eos, ers = verifier.compute_4d_physics_energy(props_t, bev_shuf)
            e_obs[b0:b1] = eo.cpu().numpy()
            e_road[b0:b1] = er.cpu().numpy()
            e_obs_shuf[b0:b1] = eos.cpu().numpy()
            e_road_shuf[b0:b1] = ers.cpu().numpy()

    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
        ego_is_two_frame_extended_comfort,
    )

    report = evaluate_proposal_experiments(
        pdm_scores=pdm_scores,
        proposals=proposals,
        metrics_8=metrics_8,
        e_obs=e_obs,
        e_road=e_road,
        e_obs_shuf=e_obs_shuf,
        e_road_shuf=e_road_shuf,
        eval_indices=eval_indices,
        prev_indices=prev_indices,
        eval_log_ids=eval_log_ids,
        sim_states=sim_states,
        comfort_fn=ego_is_two_frame_extended_comfort,
        n_boot=args.n_boot,
        seed=0,
    )

    json_p = out_dir / "navtrain_dev_report.json"
    md_p = out_dir / "navtrain_dev_report.md"
    json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = _format_markdown_report(report)
    md_p.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
