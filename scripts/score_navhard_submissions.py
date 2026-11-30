"""Phase 3 (runs inside micromamba 'navsim' Py3.9 env): wrap poses into official submission.pkl & compute parallel navhard EPDMS."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import pickle
import traceback
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from navsim.common.dataclasses import Trajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
except ImportError:
    Trajectory = None
    TrajectorySampling = None

VARIANTS = [
    "ltf_base",
    "ltf_vjepa2d",
    "ltf_static3d",
    "ltf_geoverify4d_dec",
    "ltf_geoverify4d_novjepa",
    "ltf_geoverify4d",
]

_WORKER_STATE: Dict[str, Any] = {}


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Allow NumPy 1.x (navsim Py3.9 env) to load arrays pickled by NumPy 2.x (`numpy._core`)."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "numpy._core" or module.startswith("numpy._core."):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_poses_pickle(path: Path) -> dict:
    """Load a `poses_*.pkl` file across NumPy 1.x and 2.x environments."""
    with open(path, "rb") as f:
        return _NumpyCompatUnpickler(f).load()


def _to_finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def parse_navsim_score_rows(rows: List[Dict[str, Any]], variant: str) -> Dict[str, object]:
    """Parse official NAVSIM v2 summary rows (`extended_pdm_score_*`) or fallback to numeric means."""
    result: Dict[str, object] = {"variant": variant}
    if not rows:
        return result

    by_token = {str(r.get("token", "")): r for r in rows if r.get("token") is not None}
    if "extended_pdm_score_combined" in by_token:
        comb_row = by_token["extended_pdm_score_combined"]
        for col, raw in comb_row.items():
            if not col or col in {"token", "valid"}:
                continue
            val = _to_finite_float(raw)
            if val is not None:
                result[col] = val
        if "score" in result:
            result["epdms"] = result["score"]
        st1 = by_token.get("extended_pdm_score_stage_one")
        if st1 is not None:
            v1 = _to_finite_float(st1.get("score"))
            if v1 is not None:
                result["epdms_stage1"] = v1
        st2 = by_token.get("extended_pdm_score_stage_two")
        if st2 is not None:
            v2 = _to_finite_float(st2.get("score"))
            if v2 is not None:
                result["epdms_stage2"] = v2
        return result

    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for r in rows:
        for col, raw in r.items():
            if not col or col in {"token", "valid"}:
                continue
            val = _to_finite_float(raw)
            if val is not None:
                sums[col] = sums.get(col, 0.0) + val
                counts[col] = counts.get(col, 0) + 1
    for col, total in sums.items():
        result[col] = total / counts[col]
    return result


def parse_navsim_score_csv(csv_path: Path, variant: str) -> Dict[str, object]:
    """Read a NAVSIM `run_pdm_score_from_submission.py` CSV file and summarize its scores."""
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return parse_navsim_score_rows(rows, variant)


def _wrap_submission(poses_dict: dict, variant_name: str, out_pkl: Path) -> None:
    if Trajectory is None or TrajectorySampling is None:
        raise RuntimeError("score_navhard_submissions.py must be executed inside the micromamba 'navsim' env.")
    ts = TrajectorySampling(time_horizon=4, interval_length=0.5)
    first_stage = {tok: Trajectory(np.asarray(p, dtype=np.float32), ts) for tok, p in poses_dict["first_stage"].items()}
    second_stage = {tok: Trajectory(np.asarray(p, dtype=np.float32), ts) for tok, p in poses_dict["second_stage"].items()}
    sub = {
        "team_name": variant_name,
        "authors": "research",
        "email": "research@example.com",
        "institution": "research",
        "country / region": "VN",
        "first_stage_predictions": [first_stage],
        "second_stage_predictions": [second_stage],
    }
    with open(out_pkl, "wb") as f:
        pickle.dump(sub, f)


def _init_score_worker(cfg_yaml: str, metric_cache_path: str) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    from hydra.utils import instantiate
    from navsim.common.dataloader import MetricCacheLoader
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(cfg_yaml)
    simulator = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    traffic_policy = instantiate(cfg.traffic_agents_policy_reactive, simulator.proposal_sampling)
    loader = MetricCacheLoader(Path(metric_cache_path))

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "simulator": simulator,
            "scorer": scorer,
            "traffic_policy": traffic_policy,
            "loader": loader,
            "ts": TrajectorySampling(time_horizon=4, interval_length=0.5),
        }
    )


def _score_single_token(task: Tuple[str, np.ndarray]):
    import pandas as pd
    from navsim.common.dataclasses import PDMResults, Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses

    token, poses = task
    state = _WORKER_STATE
    simulator = state["simulator"]
    scorer = state["scorer"]
    traffic_policy = state["traffic_policy"]
    loader = state["loader"]
    ts = state["ts"]

    try:
        metric_cache = loader.get_from_token(token)
        trajectory = Trajectory(np.asarray(poses, dtype=np.float32), ts)
        score_row, ego_simulated_states = pdm_score(
            metric_cache=metric_cache,
            model_trajectory=trajectory,
            future_sampling=simulator.proposal_sampling,
            simulator=simulator,
            scorer=scorer,
            traffic_agents_policy=traffic_policy,
        )
        score_row["valid"] = True
        score_row["log_name"] = metric_cache.log_name
        score_row["frame_type"] = metric_cache.scene_type
        score_row["start_time"] = metric_cache.timepoint.time_s
        end_pose = StateSE2(
            x=float(trajectory.poses[-1, 0]),
            y=float(trajectory.poses[-1, 1]),
            heading=float(trajectory.poses[-1, 2]),
        )
        absolute_endpoint = relative_to_absolute_poses(metric_cache.ego_state.rear_axle, [end_pose])[0]
        score_row["endpoint_x"] = absolute_endpoint.x
        score_row["endpoint_y"] = absolute_endpoint.y
        score_row["start_point_x"] = metric_cache.ego_state.rear_axle.x
        score_row["start_point_y"] = metric_cache.ego_state.rear_axle.y
        score_row["ego_simulated_states"] = [ego_simulated_states]
    except Exception:
        traceback.print_exc()
        score_row = pd.DataFrame([PDMResults.get_empty_results()])
        score_row["valid"] = False
    score_row["token"] = token
    return score_row


def _aggregate_navsim_scores(cfg: Any, score_rows: List[Any], first_stage_tokens: set):
    import pandas as pd
    from hydra.utils import instantiate
    from navsim.common.dataclasses import PDMResults
    from navsim.common.enums import SceneFrameType
    from navsim.planning.script.run_pdm_score_from_submission import (
        calculate_individual_mapping_scores,
        compute_final_scores,
        create_scene_aggregators,
    )

    pdm_score_df = pd.concat(score_rows)
    raw_mapping = cfg.train_test_split.reactive_all_mapping
    all_mappings: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for orig_token, prev_token, two_stage_pairs in raw_mapping:
        if prev_token in first_stage_tokens or orig_token in first_stage_tokens:
            all_mappings[(orig_token, prev_token)] = [tuple(pair) for pair in two_stage_pairs]

    try:
        pdm_score_df = create_scene_aggregators(
            all_mappings,
            pdm_score_df,
            instantiate(cfg.simulator.proposal_sampling),
        )
        pdm_score_df = compute_final_scores(pdm_score_df)
        pseudo_closed_loop_valid = True
    except Exception:
        traceback.print_exc()
        pdm_score_df["weight"] = 1.0
        pseudo_closed_loop_valid = False

    score_cols = [
        c
        for c in pdm_score_df.columns
        if (
            (any(score.name in c for score in fields(PDMResults)) or c == "two_frame_extended_comfort" or c == "score")
            and c != "pdm_score"
        )
    ]

    pcl_group_score, pcl_stage1_score, pcl_stage2_score = calculate_individual_mapping_scores(
        pdm_score_df[score_cols + ["token", "weight"]], all_mappings
    )

    for col in score_cols:
        stage_one_mask = pdm_score_df["frame_type"] == SceneFrameType.ORIGINAL
        stage_two_mask = pdm_score_df["frame_type"] == SceneFrameType.SYNTHETIC
        pdm_score_df.loc[stage_one_mask, f"{col}_stage_one"] = pdm_score_df.loc[stage_one_mask, col]
        pdm_score_df.loc[stage_two_mask, f"{col}_stage_two"] = pdm_score_df.loc[stage_two_mask, col]

    pdm_score_df.drop(columns=score_cols, inplace=True)
    pdm_score_df["score"] = pdm_score_df["score_stage_one"].combine_first(pdm_score_df["score_stage_two"])
    pdm_score_df.drop(columns=["score_stage_one", "score_stage_two"], inplace=True)

    stage1_cols = [f"{col}_stage_one" for col in score_cols if col != "score"]
    stage2_cols = [f"{col}_stage_two" for col in score_cols if col != "score"]
    score_cols = stage1_cols + stage2_cols + ["score"]
    pdm_score_df = pdm_score_df[["token", "valid"] + score_cols]

    summary_rows = []

    stage1_row = pd.Series(index=pdm_score_df.columns, dtype=object)
    stage1_row["token"] = "extended_pdm_score_stage_one"
    stage1_row["valid"] = pseudo_closed_loop_valid
    stage1_row["score"] = pcl_stage1_score.get("score", np.nan)
    for col in pcl_stage1_score.index:
        if col not in ["token", "valid", "score"]:
            stage1_row[f"{col}_stage_one"] = pcl_stage1_score[col]
    summary_rows.append(stage1_row)

    stage2_row = pd.Series(index=pdm_score_df.columns, dtype=object)
    stage2_row["token"] = "extended_pdm_score_stage_two"
    stage2_row["valid"] = pseudo_closed_loop_valid
    stage2_row["score"] = pcl_stage2_score.get("score", np.nan)
    for col in pcl_stage2_score.index:
        if col not in ["token", "valid", "score"]:
            stage2_row[f"{col}_stage_two"] = pcl_stage2_score[col]
    summary_rows.append(stage2_row)

    combined_row = pd.Series(index=pdm_score_df.columns, dtype=object)
    combined_row["token"] = "extended_pdm_score_combined"
    combined_row["valid"] = pseudo_closed_loop_valid
    combined_row["score"] = pcl_group_score["score"]
    for col in pcl_stage1_score.index:
        if col not in ["token", "valid", "score"]:
            combined_row[f"{col}_stage_one"] = pcl_stage1_score[col]
    for col in pcl_stage2_score.index:
        if col not in ["token", "valid", "score"]:
            combined_row[f"{col}_stage_two"] = pcl_stage2_score[col]
    summary_rows.append(combined_row)

    return pd.concat([pdm_score_df, pd.DataFrame(summary_rows)], ignore_index=True)


def _write_summary_outputs(summary_rows: List[Dict[str, object]], work_dir: Path) -> None:
    if not summary_rows:
        return
    preferred_cols = [
        "variant",
        "epdms",
        "epdms_stage1",
        "epdms_stage2",
        "score",
        "no_at_fault_collisions_stage_one",
        "no_at_fault_collisions_stage_two",
        "drivable_area_compliance_stage_one",
        "drivable_area_compliance_stage_two",
        "time_to_collision_within_bound_stage_one",
        "time_to_collision_within_bound_stage_two",
        "ego_progress_stage_one",
        "ego_progress_stage_two",
        "no_at_fault_collisions",
        "drivable_area_compliance",
        "time_to_collision_within_bound",
        "ego_progress",
        "driving_direction_compliance",
        "lane_keeping",
        "history_comfort",
        "extended_comfort",
    ]
    cols = [c for c in preferred_cols if any(c in r for r in summary_rows)]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] + ["---:" for _ in cols[1:]]) + " |",
    ]
    for r in summary_rows:
        vals = [str(r[cols[0]])] + [f"{r.get(c, 0.0):.4f}" for c in cols[1:]]
        lines.append("| " + " | ".join(vals) + " |")
    md = "\n".join(lines)
    print("\n" + md + "\n", flush=True)
    (work_dir / "navhard_ablation_table.md").write_text(md + "\n", encoding="utf-8")
    with open(work_dir / "navhard_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score navhard_two_stage submission pickles using parallel NAVSIM v2 evaluator")
    parser.add_argument("--work-dir", type=str, default="outputs/navhard")
    parser.add_argument("--metric-cache-path", type=str, default=None)
    parser.add_argument("--split", type=str, default="navhard_two_stage")
    parser.add_argument("--variants", nargs="*", default=None, help="Optional subset of variants to score")
    parser.add_argument("--num-workers", type=int, default=min(12, os.cpu_count() or 2))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from tqdm import tqdm

    devkit_root = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
    data_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    exp_root = Path(os.environ["NAVSIM_EXP_ROOT"])
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    metric_cache = args.metric_cache_path or str(exp_root / f"{args.split}_metric_cache")
    cfg_dir = str(devkit_root / "navsim" / "planning" / "script" / "config" / "pdm_scoring")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(
            config_name="default_run_pdm_score_from_submission",
            overrides=[
                f"train_test_split={args.split}",
                f"submission_file_path={(work_dir / 'submission_ltf_base.pkl').resolve()}",
                f"metric_cache_path={metric_cache}",
                f"synthetic_sensor_path={data_root / 'navhard_two_stage' / 'sensor_blobs'}",
                f"synthetic_scenes_path={data_root / 'navhard_two_stage' / 'synthetic_scene_pickles'}",
                "experiment_name=parallel_navhard_scoring",
            ],
        )
    worker_cfg_yaml = OmegaConf.to_yaml(
        {
            "simulator": OmegaConf.to_container(cfg.simulator, resolve=True),
            "scorer": OmegaConf.to_container(cfg.scorer, resolve=True),
            "traffic_agents_policy_reactive": OmegaConf.to_container(
                cfg.traffic_agents_policy.reactive, resolve=True
            ),
        }
    )

    summary_rows: List[Dict[str, object]] = []
    pending_variants: List[Tuple[str, dict]] = []
    cached_rows: Dict[str, Dict[str, object]] = {}

    if args.variants:
        variants = list(args.variants)
    else:
        variants = list(VARIANTS)
        for extra_p in sorted(work_dir.glob("poses_*.pkl")):
            v_name = extra_p.stem[len("poses_") :]
            if v_name not in variants:
                variants.append(v_name)

    for variant in variants:
        poses_p = work_dir / f"poses_{variant}.pkl"
        if not poses_p.exists():
            print(f"[skip] Missing {poses_p}")
            continue
        csv_p = work_dir / f"score_{variant}.csv"
        if csv_p.is_file() and not args.overwrite:
            print(f"[skip] Reusing existing {csv_p}")
            cached_rows[variant] = parse_navsim_score_csv(csv_p, variant)
            continue

        poses_dict = load_poses_pickle(poses_p)
        sub_p = (work_dir / f"submission_{variant}.pkl").resolve()
        if not sub_p.exists() or args.overwrite:
            _wrap_submission(poses_dict, variant, sub_p)
        pending_variants.append((variant, poses_dict))

    if pending_variants:
        workers = max(1, int(args.num_workers))
        print(f"[phase3] Scoring {len(pending_variants)} variants with {workers} CPU workers ...")
        pool = None
        if workers > 1:
            ctx = mp.get_context("spawn")
            pool = ctx.Pool(processes=workers, initializer=_init_score_worker, initargs=(worker_cfg_yaml, str(metric_cache)))
        else:
            _init_score_worker(worker_cfg_yaml, str(metric_cache))

        try:
            for variant, poses_dict in pending_variants:
                tasks: List[Tuple[str, np.ndarray]] = [
                    (tok, np.asarray(p, dtype=np.float32)) for tok, p in poses_dict["first_stage"].items()
                ] + [
                    (tok, np.asarray(p, dtype=np.float32)) for tok, p in poses_dict["second_stage"].items()
                ]
                print(f"\n=== Scoring {variant} ({len(tasks)} tokens @ {workers} workers) ===", flush=True)
                if pool is not None:
                    score_rows = list(tqdm(pool.imap_unordered(_score_single_token, tasks, chunksize=16), total=len(tasks), desc=variant))
                else:
                    score_rows = [_score_single_token(t) for t in tqdm(tasks, desc=variant)]

                pdm_df = _aggregate_navsim_scores(cfg, score_rows, set(poses_dict["first_stage"].keys()))
                csv_p = work_dir / f"score_{variant}.csv"
                tmp_csv = work_dir / f".score_{variant}.csv.tmp"
                pdm_df.to_csv(tmp_csv)
                os.replace(tmp_csv, csv_p)
                cached_rows[variant] = parse_navsim_score_csv(csv_p, variant)

                partial_rows = [cached_rows[v] for v in variants if v in cached_rows]
                _write_summary_outputs(partial_rows, work_dir)
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    summary_rows = [cached_rows[v] for v in variants if v in cached_rows]
    _write_summary_outputs(summary_rows, work_dir)


if __name__ == "__main__":
    main()
