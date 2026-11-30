"""Phase 3 (runs inside micromamba 'navsim' Py3.9 env): wrap poses into official submission.pkl & compute navhard EPDMS."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from navsim.common.dataclasses import Trajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
except ImportError:
    Trajectory = None
    TrajectorySampling = None

VARIANTS = ["ltf_base", "ltf_vjepa2d", "ltf_static3d", "ltf_geoverify4d"]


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Score navhard_two_stage submission pickles using official NAVSIM v2 evaluator")
    parser.add_argument("--work-dir", type=str, default="outputs/navhard")
    parser.add_argument("--metric-cache-path", type=str, default=None)
    parser.add_argument("--split", type=str, default="navhard_two_stage")
    parser.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 2))
    args = parser.parse_args()

    devkit_root = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
    data_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    exp_root = Path(os.environ["NAVSIM_EXP_ROOT"])
    work_dir = Path(args.work_dir)

    metric_cache = args.metric_cache_path or str(exp_root / f"{args.split}_metric_cache")
    eval_script = devkit_root / "navsim" / "planning" / "script" / "run_pdm_score_from_submission.py"

    summary_rows: List[Dict[str, object]] = []
    for variant in VARIANTS:
        poses_p = work_dir / f"poses_{variant}.pkl"
        if not poses_p.exists():
            print(f"[skip] Missing {poses_p}")
            continue
        poses_dict = load_poses_pickle(poses_p)

        sub_p = (work_dir / f"submission_{variant}.pkl").resolve()
        _wrap_submission(poses_dict, variant, sub_p)

        exp_name = f"score_{variant}"
        cmd = [
            sys.executable,
            str(eval_script),
            f"train_test_split={args.split}",
            f"submission_file_path={sub_p}",
            f"metric_cache_path={metric_cache}",
            f"synthetic_sensor_path={data_root / 'navhard_two_stage' / 'sensor_blobs'}",
            f"synthetic_scenes_path={data_root / 'navhard_two_stage' / 'synthetic_scene_pickles'}",
            f"experiment_name={exp_name}",
            "worker=single_machine_thread_pool",
            "worker.use_process_pool=True",
            f"worker.max_workers={args.num_workers}",
        ]
        print(f"\n=== Scoring {variant} ===")
        subprocess.check_call(cmd)

        csv_candidates = sorted(glob.glob(str(exp_root / exp_name / "**" / "*.csv"), recursive=True))
        if csv_candidates:
            summary_rows.append(parse_navsim_score_csv(Path(csv_candidates[-1]), variant))

    if summary_rows:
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
        print("\n" + md + "\n")
        (work_dir / "navhard_ablation_table.md").write_text(md + "\n", encoding="utf-8")
        with open(work_dir / "navhard_results.json", "w", encoding="utf-8") as f:
            json.dump(summary_rows, f, indent=2)


if __name__ == "__main__":
    main()
