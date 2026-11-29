"""Phase 3 (runs inside micromamba 'navsim' Py3.9 env): wrap poses into official submission.pkl & compute navhard EPDMS."""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
from navsim.common.dataclasses import Trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

VARIANTS = ["ltf_base", "ltf_vjepa2d", "ltf_static3d", "ltf_geoverify4d"]


def _wrap_submission(poses_dict: dict, variant_name: str, out_pkl: Path) -> None:
    ts = TrajectorySampling(time_horizon=4, interval_length=0.5)
    first_stage = {tok: Trajectory(p, ts) for tok, p in poses_dict["first_stage"].items()}
    second_stage = {tok: Trajectory(p, ts) for tok, p in poses_dict["second_stage"].items()}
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
        with open(poses_p, "rb") as f:
            poses_dict = pickle.load(f)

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
        ]
        print(f"\n=== Scoring {variant} ===")
        subprocess.check_call(cmd)

        csv_candidates = sorted(glob.glob(str(exp_root / exp_name / "**" / "*.csv"), recursive=True))
        if csv_candidates:
            df = pd.read_csv(csv_candidates[-1])
            row = {"variant": variant}
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    row[col] = float(df[col].mean())
            summary_rows.append(row)

    if summary_rows:
        cols = [
            c
            for c in [
                "variant",
                "score",
                "epdms",
                "no_at_fault_collisions",
                "drivable_area_compliance",
                "time_to_collision_within_bound",
                "ego_progress",
                "driving_direction_compliance",
                "lane_keeping",
                "history_comfort",
                "extended_comfort",
            ]
            if any(c in r for r in summary_rows)
        ]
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
