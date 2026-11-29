"""Runner for official NAVSIM v2 (navtest / navhard_two_stage) evaluation via run_pdm_score.py."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def print_setup_instructions() -> None:
    print(
        "\n[navsim] Environment variables required for NAVSIM v2 evaluation:\n"
        "  export NAVSIM_DEVKIT_ROOT=/path/to/navsim\n"
        "  export OPENSCENE_DATA_ROOT=/path/to/openscene_data\n"
        "  export NAVSIM_EXP_ROOT=/path/to/navsim_exp\n\n"
        "Download navhard_two_stage (~40 GB) from OpenDriveLab HuggingFace / GitHub:\n"
        "  git clone https://github.com/autonomousvision/navsim.git\n"
        "  # Follow navsim/docs/install.md & download navhard_two_stage sensors + scene pickles.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GeoVerify4DNavsimAgent on NAVSIM v2")
    parser.add_argument("--split", type=str, default="navhard_two_stage", choices=["mini", "navtest", "navhard_two_stage"])
    parser.add_argument("--checkpoint", type=str, default="checkpoints/geoverify4d_h8.pt")
    parser.add_argument("--worker", type=str, default="single_machine_thread_pool")
    parser.add_argument("--experiment-name", type=str, default="geoverify4d_navhard")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    devkit_root = os.environ.get("NAVSIM_DEVKIT_ROOT")
    if not devkit_root or not Path(devkit_root).exists():
        print("[error] NAVSIM_DEVKIT_ROOT is not set or does not exist.")
        print_setup_instructions()
        sys.exit(1)

    devkit_path = Path(devkit_root)
    pdm_script = devkit_path / "navsim" / "planning" / "script" / "run_pdm_score.py"
    if not pdm_script.exists():
        print(f"[error] Could not find {pdm_script}")
        sys.exit(1)

    # Register our Hydra agent config into NAVSIM's config tree
    repo_root = Path(__file__).resolve().parents[1]
    src_hydra = repo_root / "configs" / "hydra" / "agent" / "geoverify4d_agent.yaml"
    dst_hydra = devkit_path / "navsim" / "planning" / "script" / "config" / "common" / "agent" / "geoverify4d_agent.yaml"
    dst_hydra.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_hydra, dst_hydra)

    cmd = [
        sys.executable,
        str(pdm_script),
        f"train_test_split={args.split}",
        "agent=geoverify4d_agent",
        f"agent.checkpoint_path={Path(args.checkpoint).resolve()}",
        f"agent.config_path={(repo_root / 'configs' / 'navsim_v2.yaml').resolve()}",
        f"worker={args.worker}",
        f"experiment_name={args.experiment_name}",
    ]
    print("[navsim] Running:", " ".join(cmd))
    if args.dry_run:
        return
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
