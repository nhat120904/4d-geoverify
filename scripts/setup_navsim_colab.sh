#!/usr/bin/env bash
set -euo pipefail

# One-click NAVSIM v2 + navhard_two_stage + Latent TransFuser (LTF) setup for Colab Pro L4 / Linux GPU.
# Creates an isolated Python 3.9 micromamba environment ("navsim") so nuplan-devkit & torch==2.0.1
# never conflict with Colab's PyTorch 2.x + V-JEPA 2 environment.

NAVSIM_WORKSPACE="${NAVSIM_WORKSPACE:-/content/navsim_workspace}"
DATASET_DIR="${NAVSIM_WORKSPACE}/dataset"
NAVSIM_DIR="${NAVSIM_WORKSPACE}/navsim"
EXP_DIR="${NAVSIM_WORKSPACE}/exp"
MAMBA_ROOT="${MAMBA_ROOT:-/content/micromamba}"
MAMBA_BIN="${MAMBA_ROOT}/bin/micromamba"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "${NAVSIM_WORKSPACE}" "${DATASET_DIR}" "${EXP_DIR}" "${REPO_ROOT}/checkpoints"

echo "=== [1/5] Installing micromamba & isolated Python 3.9 'navsim' env ==="
if [ ! -x "${MAMBA_BIN}" ]; then
  mkdir -p "${MAMBA_ROOT}/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${MAMBA_ROOT}" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT}"

if [ ! -d "${MAMBA_ROOT}/envs/navsim" ]; then
  "${MAMBA_BIN}" create -y -n navsim -c conda-forge python=3.9 pip=23.3.1 git
fi

echo "=== [2/5] Cloning & installing autonomousvision/navsim ==="
if [ ! -d "${NAVSIM_DIR}/.git" ]; then
  git clone https://github.com/autonomousvision/navsim.git "${NAVSIM_DIR}"
fi
"${MAMBA_BIN}" run -n navsim pip install -q --upgrade pip
"${MAMBA_BIN}" run -n navsim pip install -q -r "${NAVSIM_DIR}/requirements.txt"
"${MAMBA_BIN}" run -n navsim pip install -q -e "${NAVSIM_DIR}" huggingface_hub

echo "=== [3/5] Downloading nuPlan Maps (~1.5 GB) ==="
if [ ! -d "${DATASET_DIR}/maps" ]; then
  mkdir -p "${DATASET_DIR}/_tmp_maps"
  (
    cd "${DATASET_DIR}/_tmp_maps"
    bash "${NAVSIM_DIR}/download/download_maps.sh"
    mv maps "${DATASET_DIR}/maps"
  )
  rm -rf "${DATASET_DIR}/_tmp_maps"
else
  echo "[skip] Maps already exist at ${DATASET_DIR}/maps"
fi

echo "=== [4/5] Downloading navhard_two_stage (~39 GB from OpenDriveLab/OpenScene) ==="
NAVHARD_DIR="${DATASET_DIR}/navhard_two_stage"
if [ ! -d "${NAVHARD_DIR}/synthetic_scene_pickles" ] || [ ! -d "${NAVHARD_DIR}/sensor_blobs" ]; then
  mkdir -p "${NAVHARD_DIR}"
  (
    cd "${NAVHARD_DIR}"
    bash "${NAVSIM_DIR}/download/download_navhard_two_stage.sh"
  )
else
  echo "[skip] navhard_two_stage already exists at ${NAVHARD_DIR}"
fi

# Ensure navsim_logs/test and sensor_blobs/test resolve cleanly if openscene test split isn't separately downloaded
mkdir -p "${DATASET_DIR}/navsim_logs" "${DATASET_DIR}/sensor_blobs"
if [ -d "${NAVHARD_DIR}/openscene_meta_datas" ] && [ ! -e "${DATASET_DIR}/navsim_logs/test" ]; then
  ln -sfn "${NAVHARD_DIR}/openscene_meta_datas" "${DATASET_DIR}/navsim_logs/test"
fi
if [ -d "${NAVHARD_DIR}/sensor_blobs" ] && [ ! -e "${DATASET_DIR}/sensor_blobs/test" ]; then
  ln -sfn "${NAVHARD_DIR}/sensor_blobs" "${DATASET_DIR}/sensor_blobs/test"
fi

echo "=== [5/5] Downloading official Latent TransFuser (LTF, camera-only) checkpoint ==="
if [ ! -f "${REPO_ROOT}/checkpoints/ltf_seed_0.ckpt" ]; then
  "${MAMBA_BIN}" run -n navsim python -c "
from huggingface_hub import hf_hub_download
import shutil
p = hf_hub_download('autonomousvision/navsim_baselines', 'ltf/ltf_seed_0.ckpt')
shutil.copy2(p, '${REPO_ROOT}/checkpoints/ltf_seed_0.ckpt')
print('Saved LTF checkpoint to ${REPO_ROOT}/checkpoints/ltf_seed_0.ckpt')
"
else
  echo "[skip] LTF checkpoint already exists at ${REPO_ROOT}/checkpoints/ltf_seed_0.ckpt"
fi

echo "=== Verifying navsim import ==="
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="${DATASET_DIR}/maps"
export NAVSIM_EXP_ROOT="${EXP_DIR}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DIR}"
export OPENSCENE_DATA_ROOT="${DATASET_DIR}"

"${MAMBA_BIN}" run -n navsim python -c "import navsim; from navsim.agents.transfuser.transfuser_agent import TransfuserAgent; print('NAVSIM ready:', navsim.__file__)"
echo ""
echo "Export these in your shell/notebook before Phase 1 & Phase 3:"
echo "  export NUPLAN_MAP_VERSION=nuplan-maps-v1.0"
echo "  export NUPLAN_MAPS_ROOT=${DATASET_DIR}/maps"
echo "  export NAVSIM_EXP_ROOT=${EXP_DIR}"
echo "  export NAVSIM_DEVKIT_ROOT=${NAVSIM_DIR}"
echo "  export OPENSCENE_DATA_ROOT=${DATASET_DIR}"
