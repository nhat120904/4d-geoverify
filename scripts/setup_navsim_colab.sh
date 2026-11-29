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
if [ -d "/content/drive/MyDrive" ]; then
  DEFAULT_PERSIST="/content/drive/MyDrive/4D-GeoVerify/navsim_archives"
else
  DEFAULT_PERSIST="${NAVSIM_WORKSPACE}/archives"
fi
PERSIST_ARCHIVES_DIR="${PERSIST_ARCHIVES_DIR:-${DEFAULT_PERSIST}}"

mkdir -p "${NAVSIM_WORKSPACE}" "${DATASET_DIR}" "${EXP_DIR}" "${REPO_ROOT}/checkpoints" "${PERSIST_ARCHIVES_DIR}"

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

echo "=== [3/5] Downloading/Restoring nuPlan Maps (~1.5 GB) via ${PERSIST_ARCHIVES_DIR} ==="
MAPS_ZIP="${PERSIST_ARCHIVES_DIR}/nuplan-maps-v1.1.zip"
if [ ! -f "${MAPS_ZIP}" ]; then
  wget -c -O "${MAPS_ZIP}" "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip"
fi
if [ ! -d "${DATASET_DIR}/maps" ]; then
  mkdir -p "${DATASET_DIR}/_tmp_maps"
  unzip -q "${MAPS_ZIP}" -d "${DATASET_DIR}/_tmp_maps"
  mv "${DATASET_DIR}/_tmp_maps/nuplan-maps-v1.0" "${DATASET_DIR}/maps"
  rm -rf "${DATASET_DIR}/_tmp_maps"
else
  echo "[skip] Maps already extracted at ${DATASET_DIR}/maps"
fi

echo "=== [4/5] Downloading/Restoring navhard_two_stage (~39 GB) via ${PERSIST_ARCHIVES_DIR} ==="
NAVHARD_DIR="${DATASET_DIR}/navhard_two_stage"
mkdir -p "${NAVHARD_DIR}"
for fname in \
  navsim_v2.2_navhard_two_stage_curr_sensors.tar.gz \
  navsim_v2.2_navhard_two_stage_hist_sensors.tar.gz \
  navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz; do
  ARCHIVE_P="${PERSIST_ARCHIVES_DIR}/${fname}"
  if [ ! -f "${ARCHIVE_P}" ]; then
    wget -c -O "${ARCHIVE_P}" "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim-v2/${fname}"
  else
    echo "[drive-hit] Reusing persisted archive ${ARCHIVE_P}"
  fi
done

if [ ! -d "${NAVHARD_DIR}/synthetic_scene_pickles" ] || [ ! -d "${NAVHARD_DIR}/sensor_blobs" ]; then
  for fname in \
    navsim_v2.2_navhard_two_stage_curr_sensors.tar.gz \
    navsim_v2.2_navhard_two_stage_hist_sensors.tar.gz \
    navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz; do
    echo "Extracting ${fname} -> ${NAVHARD_DIR} ..."
    tar -xzf "${PERSIST_ARCHIVES_DIR}/${fname}" -C "${NAVHARD_DIR}"
  done
else
  echo "[skip] navhard_two_stage already extracted at ${NAVHARD_DIR}"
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
