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

echo "=== [1/6] Installing micromamba & isolated Python 3.9 'navsim' env ==="
if [ ! -x "${MAMBA_BIN}" ]; then
  mkdir -p "${MAMBA_ROOT}/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${MAMBA_ROOT}" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT}"

if [ ! -d "${MAMBA_ROOT}/envs/navsim" ]; then
  "${MAMBA_BIN}" create -y -n navsim -c conda-forge python=3.9 pip=23.3.1 git
fi

echo "=== [2/6] Cloning & installing autonomousvision/navsim ==="
if [ ! -d "${NAVSIM_DIR}/.git" ]; then
  git clone https://github.com/autonomousvision/navsim.git "${NAVSIM_DIR}"
fi
"${MAMBA_BIN}" run -n navsim pip install -q --upgrade pip
"${MAMBA_BIN}" run -n navsim pip install -q -r "${NAVSIM_DIR}/requirements.txt"
"${MAMBA_BIN}" run -n navsim pip install -q -e "${NAVSIM_DIR}" huggingface_hub

echo "=== [3/6] Downloading/Restoring nuPlan Maps (~1.5 GB) via ${PERSIST_ARCHIVES_DIR} ==="
MAPS_ZIP="${PERSIST_ARCHIVES_DIR}/nuplan-maps-v1.1.zip"
if [ ! -f "${MAPS_ZIP}" ]; then
  wget -c -O "${MAPS_ZIP}" "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip"
else
  echo "[drive-hit] Reusing persisted ${MAPS_ZIP}"
fi
if [ ! -d "${DATASET_DIR}/maps" ]; then
  mkdir -p "${DATASET_DIR}/_tmp_maps"
  unzip -q "${MAPS_ZIP}" -d "${DATASET_DIR}/_tmp_maps"
  mv "${DATASET_DIR}/_tmp_maps/nuplan-maps-v1.0" "${DATASET_DIR}/maps"
  rm -rf "${DATASET_DIR}/_tmp_maps"
else
  echo "[skip] Maps already extracted at ${DATASET_DIR}/maps"
fi

echo "=== [4/6] Downloading/Restoring navhard_two_stage Stage-2 (~39 GB) via ${PERSIST_ARCHIVES_DIR} ==="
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
  echo "[skip] navhard_two_stage Stage-2 already extracted at ${NAVHARD_DIR}"
fi

echo "=== [5/6] Downloading/Restoring Stage-1 navsim_logs/test (476 MB) & front cameras (~1.1 GB) ==="
META_TEST_TGZ="${PERSIST_ARCHIVES_DIR}/openscene_metadata_test.tgz"
if [ ! -f "${META_TEST_TGZ}" ]; then
  wget -c -O "${META_TEST_TGZ}" "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_test.tgz"
else
  echo "[drive-hit] Reusing persisted ${META_TEST_TGZ}"
fi

# Remove any stale symlink left by previous runs
if [ -L "${DATASET_DIR}/navsim_logs/test" ]; then
  rm -f "${DATASET_DIR}/navsim_logs/test"
fi
if [ -L "${DATASET_DIR}/sensor_blobs/test" ]; then
  rm -f "${DATASET_DIR}/sensor_blobs/test"
fi
mkdir -p "${DATASET_DIR}/navsim_logs/test" "${DATASET_DIR}/sensor_blobs/test"

if [ -z "$(find "${DATASET_DIR}/navsim_logs/test" -maxdepth 1 -name '*.pkl' -print -quit 2>/dev/null)" ]; then
  TMP_META="${DATASET_DIR}/_tmp_meta_test"
  rm -rf "${TMP_META}" && mkdir -p "${TMP_META}"
  echo "Extracting openscene_metadata_test.tgz -> ${DATASET_DIR}/navsim_logs/test ..."
  tar -xzf "${META_TEST_TGZ}" -C "${TMP_META}"
  if [ -d "${TMP_META}/openscene-v1.1/meta_datas" ]; then
    mv "${TMP_META}/openscene-v1.1/meta_datas/"*.pkl "${DATASET_DIR}/navsim_logs/test/"
  elif [ -d "${TMP_META}/meta_datas" ]; then
    mv "${TMP_META}/meta_datas/"*.pkl "${DATASET_DIR}/navsim_logs/test/"
  else
    find "${TMP_META}" -name '*.pkl' -exec mv -t "${DATASET_DIR}/navsim_logs/test/" {} +
  fi
  rm -rf "${TMP_META}"
else
  echo "[skip] navsim_logs/test already extracted at ${DATASET_DIR}/navsim_logs/test"
fi

"${MAMBA_BIN}" run -n navsim python "${REPO_ROOT}/scripts/fetch_navhard_stage1_sensors.py" \
  --dataset-dir "${DATASET_DIR}" \
  --devkit-root "${NAVSIM_DIR}" \
  --persist-archive "${PERSIST_ARCHIVES_DIR}/navhard_stage1_front_cameras.tar.gz" \
  --split navhard_two_stage \
  --workers 3

echo "=== [6/6] Downloading official Latent TransFuser (LTF, camera-only) checkpoint ==="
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
