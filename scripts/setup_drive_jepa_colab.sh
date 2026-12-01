#!/usr/bin/env bash
set -euo pipefail

# Setup isolated Python 3.9 'drive_jepa' environment + Drive-JEPA ViT-L NAVSIM v2 weights on Colab / Linux GPU.
# Runs alongside setup_navsim_colab.sh without disturbing either the base Colab Python or the 'navsim' env.

NAVSIM_WORKSPACE="${NAVSIM_WORKSPACE:-/content/navsim_workspace}"
DJ_REPO_DIR="${DJ_REPO_DIR:-${NAVSIM_WORKSPACE}/Drive-JEPA}"
EXP_DIR="${NAVSIM_WORKSPACE}/exp"
MAMBA_ROOT="${MAMBA_ROOT:-/content/micromamba}"
MAMBA_BIN="${MAMBA_ROOT}/bin/micromamba"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DJ_CKPT_DIR="${DJ_CKPT_DIR:-${REPO_ROOT}/checkpoints/drive_jepa}"

mkdir -p "${NAVSIM_WORKSPACE}" "${EXP_DIR}" "${DJ_CKPT_DIR}"

echo "=== [1/4] Creating isolated Python 3.9 'drive_jepa' micromamba env ==="
if [ ! -x "${MAMBA_BIN}" ]; then
  mkdir -p "${MAMBA_ROOT}/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${MAMBA_ROOT}" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT}"

if [ ! -d "${MAMBA_ROOT}/envs/drive_jepa" ]; then
  "${MAMBA_BIN}" create -y -n drive_jepa -c conda-forge python=3.9 pip=23.3.1 git
fi

echo "=== [2/4] Cloning & installing linhanwang/Drive-JEPA (navsim_v2) ==="
if [ ! -d "${DJ_REPO_DIR}/.git" ]; then
  git clone https://github.com/linhanwang/Drive-JEPA.git "${DJ_REPO_DIR}"
fi

"${MAMBA_BIN}" run -n drive_jepa pip install -q --upgrade "pip<24.1"
"${MAMBA_BIN}" run -n drive_jepa pip install -q \
  torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
  --index-url https://download.pytorch.org/whl/cu121
"${MAMBA_BIN}" run -n drive_jepa pip install -q \
  mmcv_full==1.7.2 \
  -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
"${MAMBA_BIN}" run -n drive_jepa pip install -q mmdet==2.28.2 einops timm huggingface_hub
"${MAMBA_BIN}" run -n drive_jepa pip install -q -r "${DJ_REPO_DIR}/requirements.txt"
"${MAMBA_BIN}" run -n drive_jepa pip install -q -e "${DJ_REPO_DIR}/navsim_v2" --no-deps

echo "=== [3/4] Downloading Drive-JEPA ViT-L NAVSIM v2 inference weights (~8.8 GB) ==="
for fname in \
  drive_jepa_perception_based_agent_vitl_v2.ckpt \
  vitl_merge_3dataset_e50.pt; do
  if [ ! -f "${DJ_CKPT_DIR}/${fname}" ]; then
    echo "Downloading ${fname} -> ${DJ_CKPT_DIR}/${fname} ..."
    "${MAMBA_BIN}" run -n drive_jepa python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='LinhanWang/Drive-JEPA',
    repo_type='dataset',
    filename='${fname}',
    local_dir='${DJ_CKPT_DIR}',
)
"
  else
    echo "[drive-hit] Reusing ${DJ_CKPT_DIR}/${fname}"
  fi
done

# Drive-JEPA ImgEncoder hardcodes ${NAVSIM_EXP_ROOT}/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt
if [ -L "${EXP_DIR}/Drive-JEPA-cache" ] || [ -e "${EXP_DIR}/Drive-JEPA-cache" ]; then
  rm -rf "${EXP_DIR}/Drive-JEPA-cache"
fi
ln -s "${DJ_CKPT_DIR}" "${EXP_DIR}/Drive-JEPA-cache"

echo "=== [4/4] Verifying Drive-JEPA import ==="
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${NAVSIM_WORKSPACE}/dataset/maps}"
export NAVSIM_EXP_ROOT="${EXP_DIR}"
export NAVSIM_DEVKIT_ROOT="${DJ_REPO_DIR}/navsim_v2"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${NAVSIM_WORKSPACE}/dataset}"

(cd "${DJ_REPO_DIR}/navsim_v2" && "${MAMBA_BIN}" run -n drive_jepa python -c "
from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent
from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig
print('Drive-JEPA ready! arch=', DriveJEPAConfig().image_architecture)
")
