#!/usr/bin/env bash
set -euo pipefail

# Clone valeoai/TOAD (includes DrivoR + drivor_cem_portable), persist weights on Drive,
# symlink TOAD/weights -> checkpoints/drivor, and ensure lightweight runtime deps are installed.

NAVSIM_WORKSPACE="${NAVSIM_WORKSPACE:-/content/navsim_workspace}"
TOAD_DIR="${TOAD_DIR:-${NAVSIM_WORKSPACE}/TOAD}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_DIR="${DRIVOR_CKPT_DIR:-${REPO_ROOT}/checkpoints/drivor}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${NAVSIM_WORKSPACE}" "${CKPT_DIR}"

echo "=== [1/4] Cloning valeoai/TOAD -> ${TOAD_DIR} ==="
if [ ! -d "${TOAD_DIR}/.git" ]; then
  git clone --depth 1 https://github.com/valeoai/TOAD.git "${TOAD_DIR}"
else
  echo "[skip] TOAD repo already present at ${TOAD_DIR}"
fi

echo "=== [2/4] Downloading/Reusing DrivoR NAVSIM-v2 checkpoint (~292 MB) ==="
DRIVOR_CKPT="${CKPT_DIR}/nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth"
if [ ! -f "${DRIVOR_CKPT}" ]; then
  wget -c -q --show-progress -O "${DRIVOR_CKPT}" \
    "https://github.com/valeoai/DrivoR/releases/download/Scaling/nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth"
else
  echo "[drive-hit] Reusing ${DRIVOR_CKPT}"
fi

echo "=== [3/4] Downloading/Reusing DINOv2 ViT-S reg4 backbone (~85 MB) ==="
DINO_DIR="${CKPT_DIR}/vit_small_patch14_reg4_dinov2.lvd142m"
if [ ! -f "${DINO_DIR}/model.safetensors" ] && [ ! -f "${DINO_DIR}/pytorch_model.bin" ]; then
  "${PYTHON_BIN}" -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='timm/vit_small_patch14_reg4_dinov2.lvd142m',
    local_dir='${DINO_DIR}',
)
print('Saved DINOv2 weights -> ${DINO_DIR}')
"
else
  echo "[drive-hit] Reusing DINOv2 weights at ${DINO_DIR}"
fi

echo "=== [4/4] Linking TOAD & drivor_cem_portable checkpoints/weights and checking deps ==="
if [ -L "${TOAD_DIR}/weights" ]; then
  rm -f "${TOAD_DIR}/weights"
elif [ -d "${TOAD_DIR}/weights" ]; then
  rm -rf "${TOAD_DIR}/weights"
fi
ln -s "${CKPT_DIR}" "${TOAD_DIR}/weights"

PORTABLE_DIR="${TOAD_DIR}/drivor_cem_portable"
mkdir -p "${PORTABLE_DIR}/checkpoints"
ln -sfn "${DRIVOR_CKPT}" "${PORTABLE_DIR}/checkpoints/epoch_29_54.6.ckpt"
if [ -L "${PORTABLE_DIR}/weights" ]; then
  rm -f "${PORTABLE_DIR}/weights"
elif [ -d "${PORTABLE_DIR}/weights" ]; then
  rm -rf "${PORTABLE_DIR}/weights"
fi
ln -s "${CKPT_DIR}" "${PORTABLE_DIR}/weights"

"${PYTHON_BIN}" - <<'PY'
import importlib, subprocess, sys
checks = (
    ("timm", "timm"),
    ("einops", "einops"),
    ("huggingface_hub", "huggingface_hub"),
    ("omegaconf", "omegaconf"),
    ("safetensors", "safetensors"),
    ("pytorch_lightning", "pytorch-lightning"),
)
needed = []
for mod_name, pip_name in checks:
    try:
        importlib.import_module(mod_name)
    except ImportError:
        needed.append(pip_name)
if needed:
    print("Installing missing packages:", needed)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])
else:
    print("All lightweight DrivoR/TOAD deps already installed.")
PY

echo "[verify] Checking isolated drivor_cem_portable import & checkpoint paths:"
DRIVOR_CEM_ROOT="${PORTABLE_DIR}" PYTHONPATH="${PORTABLE_DIR}" "${PYTHON_BIN}" -c \
  "import os; from navsim.agents.utils import drivor_cem_standalone as dcs; print('[ok] drivor_cem_standalone:', dcs.__file__, 'ckpt_exists=', os.path.exists(dcs.DEFAULT_DRIVOR_CKPT_PATH))"
