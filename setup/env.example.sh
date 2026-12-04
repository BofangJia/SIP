#!/usr/bin/env bash

export SIP_DATA=/path/to/sip_data
export DIFFSYNTH_MODEL_BASE_PATH=/path/to/weights
export SIP_BASELINE_CODE=/path/to/baseline_code
export SIP_BASELINE_WEIGHTS=/path/to/baseline_weights
export LIBERO_ROOT=/path/to/LIBERO
export LIBERO_PLUS_ROOT=/path/to/LIBERO-plus
export ROBOTWIN_ROOT=/path/to/RoboTwin
export ROBOTWIN_ASSETS=/path/to/RoboTwin-assets
SIP_ENV="${SIP_ENV:-/path/to/conda/envs/sip}"
export ROBOTWIN_ENV=/path/to/venvs/robotwin
export ROBOTWIN_INTERNW0_ENV=/path/to/venvs/robotwin-internw0
CACHE_ROOT=/path/to/cache
export SIP_GPUS="${SIP_GPUS:-0,1,2,3}"

export SIP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${SIP_SETUP:-}" ]
then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$SIP_ENV"
  [ -f "$SIP_ENV/lib/libjpeg.so.8" ] && export LD_PRELOAD="$SIP_ENV/lib/libjpeg.so.8"
fi
export MAGICK_HOME="$SIP_ENV"
export PYTHONPATH="$SIP_ROOT:$LIBERO_ROOT" LIBERO_CONFIG_PATH="$SIP_DATA/cache/libero_config"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export HF_HOME="$CACHE_ROOT/huggingface" XDG_CACHE_HOME="$CACHE_ROOT/xdg" TORCH_HOME="$CACHE_ROOT/torch"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor" PIP_CACHE_DIR="$CACHE_ROOT/pip"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false NUMPY_MADVISE_HUGEPAGE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$SIP_GPUS}"
mkdir -p "$XDG_CACHE_HOME"
