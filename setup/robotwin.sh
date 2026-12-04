#!/usr/bin/env bash
REPO=$(cd "$(dirname "$0")/.." && pwd)
SIP_SETUP=1 source "$REPO/env.sh"
set -euo pipefail
ROOT=$ROBOTWIN_ROOT
ASSETS=$ROBOTWIN_ASSETS
VENV=$ROBOTWIN_ENV
BASE=$SIP_ENV/bin/python
COMMIT=bf44be51cf5717a5595ce59447f2cf5263d2aa95
OIDN=oidn-2.3.3.x86_64.linux

purelib() {
  "$1/bin/python" -c "print(__import__('sysconfig').get_paths()['purelib'])"
}

fetch() {
  [ -d "$ROOT" ] || git clone -q https://github.com/RoboTwin-Platform/RoboTwin "$ROOT"
  git -C "$ROOT" checkout -q --detach "$COMMIT"
  [ "$(git -C "$ROOT" rev-parse HEAD)" = "$COMMIT" ]
  [ -d "$ROOT/envs/curobo" ] || git clone -q --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git "$ROOT/envs/curobo"
  [ -x "$VENV/bin/python" ] || "$BASE" -m venv --system-site-packages "$VENV"
  "$BASE" -m pip freeze --all | grep -E "^[A-Za-z0-9_.-]+==" > "$VENV/base.constraints"
  "$VENV/bin/pip" install -q --no-deps --force-reinstall sapien==3.0.0b1 mplib==0.2.1 setuptools==69.5.1
  grep -v -E "^(sapien|mplib|setuptools)==" "$VENV/base.constraints" > "$VENV/constraints.txt"
  "$VENV/bin/pip" install -q -c "$VENV/constraints.txt" pybind11 networkx numpy-quaternion pyyaml "setuptools_scm>=6.2" \
      "yourdfpy>=0.0.53" tqdm wheel importlib_resources scikit-image
  SITE=$(purelib "$VENV")
  SAPIEN=$("$VENV/bin/python" -c "print(__import__('sapien').__file__)")
  if [[ "$SAPIEN" != "$SITE"/* ]]
  then
    echo "sapien is not the venv's: $SAPIEN"
    exit 1
  fi
  sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$SITE/sapien/wrapper/urdf_loader.py"
  sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$SITE/mplib/planner.py"
  grep -c 'encoding="utf-8"' "$SITE/sapien/wrapper/urdf_loader.py"
  grep -n "delta_twist) < 1e-4" "$SITE/mplib/planner.py"
  [ -s "$ASSETS/$OIDN.tar.gz" ] || curl -fsSL -o "$ASSETS/$OIDN.tar.gz" "https://github.com/RenderKit/oidn/releases/download/v2.3.3/$OIDN.tar.gz"
  [ "$(stat -c %s "$ASSETS/$OIDN.tar.gz")" = 64809031 ]
  rm -f "$SITE"/sapien/oidn_library/libOpenImageDenoise*
  tar -xzf "$ASSETS/$OIDN.tar.gz" -C "$SITE/sapien/oidn_library" --strip-components=2 "$OIDN/lib/libOpenImageDenoise.so.2.3.3" \
      "$OIDN/lib/libOpenImageDenoise_core.so.2.3.3" "$OIDN/lib/libOpenImageDenoise_device_cuda.so.2.3.3"
  sed -i 's/\.so\.2\.0\.1/.so.2.3.3/g' "$SITE/sapien/_oidn_tricks.py"
  grep -c "2.3.3" "$SITE/sapien/_oidn_tricks.py"
  "$VENV/bin/python" -c "print('sapien', __import__('sapien').__version__, 'imports with OIDN 2.3.3')"
  for z in background_texture embodiments objects
  do
    unzip -l "$ASSETS/$z.zip" | sed -n "4,5p"
  done
}

build() {
  for z in background_texture embodiments objects
  do
    [ -d "$ASSETS/$z" ] || unzip -q "$ASSETS/$z.zip" -d "$ASSETS"
    ln -sfn "$ASSETS/$z" "$ROOT/assets/$z"
  done
  (cd "$ROOT" && "$VENV/bin/python" script/update_embodiment_config_path.py)
  if ! "$VENV/bin/python" -c "import curobo" 2>/dev/null
  then
    nvcc --version | tail -1
    (cd "$ROOT/envs/curobo" && TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" MAX_JOBS=16 "$VENV/bin/pip" install -q --no-deps --no-build-isolation -e .)
  fi
  "$VENV/bin/python" - <<'PY'
import curobo, mplib, sapien, torch, warp
print("torch", torch.__version__, "curobo", curobo.__version__, "sapien", sapien.__version__, "warp", warp.__version__)
PY
}

internw0() {
  NEW=$ROBOTWIN_INTERNW0_ENV
  [ -x "$NEW/bin/python" ] || "$BASE" -m venv --system-site-packages "$NEW"
  "$NEW/bin/pip" install -q --no-deps transformers==4.57.6 "tokenizers>=0.22,<0.23" huggingface-hub==0.36.2
  SITE=$(purelib "$NEW")
  printf 'import site\nsite.addsitedir("%s")\n' "$(purelib "$VENV")" > "$SITE/robotwin_wam_site.py"
  echo "import robotwin_wam_site" > "$SITE/robotwin_wam.pth"
  "$NEW/bin/python" - <<'PY'
import sapien, transformers
from transformers import DINOv3ViTModel
print("transformers", transformers.__version__, "sapien", sapien.__version__)
PY
}

if [ "$#" -eq 1 ] && [[ "$1" =~ ^(fetch|build|internw0)$ ]]
then
  "$1"
else
  echo "usage: $0 fetch|build|internw0"
  exit 2
fi
