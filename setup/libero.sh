#!/usr/bin/env bash
set -eo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SIP_SETUP=1 source "$REPO/env.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"
TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

echo "== conda env $SIP_ENV"
[ -x "$SIP_ENV/bin/python" ] || conda create -y -p "$SIP_ENV" python=3.10.20
conda activate "$SIP_ENV"
pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -q -r "$REPO/setup/requirements.txt"
ls "$SIP_ENV"/lib/libMagickWand-*.so >/dev/null 2>&1 || conda install -y -q -p "$SIP_ENV" -c conda-forge imagemagick
MAGICK_HOME="$SIP_ENV" python - <<'PY'
import mujoco, robosuite, torch, wand.version
print("torch", torch.__version__, "mujoco", mujoco.__version__, "robosuite", robosuite.__version__,
      "ImageMagick", wand.version.MAGICK_VERSION)
PY

checkout() {
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3"
  sed -i 's/torch.load(init_states_path)$/torch.load(init_states_path, weights_only=False)/' "$2/libero/libero/benchmark/__init__.py"
  git -C "$2" diff --stat
}
echo "== LIBERO $LIBERO_ROOT"
checkout https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_ROOT" 8f1084e
echo "== LIBERO-plus $LIBERO_PLUS_ROOT"
checkout https://github.com/sylvestf/LIBERO-plus.git "$LIBERO_PLUS_ROOT" 4976dc3
if [ ! -d "$LIBERO_PLUS_ROOT/libero/libero/assets/scenes" ]
then
  huggingface-cli download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir "$TMPDIR/lplus"
  unzip -q "$TMPDIR/lplus/assets.zip" -d "$TMPDIR/lplus/unzip"
  mv "$(find "$TMPDIR/lplus/unzip" -type d -name assets -path "*LIBERO-plus-0/assets" | head -1)" "$LIBERO_PLUS_ROOT/libero/libero/assets"
  rm -rf "$TMPDIR/lplus"
fi
echo "assets: $(find "$LIBERO_PLUS_ROOT/libero/libero/assets" -type f | wc -l) files"

write_config() {
  mkdir -p "$1"
  printf 'assets: %s/libero/libero/assets\nbddl_files: %s/libero/libero/bddl_files\nbenchmark_root: %s/libero/libero\ndatasets: %s/libero/libero/../datasets\ninit_states: %s/libero/libero/init_files\n' \
    "$2" "$2" "$2" "$2" "$2" > "$1/config.yaml"
}
write_config "$SIP_DATA/cache/libero_config" "$LIBERO_ROOT"
write_config "$SIP_DATA/cache/libero_plus_config" "$LIBERO_PLUS_ROOT"

echo "== FastWAM $SIP_BASELINE_CODE/FastWAM"
[ -d "$SIP_BASELINE_CODE/FastWAM/.git" ] || git clone -q https://github.com/yuantianyuan01/FastWAM.git "$SIP_BASELINE_CODE/FastWAM"
git -C "$SIP_BASELINE_CODE/FastWAM" checkout -q 7faa711

echo "== base checkpoints $DIFFSYNTH_MODEL_BASE_PATH"
pip install -q hf_transfer modelscope "setuptools<81"
export HF_HUB_ENABLE_HF_TRANSFER=1
B="$DIFFSYNTH_MODEL_BASE_PATH"
[ -f "$B/fastwam_release/libero_optional_idm_2cam224.pt" ] || huggingface-cli download yuanty/fastwam \
    libero_optional_idm_2cam224.pt libero_optional_idm_2cam224_dataset_stats.json --local-dir "$B/fastwam_release"
[ -f "$B/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json" ] || huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B \
    --include "google/umt5-xxl/*" --local-dir "$B/Wan-AI/Wan2.1-T2V-1.3B"
C="$B/DiffSynth-Studio/Wan-Series-Converted-Safetensors"
for f in Wan2.2_VAE.safetensors models_t5_umt5-xxl-enc-bf16.safetensors
do
  [ -f "$C/$f" ] || modelscope download --model DiffSynth-Studio/Wan-Series-Converted-Safetensors "$f" --local_dir "$C"
done
ls -la "$B"/fastwam_release "$C" "$B"/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl
mkdir -p "$SIP_DATA"/{rollouts,checkpoints,evals,cache}
echo "setup done"
