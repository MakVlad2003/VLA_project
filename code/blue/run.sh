#!/usr/bin/env bash
# Launch each policy with its own local LeRobot and with no network or publication.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
[[ $# -ge 2 ]] || { echo "Usage: bash code/blue/run.sh {pi05|smolvla|vla-jepa} {check|train|val|test} [options]" >&2; exit 2; }
policy=$1
shift
base=$(dirname "$(realpath -e storage)")
[[ "$(findmnt -rn -o FSTYPE -T "$base")" == nfs* && -w "$base/storage" &&
   "$(stat -c '%u:%a' "$base")" == "$(id -u):700" ]] || { echo "Expected private NFS" >&2; exit 1; }
case "$policy" in
  pi05) python="$base/venv/bin/python" ;;
  smolvla|vla-jepa)
    python="$base/vla-jepa/venv/bin/python"
    avlibs="$base/vla-jepa/venv/lib/python3.12/site-packages/av.libs"
    export LD_LIBRARY_PATH="$base/vla-jepa/ffmpeg:$avlibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  *) exit 2 ;;
esac
export HOME="$base/home" XDG_CACHE_HOME="$base/cache" HF_HOME="$base/vla-jepa/hf" TMPDIR="$base/tmp"
export PYTHONPATH="$PWD/code/blue:$PWD/models" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ $policy == smolvla ]]; then export PYTHONPATH="$base/storage/runtime/smolvla/packages:$PYTHONPATH"; fi
if [[ $1 == check ]]; then export CUDA_VISIBLE_DEVICES=""; fi
export TORCH_HOME="$base/cache/torch" TRITON_CACHE_DIR="$base/cache/triton-$policy" CUDA_CACHE_PATH="$base/cache/cuda-$policy"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ $1 == pilot ]]; then
    shift
    export PYTHONPATH="$PWD/models/$policy:$PYTHONPATH"
    exec "$python" -Bu code/blue/pilot.py "$policy" "$@"
fi
exec "$python" -Bu "models/$policy/train.py" "$@"
