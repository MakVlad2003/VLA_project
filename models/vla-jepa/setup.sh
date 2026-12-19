#!/usr/bin/env bash
# Node207-28 only. Stored on private NFS, independent from the pi05 site-packages.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
pkg=models/vla-jepa
root=$(dirname "$(realpath -e storage)")
j="$root/vla-jepa"
[[ -L storage && "$(findmnt -rn -o FSTYPE -T "$root")" == nfs* &&
   "$(stat -c '%u:%a' "$root")" == "$(id -u):700" && -w "$root" && ! -L "$j" ]] ||
    { echo "Expected storage in a private, writable NFS directory" >&2; exit 1; }
for subdir in "$root"/{home,tmp,cache} "$j"/{models,tools,venv,uv,hf}; do
    [[ ! -L "$subdir" ]] || { echo "Unexpected symlink: $subdir" >&2; exit 1; }
done
mkdir -p "$j" "$root"/{home,tmp,cache}
[[ "$(stat -c '%u:%a' "$j")" == "$(id -u):700" && "$(stat -c %d "$j")" == "$(stat -c %d "$root")" ]]
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export HF_HOME="$j/hf" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 UV_CACHE_DIR="$j/uv" UV_PYTHON_DOWNLOADS=never
unset PYTHONPATH PYTHONHOME
uv="$j/tools/bin/uv"
py="$j/venv/bin/python"
# PyAV 15.1.0 bundles FFmpeg 7 with private library names. Expose the
# matching ABI to TorchCodec only within this environment.
avlibs="$j/venv/lib/python3.12/site-packages/av.libs"
export LD_LIBRARY_PATH="$j/ffmpeg:$avlibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
link_ffmpeg() {
    local lib name abi dest
    [[ ! -L "$j/ffmpeg" ]] || exit 1
    mkdir -p "$j/ffmpeg"
    for lib in "$avlibs"/lib{avcodec,avdevice,avfilter,avformat,avutil,swresample,swscale}-*.so.*; do
        [[ -f "$lib" ]] || { echo "Missing FFmpeg component: $lib" >&2; exit 1; }
        name=${lib##*/}
        abi=${name##*.so.}
        dest="$j/ffmpeg/${name%%-*}.so.${abi%%.*}"
        if [[ ! "$dest" -ef "$lib" ]]; then
            ln -s "$lib" "$dest"
        fi
    done
}
case ${1:-} in
    install|download)
        [[ $# == 1 ]] || exit 2
        # The proxy on this node rejects these public hosts. Keep TLS checks enabled.
        export no_proxy="${no_proxy:-${NO_PROXY:-}},pypi.org,files.pythonhosted.org,huggingface.co,.huggingface.co,.hf.co,hf.co"
        export NO_PROXY="$no_proxy"
        if [[ $1 == download ]]; then
            exec python3 -Bu "$pkg/download.py" "$j/models"
        fi
        if [[ ! -x "$uv" ]]; then
            "$root/venv/bin/python" -B -m pip --isolated install --disable-pip-version-check \
              --no-cache-dir --no-compile --no-deps --target "$j/tools" 'uv==0.9.26'
        fi
        if [[ ! -x "$py" ]]; then
            "$uv" venv --python /usr/bin/python3.12 "$j/venv"
        fi
        export UV_CONCURRENT_DOWNLOADS=6 UV_CONCURRENT_INSTALLS=4 UV_HTTP_TIMEOUT=180
        "$uv" pip install --python "$py" -r "$pkg/requirements.txt"
        "$uv" pip check --python "$py"
        link_ffmpeg
        "$uv" pip freeze --python "$py" >"$j/env.lock"
        ;;
    native)
        [[ $# == 1 ]] || exit 2
        export HF_DATASETS_CACHE="$root/cache/blue-so101-v1-07"
        exec "$py" -Bu "$pkg/prepare_native.py" "$j/models" \
            "$root/storage/data/blue-so101-v1" "$root/storage/runtime/vla-jepa/blue-so101-v1"
        ;;
    check)
        shift
        "$uv" pip check --python "$py"
        exec "$py" -Bu "$pkg/check.py" "$j/models" "$@"
        ;;
    *)
        echo "Usage: bash $pkg/setup.sh install|download|native|check BLUE_DIR (--preview|--manifest FILE) [--model pretrain|so101] [--processors-only]" >&2
        exit 2
        ;;
esac
