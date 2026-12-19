#!/usr/bin/env bash
# Operator-run alternative when Docker's image store cannot be used.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
pkg=models/pi05/coverage
storage=$(realpath -e storage)
root=$(dirname "$storage")
[[ -L storage && $(findmnt -rn -o FSTYPE -T "$root") == nfs* &&
   $(stat -c '%u:%a' "$root") == "$(id -u):700" && -w "$storage" ]] ||
    { echo "Expected storage in a private, writable NFS directory" >&2; exit 1; }
case ${1:-}:$# in
    install:1|check:1|verify:1|verify:3) ;;
    *) echo "Usage: bash $pkg/prepare_venv.sh install|check|verify [--exports PATH]" >&2; exit 2 ;;
esac

export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export HF_HOME="$storage/.cache/huggingface" CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH PYTHONHOME
for subdir in home tmp cache venv; do
    [[ ! -L "$root/$subdir" ]] || { echo "Unexpected symlink: $root/$subdir" >&2; exit 1; }
done
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
python="$root/venv/bin/python"
if [[ $1 == install ]]; then
    [[ $(df -B1 --output=avail "$root" | tail -1) -gt $((35 * 1024**3)) ]] ||
        { echo "Less than 35 GiB available for dependencies and temporary files" >&2; exit 1; }
    if [[ ! -x "$python" ]]; then
        python3 -m venv --without-pip "$root/venv"
    fi
    # The proxy on node207-28 rejects these hosts. Keep TLS verification enabled.
    export no_proxy="${no_proxy:-${NO_PROXY:-}},pypi.org,files.pythonhosted.org,download.pytorch.org,download-r2.pytorch.org,pypi.nvidia.com,codeload.github.com"
    export NO_PROXY="$no_proxy"
    "$python" -c 'import sys; assert sys.prefix != sys.base_prefix'
    "$python" -m ensurepip --upgrade
    pip_install() {
        "$python" -m pip --isolated install --no-cache-dir -c "$pkg/constraints.txt" "$@"
    }
    pip_install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
    pip_install 'lerobot[peft]==0.4.4' 'transformers==4.57.6' 'peft==0.18.1' \
        'comet-ml==3.59.1' 'sentencepiece==0.2.1' 'torchcodec==0.5'
    pip_install 'https://codeload.github.com/huggingface/transformers/tar.gz/dcddb970176382c0fcf4521b0c0e6fc15894dfe0' 'scipy==1.14.1'
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 COMET_MODE=DISABLED
if [[ ! -x "$python" ]]; then
    echo "Missing Python environment. Run: bash $pkg/prepare_venv.sh install" >&2
    exit 1
fi
"$python" - <<'PY'
from importlib.metadata import distributions

installed = {package.name.lower(): package.version for package in distributions()}
expected = {
    "torch": "2.7.1+cu128", "torchvision": "0.22.1+cu128",
    "lerobot": "0.4.4", "transformers": "4.53.3", "scipy": "1.14.1",
}
for name, version in expected.items():
    print(name, installed.get(name, "missing"))
if any(installed.get(name) != version for name, version in expected.items()):
    raise SystemExit("Check installation: bash models/pi05/coverage/prepare_venv.sh install")
PY
if [[ $1 == verify ]]; then
    shift
    exec "$python" -Bu "$pkg/check_handoff.py" "$@"
fi
"$python" -m pip check
"$python" - <<'PY'
import av
import cv2
import pyarrow.parquet
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
PY
"$python" -m unittest discover -s models/pi05 -p 'test_*.py'
if [[ $1 == install ]]; then
    "$python" -m pip freeze --all >"$root/pi05-venv.lock"
fi
