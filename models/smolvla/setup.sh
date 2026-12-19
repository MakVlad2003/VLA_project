#!/usr/bin/env bash
# Install only SmolVLA's two extra packages alongside the shared LeRobot 0.7 environment.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
base=$(dirname "$(realpath -e storage)")
[[ "$(findmnt -rn -o FSTYPE -T "$base")" == nfs* && -w "$base/storage" &&
   "$(stat -c '%u:%a' "$base")" == "$(id -u):700" ]] || exit 1
export HOME="$base/home" XDG_CACHE_HOME="$base/cache" TMPDIR="$base/tmp"
export UV_CACHE_DIR="$base/vla-jepa/uv" UV_PYTHON_DOWNLOADS=never PYTHONDONTWRITEBYTECODE=1
target="$base/storage/runtime/smolvla/packages"
export no_proxy="${no_proxy:-},pypi.org,files.pythonhosted.org"
export NO_PROXY="$no_proxy"
"$base/vla-jepa/tools/bin/uv" pip install --python "$base/vla-jepa/venv/bin/python" \
    --target "$target" 'num2words==0.5.14' 'docopt==0.6.2'
PYTHONPATH="$target" "$base/vla-jepa/venv/bin/python" -B -c 'from num2words import num2words; assert num2words(2) == "two"'
