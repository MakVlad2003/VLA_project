#!/usr/bin/env bash
# The CPU-only uploader uses the existing Comet SDK in the pi05 environment.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
base=$(dirname "$(realpath -e storage)")
runs="$base/storage/runs/blue-so101-v1"
[[ $(findmnt -rn -o FSTYPE -T "$base") == nfs* && -w "$runs" ]] || exit 1
export HOME="$base/home" XDG_CACHE_HOME="$base/cache" TMPDIR="$base/tmp"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/models"
export COMET_DISABLE_AUTO_LOGGING=1 COMET_LOGGING_CONSOLE=error
export no_proxy="${no_proxy:-},www.comet.com,.comet.com,comet.com,comet.ml,.comet.ml"
export NO_PROXY="$no_proxy"
case ${1:-} in
  pi05|smolvla|jepa-wm)
    exec "$base/venv/bin/python" -Bu code/blue/upload_metrics.py "$runs/$1/blue-base-01" ;;
  curves) exec "$base/venv/bin/python" -Bu code/blue/final_report.py blue-base-01 ;;
  *) exit 2 ;;
esac
