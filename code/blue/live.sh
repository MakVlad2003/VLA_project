#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
case "$1" in pi05|smolvla|jepa-wm) ;; *) exit 2 ;; esac
base=$(dirname "$(realpath -e storage)")
folder="$base/storage/runs/blue-so101-v1/$1/blue-base-01"
[[ $(findmnt -rn -o FSTYPE -T "$base") == nfs* && -w "$folder" ]] || exit 1
export HOME="$base/home" XDG_CACHE_HOME="$base/cache" TMPDIR="$base/tmp" CUDA_VISIBLE_DEVICES=""
export COMET_LOGGING_CONSOLE=error COMET_LOGGING_FILE="$folder/live-sdk.log"
export COMET_DISABLE_AUTO_LOGGING=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export no_proxy="${no_proxy:-},www.comet.com,.comet.com,comet.com,comet.ml,.comet.ml"
export NO_PROXY="$no_proxy"
until "$base/venv/bin/python" -Bu code/blue/comet_live.py "$folder"; do
    echo "Retrying Comet attachment in 30s"
    sleep 30
done
