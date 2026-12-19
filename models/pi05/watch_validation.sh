#!/usr/bin/env bash
# Run from the worktree root on node102-02. The trainer keeps its GPU and its original log.
set -euo pipefail
out=storage/runtime/pi05-train/eval/so101-sim-expert-coverage-20261217-continuation/v2
mkdir -p "$out"
case "${1:-}" in
  worker)
    exec docker exec -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
      -e HF_HUB_DISABLE_TELEMETRY=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=16 \
      -e MKL_NUM_THREADS=16 -e OPENBLAS_NUM_THREADS=1 vla-pi05-train \
      nice -n 10 taskset -c 8-23 python -B -u /workspace/models/pi05/validate_coverage.py --watch \
      >> "$out/worker.log" 2>&1
    ;;
  comet)
    image=$(docker inspect -f '{{.Config.Image}}' vla-pi05-train)
    exec docker run --rm -i --name vla-pi05-val-v2-comet --network bridge \
      --user "$(id -u):$(id -g)" -e HOME=/tmp -e COMET_DISABLE_AUTO_LOGGING=1 \
      --mount "type=bind,src=$PWD/$out,dst=/results,readonly" \
      --mount "type=bind,src=$PWD/models/pi05/publish_validation.py,dst=/publish.py,readonly" \
      --entrypoint python "$image" -B -u /publish.py \
      < keys/.key_comet_ml >> "$out/comet.log" 2>&1
    ;;
  *) echo "usage: bash $0 {worker|comet}" >&2; exit 2 ;;
esac
