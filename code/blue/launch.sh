#!/usr/bin/env bash
# One explicit clean run or an epoch-boundary restart on node207-28.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
[[ "$(hostname -s)" == node207-28 ]] || exit 1
[[ $# == 1 || ( $# == 2 && $2 == --resume ) ]] || exit 2
model=$1
case "$model" in
  pi05) gpu=4; uuid=GPU-e919f389-67ca-c1d3-5f6a-b69a64584a96; micro=64; lr=2.5e-5 ;;
  vla-jepa) gpu=1; uuid=GPU-6d1cf9c7-d23e-f3fa-2329-f81a5ce430e4; micro=16; lr=1e-4 ;;
  smolvla) gpu=4; uuid=GPU-e919f389-67ca-c1d3-5f6a-b69a64584a96; micro=64; lr=1e-4 ;;
  *) exit 2 ;;
esac
[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]] || exit 1
busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU $gpu already occupied"; exit 1; }
export CUDA_VISIBLE_DEVICES="$uuid" CUDA_DEVICE_ORDER=PCI_BUS_ID
exec bash code/blue/run.sh "$model" train --run blue-base-01 --lr "$lr" --micro "$micro" --until-overfit "${@:2}"
