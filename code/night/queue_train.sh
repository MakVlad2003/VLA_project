#!/bin/bash
# Keep the simulator and training workloads separate on the shared single GPU.
set -euo pipefail
job=$(realpath "$1")
cd "$(dirname "$(realpath "$0")")"
exec 9>"$job/train.lock"
flock -n 9 || exit 1
python="$job/../../runtime/smolvla-env/bin/python"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
status() {
    echo "$(date -Is) $*" | tee "$job/train.status.tmp"
    mv "$job/train.status.tmp" "$job/train.status"
}
trap 'status "ERROR line=$LINENO"' ERR
status "WAITING for verified weights and real data"
until [[ -f "$job/real/split.json" && -f "$job/weights.ready" ]]; do sleep 20; done
status "CPU preflight with pretrained weights"
if ! bash "$job/cpu.sh" code/night/train_real.py "$job" preflight >"$job/preflight-cpu.log" 2>&1; then
    status "CPU compatibility test failed, retrying in isolated training environment"
fi
until [[ -f "$job/env.ready" ]]; do sleep 30; done
status "Checking training environment on CPU"
CUDA_VISIBLE_DEVICES="" "$python" -Bu train_real.py "$job" preflight >"$job/preflight.log" 2>&1
status "WAITING for verified collection"
until [[ -f "$job/DONE" ]]; do sleep 30; done
status "WAITING for idle GPU"
until python3 - "$job" <<'PY'
import json,sys,subprocess
from pathlib import Path
job=Path(sys.argv[1])
rows=json.loads((job/'episodes.json').read_text())
assert len(rows)==len({tuple(round(y) for y in x['cube']+x['target']) for x in rows})==1000
assert all(x['episode']>0 for x in rows)
assert not json.loads((job.parents[1]/'scripts/curobo_pick_place/runtime/heartbeat.json').read_text())['busy']
def gpu(query):
    return subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader,nounits'],text=True).strip()
assert int(gpu('--query-gpu=memory.free').splitlines()[0])>=9500
assert all(p.startswith('/isaac-sim/') for p in gpu('--query-compute-apps=process_name').splitlines())
PY
do sleep 60; done
for micro in 2 1; do
    status "RUNNING real-only microbatch=$micro"
    if "$python" -Bu train_real.py "$job" train --micro "$micro" >"$job/train-$micro.log" 2>&1; then
        status "DONE real-only"
        exit 0
    fi
    if ! grep -qi 'out of memory' "$job/train-$micro.log"; then break; fi
    sleep 10
done
status 'FAILED see train log'
exit 1
