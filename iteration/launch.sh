#!/usr/bin/env bash
# Run from a GPU-capable SSH terminal, inside or outside Zellij.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ${1:-} == status ]]; then
    if [[ ! -f iteration/latest-run ]]; then echo 'No GPU trials have been started.'; exit; fi
    root=$(cat iteration/latest-run)
    echo "$root"
    tail -n 12 "$root/run.log"
    if [[ -s "$root/summary.json" ]]; then
        python3 - "$root" <<'PY'
import json,sys,pathlib
for r in json.loads((pathlib.Path(sys.argv[1])/'summary.json').read_text()):
    print(r['directory'], 'complete' if r['complete'] else 'partial', r['score'],'/13','stable lid',r['points']['1b_lid_stable_open'])
PY
    fi
    exit
fi
if ! nvidia-smi -L; then echo "Run in your GPU-enabled SSH shell on the host."; exit 1; fi
if [[ -z "${ZELLIJ:-}" && ${1:-} != worker ]]; then
    session="gr00t-eval-$(date +%s)"
    timeout 20 zellij attach --create-background "$session" -- bash "$PWD/iteration/launch.sh" worker
    echo "zellij attach $session"
    echo "Status: bash $PWD/iteration/launch.sh status"
    exit
fi
source iteration/env.sh
exec 9>iteration/host-eval.lock
flock -n 9 || { echo 'Evaluation already active. Use launch.sh status.'; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
root=$(mktemp -d "$PWD/out/groot-trials-XXXXXX")
echo "$root" >iteration/latest-run
exec > >(tee -a "$root/run.log") 2>&1
trap 'code=$?; echo "Run exited with code $code at $(date). Results in $root"' EXIT
echo "Started $(date) in $root"
python3 scripts/preflight.py
weights=iteration/final/decoder.pt
test -s "$weights" && test -s iteration/final/test.json || { echo 'Offline selection has not completed yet'; exit 1; }
py="$PWD/.train-env/bin/python"
"$py" - <<'PY'
import torch,shutil
assert torch.cuda.is_available(),'PyTorch cannot see CUDA'
print('GPU',torch.cuda.get_device_name(), 'free GiB',round(torch.cuda.mem_get_info()[0]/2**30,1))
assert shutil.disk_usage('.').free>12*2**30,'Insufficient RAID space for recordings'
PY
"$py" iteration/policy.py "$weights" cuda
"$py" iteration/expand.py "$root"
"$py" iteration/benchmark.py "$root"
