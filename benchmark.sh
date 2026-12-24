#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export HF_HUB_CACHE="$PWD/.cache/hub" HF_HUB_OFFLINE=1 ECM27_EVAL_ENDPOINT=127.0.0.1:50127
mkdir -p out
nvidia-smi -L
dir=$(mktemp -d "$PWD/out/benchmark-XXXXXX")
echo "$dir"
python3 -c 'import socket; socket.socket().bind(("127.0.0.1",50127))'
./run_sim.sh --ipc_port=50127 --eval_record_dir "$dir/episodes" --eval_metrics_path "$dir/metrics.json" >"$dir/server.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true' EXIT
CUDA_VISIBLE_DEVICES=0 .train-env/bin/python -u rollout.py 2>&1 | tee "$dir/policy.log"
python3 - "$dir" <<'PY'
import json,sys,pathlib
f=next(pathlib.Path(sys.argv[1]).glob("episodes/*/env_0000/episode_000000/score.json"))
m=json.loads(f.read_text())
print("Score",m["process_score"],"/",m["max_score"],"success",m["success"],"completed stages",m["completed_stages"],"end",m["end_reason"])
PY
