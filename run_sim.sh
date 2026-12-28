#!/usr/bin/env bash
# Challenge simulator (gRPC on 127.0.0.1:50000). Usage: ./run_sim.sh [extra env_server options]
# Headless by default: the xrdp desktop's X server lacks RandR providers and crashes Isaac Sim.
set -euo pipefail
B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$B/.cache/tk-local/usr/lib" ]]; then
  tk="$B/.cache/tk-local/usr/lib"
  export LD_LIBRARY_PATH="$tk/x86_64-linux-gnu:$tk${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$tk/python3.12:$tk/python3.12/lib-dynload${PYTHONPATH:+:$PYTHONPATH}"
fi
unset DISPLAY XAUTHORITY; export HEADLESS=1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 TMPDIR="$B/.cache/tmp"
export XDG_CACHE_HOME="$B/.cache/xdg"   # the root disk is full: keep shader caches on the RAID
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$B/out"
# The challenge code limits Isaac Sim to 1 worker thread, which hangs the first render on this machine: use 16.
KIT="--no-window --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16"
exec "$B/ecm2027_sim_track/scripts/run_eval_env.sh" --eval_env_config "$B/chamber_server.local.json" \
  --eval_record_dir "$B/out/episodes" --eval_metrics_path "$B/out/metrics.json" --kit_args="$KIT" "$@"
