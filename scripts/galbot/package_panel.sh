#!/bin/bash
set -euo pipefail
source iteration/env.sh
snapshot="$PWD/out/recheck/pack-panel/$1-$2/source"
test "$(sha256sum "$snapshot/feedback_pack_panel.py" | cut -d' ' -f1)" = "$4"
export PYTHONPATH="$snapshot:$PWD/.cache/tree-libs:$PYTHONPATH"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export XDG_RUNTIME_DIR="$(mktemp -d /tmp/galbot-panel-$SLURM_JOB_ID-XXXXXX)"
exec .train-env/bin/python -Bu "$snapshot/feedback_pack_panel.py" worker "$2" "$1" "$3"
