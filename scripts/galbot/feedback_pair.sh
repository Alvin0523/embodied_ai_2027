#!/bin/bash
set -eo pipefail
source iteration/env.sh
source .train-env/bin/activate
export PYTHONPATH="$PWD/.cache/tree-libs:$PYTHONPATH"
export XDG_RUNTIME_DIR=$(mktemp -d /tmp/ecm-intent-recenter-$SLURM_JOB_ID-XXXXXX)
export CPATH="$PWD/.cache/headers/usr/include/python3.12:$PWD/.cache/headers/usr/include"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export ECM_CHECKPOINT=pilot/batch-1798098725/checkpoints/001000/pretrained_model
export ECM_EXPERIMENT="$1" HYBRID_LOCK="$2"
exec python -Bu "out/recheck/hybrid/$ECM_EXPERIMENT/source/iteration/feedback_pair_worker.py"
