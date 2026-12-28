#!/usr/bin/env bash
# Copy to pilot/night.sh for use with the corresponding local Slurm dispatch plan.
set -eo pipefail
source iteration/env.sh
source .train-env/bin/activate
export PYTHONPATH="$PWD/.cache/tree-libs:$PYTHONPATH"
export XDG_RUNTIME_DIR
XDG_RUNTIME_DIR=$(mktemp -d "${TMPDIR:-/tmp}/ecm-night-${SLURM_JOB_ID:?}-XXXXXX")
export CPATH="$PWD/.cache/headers/usr/include/python3.12:$PWD/.cache/headers/usr/include${CPATH:+:$CPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
if [[ -z ${ECM_CHECKPOINT:-} ]]; then
    ECM_CHECKPOINT=$(<pilot/latest-checkpoint)
fi
test -s "$ECM_CHECKPOINT/model.safetensors"
export ECM_CHECKPOINT
export ECM_EXPERIMENT="${1:?}"
export PYTHONDONTWRITEBYTECODE=1
[[ "$1" =~ ^night-[a-z0-9-]+$ ]]
[[ "${2:?}" =~ ^night_[a-z0-9_]+$ ]]
python -Bu iteration/night_start.py --verify "$1" "$2"
exec python -Bu "iteration/$2.py"
