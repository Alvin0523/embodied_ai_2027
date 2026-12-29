#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec .train-env/bin/python -Bu galbot_client/hybrid_package.py "$1" "${2:-build}"
