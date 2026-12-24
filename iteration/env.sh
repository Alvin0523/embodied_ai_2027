cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p .cache/tmp iteration/cache iteration/features out
export HF_HUB_CACHE="$PWD/.cache/hub" HF_HUB_OFFLINE=1 TMPDIR="$PWD/.cache/tmp" PYTHONPATH="$PWD:$PWD/iteration" OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=12 PYTHONUNBUFFERED=1
