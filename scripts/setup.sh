#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
sim=ecm2027_sim_track
revision=9759226b84e46bb157df43878368c5a8b226f6b5
for cmd in git python3.12 nvidia-smi rsync zellij; do command -v "$cmd" >/dev/null || { echo "Missing $cmd"; exit 1; }; done
nvidia-smi -L
git lfs version
if [[ ! -d "$sim/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/rocochallenge/ecm2027_sim_track.git "$sim"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$sim" checkout --detach "$revision"
fi
if [[ $(git -C "$sim" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected simulator revision $revision. Existing checkout left untouched."
    exit 1
fi
mkdir -p .cache/{tmp,hub,pip} out iteration/{features,cache}
export PIP_CACHE_DIR="$PWD/.cache/pip" TMPDIR="$PWD/.cache/tmp"
unset PYTHONPATH PYTHON_BIN
(
    cd "$sim"
    git lfs install --local
    [[ -x .venv/bin/python ]] || python3.12 -m venv .venv
    source .venv/bin/activate
    bash scripts/install_env.sh
    python -m pip install -r requirements/policy-grpc.txt
    python scripts/check_environment.py
)
[[ -x .train-env/bin/python ]] || python3.12 -m venv .train-env
.train-env/bin/python -m pip install --upgrade pip
.train-env/bin/python -m pip install -r requirements-train.txt
.train-env/bin/python -m pip check
bash scripts/configure.sh
echo 'Environments ready. Follow README.md to transfer the private run inputs.'
