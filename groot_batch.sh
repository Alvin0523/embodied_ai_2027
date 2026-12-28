#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p pilot .cache/{pip,hub,tmp}
exec > >(tee -a pilot/batch.log) 2>&1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" HF_HUB_CACHE="$PWD/.cache/hub" PIP_CACHE_DIR="$PWD/.cache/pip" TMPDIR="$PWD/.cache/tmp" PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.free --format=csv
exec 9>pilot/batch.lock
flock -n 9 || { echo "Training already running"; exit 1; }
export HF_DATASETS_CACHE="$PWD/.cache/datasets"
root="$PWD/pilot/batch1_16"
if [[ ! -d "$root" ]]; then
  ecm2027_sim_track/.venv/bin/python batch_train.py fetch
  .train-env/bin/python batch_train.py merge
fi
source .train-env/bin/activate
run="$PWD/pilot/batch-$(date +%s)"
python train_galbot.py --dataset.repo_id=local/ecm27 --dataset.root="$root" --dataset.video_backend=pyav \
 --policy.type=groot --policy.device=cuda --policy.base_model_path=nvidia/GR00T-N1.7-3B \
 --policy.embodiment_tag=new_embodiment --policy.chunk_size=16 --policy.n_action_steps=16 \
 --policy.use_relative_actions=false --policy.use_bf16=true --policy.push_to_hub=false \
 --batch_size=1 --steps=1000 --policy.max_steps=1000 --policy.warmup_ratio=0.05 --save_checkpoint=true --save_freq=1000 --log_freq=10 \
 --env_eval_freq=0 --eval_steps=0 --trackio.enable=false --output_dir="$run"

ck="$run/checkpoints/001000/pretrained_model"
test -s "$ck/model.safetensors" && test -s "$ck/config.json" || exit 1
printf '%s\n' "${ck#"$PWD/"}" >pilot/latest-checkpoint.tmp
mv pilot/latest-checkpoint.tmp pilot/latest-checkpoint
echo "Ready for evaluation: $ck"
