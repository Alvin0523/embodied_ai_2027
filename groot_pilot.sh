#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p pilot .cache/{pip,hub,tmp}
exec > >(tee -a pilot/run.log) 2>&1
export CUDA_VISIBLE_DEVICES=0 HF_HUB_CACHE="$PWD/.cache/hub" PIP_CACHE_DIR="$PWD/.cache/pip" TMPDIR="$PWD/.cache/tmp" PYTHONUNBUFFERED=1
nvidia-smi -i 0 --query-gpu=name,memory.free --format=csv
if [[ ! -s pilot/root || ! -f "$(cat pilot/root)/meta/info.json" ]]; then
ecm2027_sim_track/.venv/bin/python pilot_data.py
fi
root=$(cat pilot/root)
source .train-env/bin/activate
if [[ ! -x .train-env/bin/lerobot-train ]]; then
python -m pip install 'lerobot[groot,training] @ git+https://github.com/huggingface/lerobot.git@e536ac5e4b6f692a05f69b40078ea16ce2faa8fd'
fi
python -m pip freeze >pilot/packages.txt
python pilot_data.py "$root"
python -c 'import torch; print(torch.cuda.get_device_name(0))'
python train_galbot.py --dataset.repo_id=local/ecm27 --dataset.root="$root" --dataset.video_backend=pyav \
 --policy.type=groot --policy.device=cuda --policy.base_model_path=nvidia/GR00T-N1.7-3B \
 --policy.embodiment_tag=new_embodiment --policy.chunk_size=16 --policy.n_action_steps=16 \
 --policy.use_relative_actions=false --policy.use_bf16=true --policy.push_to_hub=false \
 --batch_size=1 --steps=20 --policy.max_steps=20 --policy.warmup_ratio=0.05 --save_checkpoint=true --save_freq=20 --log_freq=1 \
 --env_eval_freq=0 --eval_steps=0 --trackio.enable=false --output_dir="$PWD/pilot/run-$(date +%s)"
