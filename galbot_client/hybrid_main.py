"""Offline GalBot hybrid participant entrypoint. Only the evaluator is contacted."""
import json
import os
import sys
from pathlib import Path


def main():
    if not os.environ.get('ECM27_EVAL_ENDPOINT'):
        raise ValueError('ECM27_EVAL_ENDPOINT must be provided by the evaluator')
    root = Path.cwd()
    sys.path.insert(0,str(root/'iteration'))
    os.environ.update(HF_HUB_CACHE=str(root/'.cache/hub'),HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      NO_ALBUMENTATIONS_UPDATE='1',
                      ECM_CHECKPOINT='pilot/batch-1798098725/checkpoints/001000/pretrained_model')
    from .hybrid_backend import Hybrid, Profile
    from .client import run
    selected = root / 'hybrid-profile.json'
    profile = Profile(**json.loads(selected.read_text())) if selected.is_file() else Profile()
    run(Hybrid(profile,seed=3982), prefix=4, wire_dim=20)


if __name__ == '__main__':
    main()
