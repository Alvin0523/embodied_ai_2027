"""Fast local checks before starting a GPU job. Does not load the model."""
from pathlib import Path
import json
import os
import subprocess
from artifacts import verify

for name in ['.train-env/bin/python','ecm2027_sim_track/.venv/bin/python',
             'chamber_server.local.json','iteration/kinematics.json']:
    if not Path(name).is_file():
        raise SystemExit(f'Missing {name}. Follow the server setup in README.md.')
rev=subprocess.check_output(['git','-C','ecm2027_sim_track','rev-parse','HEAD'],text=True).strip()
if rev!='9759226b84e46bb157df43878368c5a8b226f6b5':
    raise SystemExit(f'Unexpected simulator revision {rev}')
if not Path(json.loads(Path('chamber_server.local.json').read_text())['layout']).is_file():
    raise SystemExit('Local scene file is missing.')
latest=Path("pilot/latest-checkpoint")
if os.environ.get("ECM_CHECKPOINT") or latest.is_file():
    checkpoint=Path(os.environ.get("ECM_CHECKPOINT") or latest.read_text().strip())
    for name in ["model.safetensors","config.json","policy_preprocessor.json","policy_postprocessor.json"]:
        if not (checkpoint/name).is_file():
            raise SystemExit(f"Missing checkpoint component: {checkpoint/name}")
    info=json.loads(Path("pilot/batch1_16/meta/info.json").read_text())
    if (info["total_episodes"],info["total_frames"]) != (16,81824):
        raise SystemExit("Expected the 16-episode batch 1 dataset")
    print("Fresh checkpoint and dataset checked",checkpoint)
else:
    verify()
