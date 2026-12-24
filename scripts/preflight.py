"""Fast local checks before starting a GPU job. Does not load the model."""
from pathlib import Path
import json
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
verify()
