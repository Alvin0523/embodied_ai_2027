#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p .cache/tmp out
python3 - <<'PY'
import json
from pathlib import Path
target=Path('chamber_server.local.json')
config=json.loads(Path('chamber_server.template.json').read_text())
layout=(Path('ecm2027_sim_track')/config['layout']).absolute()
if not layout.is_file():raise SystemExit(f'Missing {layout}. Install the simulator and its LFS assets first.')
config['layout']=str(layout)
if not target.exists():
    target.write_text(json.dumps(config,indent=2)+'\n')
elif not Path(json.loads(target.read_text())['layout']).is_file():
    raise SystemExit('Invalid scene path. Update chamber_server.local.json or move it aside and rerun.')
PY
ecm2027_sim_track/.venv/bin/python iteration/export_kinematics.py
