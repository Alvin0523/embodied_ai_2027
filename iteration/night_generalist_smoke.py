from generalist_fit import smoke
from pathlib import Path
import os
smoke(Path('out/recheck')/os.environ['ECM_EXPERIMENT'])
