"""Keep transferred artifacts separate from features fitted on a new checkpoint."""
import os
from pathlib import Path

root = Path(os.environ.get("ECM_ITERATION_ROOT", "iteration"))
