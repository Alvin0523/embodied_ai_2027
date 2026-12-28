"""Separate Dec 28 evening follow-up. Keep the prior campaign closed."""
import time
from pathlib import Path
from datetime import datetime,timezone,timedelta
from packing_slots import D,ROOT
from confirm_watch import S
BASE=Path('out/recheck/evening')
deadline=datetime(2026,12,28,23,59,tzinfo=timezone(timedelta(hours=8))).timestamp()
def alive():
    return time.time()<deadline and not any((p/'STOP').exists() for p in
        [BASE,BASE.parent,ROOT,D,S,S.parent,*map(Path,['out/finish','out/carry','out/wipe','out/joint-pilot','out/joint-drive','out/transfer'])])
