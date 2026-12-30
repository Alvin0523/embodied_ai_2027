"""Independent fixed-seed preview without writing to the main sweep."""
import sys
from benchmark import run
from policy import Policy
from runtime_paths import root
from pathlib import Path
i=int(sys.argv[1])
weight,prefix=[('decoder',4),('decoder',16),('adamw',8)][i]
dest=Path(sys.argv[2]).resolve()
print('preview',weight,prefix,dest,flush=True)
model=Policy(root/'final'/(weight+'.pt'),'cuda')
run(model,dest,prefix,5000)
