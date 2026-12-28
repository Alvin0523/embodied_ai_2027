"""One developer-only process with a private recorder and the local pre-grasp audit reference."""
import os
import generalist_demo_late_audit as audit
from night_generalist_isolated import folder_root,worker
if __name__=='__main__':
    name='night-generalist-handoff-v6-dev601'
    assert os.environ['ECM_EXPERIMENT']==name
    audit.ROOT=folder_root(name)
    worker()

