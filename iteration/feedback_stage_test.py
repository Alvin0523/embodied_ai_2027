"""CPU-only resource audit. No action predictions, no simulated score or deployed code."""
from pathlib import Path
import sys,json,os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
root=Path(os.environ['CANDIDATE_ROOT']).resolve(strict=True)
os.chdir(root);sys.path[:]=[str(root),str(root/'iteration')]+[s for s in sys.path if 'site-packages'in s or '/usr/lib/'in s or s.endswith('python312.zip') or '.cache/tree-libs'in s]
sys.path=[p for p in sys.path if 'ecm2027_sim_track'not in p]
print('cwd',os.getcwd(),flush=True)
os.environ.update(HF_HUB_CACHE=str(root/'.cache/hub'),HF_HUB_OFFLINE='1',ECM_CHECKPOINT='pilot/batch-1798098725/checkpoints/001000/pretrained_model')
import torch,numpy as np
from unittest.mock import patch
from types import SimpleNamespace
BASE=Path.cwd()
seen=set()
def accessed(event,args):
    if event!='open':return
    p=args[0]
    if not isinstance(p,str):return
    s=p.removeprefix(str(BASE)+'/')
    if s.startswith(('out/','pilot/','iteration/')) and not s.endswith(('.py','.pyc')):
        seen.add(s)
sys.addaudithook(accessed)
try:
    from galbot_client.hybrid_backend import Factory,Profile
    from joint_eval import Joint
    shared=SimpleNamespace()
    def feature_placeholder(self,i,step,**kw):
        self.mode='head'
        self.seed=0
        self.trace=[]
        self.m=shared
    toCPU=lambda v,*a,**k:v
    def redirected(fn):
        def copy(obj,*args,**kw):
            def device(s):return 'cpu' if isinstance(s,(torch.device,str)) and str(s).startswith('cuda') else s
            kw={k:device(v)if k=='device' else v for k,v in kw.items()}
            return fn(obj,*map(device,args),**kw)
        return copy
    with patch.object(torch.Tensor,'to',redirected(torch.Tensor.to)),patch.object(torch.nn.Module,'to',redirected(torch.nn.Module.to)),patch.object(Joint,'__init__',feature_placeholder),patch.object(torch.nn.Module,'cuda',toCPU),patch.object(torch.Tensor,'cuda',toCPU):
        pool=Factory(Profile(lift='pose',insertion='momentum'))
        a,b=pool(),pool()
        assert a is not b and a.p is not b.p and a.p.m is b.p.m
        assert a.p.finish is not b.p.finish and a.p.finish.seat is not b.p.finish.seat
        assert a.p.finish.sponge is not b.p.finish.sponge
        assert a.p.wrist is not b.p.wrist and a.p.spatial is not b.p.spatial and a.later is not b.later
        assert a.p.ensemble[0][0] is b.p.ensemble[0][0]
        print('CPU wrapper cloning passed, GR00T omitted',len(pool.memo))
finally:
    paths=sorted(seen)
    print('resources',len(paths))
    print('final audit',paths[-3:])
