"""Exercise scheduling, selection, export and short-run gating with no simulator."""
from pathlib import Path
from runtime_paths import root as runtime
import tempfile,json,torch
from benchmark import schedule,sweep
from fit_decoder import load_set,predict
from geometry import decode
from policy import install
from types import SimpleNamespace
from lerobot.policies.groot.groot_n1_7 import CategorySpecificMLP
from safetensors import safe_open
from eval_galbot import ck
for prefix in [4,8,16]:
    for t in range(45000):
        ix,new=schedule(t,prefix)
        assert schedule(t,prefix,50)==(t%prefix,t%prefix==0)
        assert ix==(t*30//50)%prefix
        if t>0:assert new==(ix==0 and schedule(t-1,prefix)[0]==prefix-1)
for stable in [False,True]:
    with tempfile.TemporaryDirectory() as tmp:
        def trial(model,path,prefix,steps):
            assert steps in (3750,45000)
            winner=model=='adamw' and stable
            return dict(directory=path.name,complete=steps==45000,steps=steps,prefix=prefix,score=2 if winner else 0,points={'1b_lid_stable_open':winner})
        sweep(Path(tmp),{k:k for k in ['expanded','adamw','pilot']},trial,lambda k,d:k)
        results=json.loads((Path(tmp)/'summary.json').read_text())
        assert len(results)==5+stable
        if stable:assert results[-1]['complete'] and results[-1]['model']=='adamw'
data=load_set([12],[0,3,5])
for name in ['decoder','adamw']:
    m=torch.load(runtime/'final'/(name+'.pt'),weights_only=True)
    h=SimpleNamespace(action_decoder=CategorySpecificMLP(11,1024,1024,132),config=SimpleNamespace())
    with torch.no_grad(), safe_open(str(Path(ck)/'model.safetensors'),framework='pt') as f:
        for key,t in h.action_decoder.named_parameters():
            t[10].copy_(f.get_slice('_groot_model.action_head.action_decoder.'+key)[10])
        install(h,m)
        y=h.action_decoder(data['first'],torch.full((3,),10))[:,:,:24]
        delta=(decode(y,data['origin'],m['mode'])-predict(m,data)).abs().max().item()
        print(name,'max error',delta)
        assert delta<.003
print('Workflow checks passed')
