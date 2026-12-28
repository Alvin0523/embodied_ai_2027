"""Cache only frozen visual-language outputs. Raw states go through the live GR00T state encoder at fit time."""
from joint_data import *
import torch
from ground_native import Native
from eval_galbot import task,ck
from live_model import CK
from types import SimpleNamespace
class Whole(Native):
 def __init__(self):
    assert ck==CK
    super().__init__()
 @torch.no_grad()
 def build(self,cameras,raw):
    batch={'task':[task]*len(raw),'observation.state':raw.float().clone()}
    for c in CAMS:batch['observation.images.'+c]=torch.as_tensor(cameras[c]).permute(0,3,1,2)/255.
    bi,ai=self.net.prepare_input(self.policy._filter_groot_inputs(self.pre(batch),include_action=False))
    assert (ai.embodiment_id==10).all()
    bo=self.net.backbone(bi)
    v=self.h.process_backbone_output(bo)
    assert len(v.backbone_features)==len(raw)
    return dict(vl=v.backbone_features.bfloat16(),state=ai.state.reshape(len(raw),-1).float(),att=bo.backbone_attention_mask,image=bo.image_mask)
def extract(model,r):
 i=int(r['episode'])
 p=J/'features'/f'{i:03}.pt'
 if p.exists():return
 import time
 for _ in range(60):
    if (J/"frames"/f"{i:03}.npz").is_file():break
    time.sleep(2)
 with np.load(J/'frames'/f'{i:03}.npz') as f:
    x={k:f[k] for k in CAMS}
    data={k:torch.from_numpy(f[k]) for k in ['raw','ix','prev','y']}
    data['offset']=data['ix']-int(f['g'])
 data['episode']=torch.full_like(data['ix'],i)
 items=[]
 for j in range(0,len(data['ix']),4):
    v=model.build({k:a[j:j+4] for k,a in x.items()},data['raw'][j:j+4])
    if j==0:
        check=model.build({k:a[:1] for k,a in x.items()},data['raw'][:1])
        assert torch.allclose(v['state'][:1],check['state']) and v['vl'].shape[1:]==check['vl'].shape[1:]
        sim=torch.nn.functional.cosine_similarity(v['vl'][:1].flatten().float(),check['vl'].flatten().float(),dim=0)
        print(i,'cosine',sim.item(),flush=True)
        assert sim>.98
    items.append({k:a.cpu() for k,a in v.items()})
 data.update({k:torch.cat([v[k] for v in items]) for k in items[0]})
 assert all(len(x)==len(data['ix']) and torch.isfinite(x).all() for x in data.values())
 torch.save(data,p.with_suffix('.tmp'));p.with_suffix('.tmp').replace(p)
 print('Saved',i,tuple(data['vl'].shape),flush=True)
if __name__=='__main__':
 model=Whole()
 for r in entries()[int(sys.argv[1])::8]:extract(model,r)
 print('PASS')
