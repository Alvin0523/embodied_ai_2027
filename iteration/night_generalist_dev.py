"""Score a frozen shared GR00T checkpoint across every cached development window.
No training, phase supervision or simulated action intervention.
"""
from pathlib import Path
import os,json,torch,numpy as np
from generalist_fit import pack,select
from generalist_model import Expert,unpack
from generalist_data import ROOT,manifest
from night_start import allowed,checksum
from confirm_watch import read,atomic

@torch.inference_mode()
def predict(m,d):
    p=[]
    for j in torch.arange(len(d['ix']),device='cuda').split(32):
        p.append(m.predict(select(d,j)))
    return torch.cat(p).cpu()
def main():
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    assert allowed(root) and allowed(ROOT)
    spec=read(root/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    path=Path(spec['checkpoint'])
    assert checksum(path)==spec['sha256']
    for k,v in spec['files'].items():assert checksum(Path(k))==v
    dest=root/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    dest.mkdir(parents=True)
    state=unpack(path)
    m=Expert(state['spec'],weights=state)
    rows=[r for r in manifest() if r['split']=='dev']
    assert len(rows)==49 and state['info']['episodes']==802
    data=pack(rows,dev=True)
    assert data['episode'].unique().numel()==49
    print('dev-ready',len(data['ix']),flush=True)
    y=predict(m,data)
    assert torch.isfinite(y).all()
    t=data['target'].cpu()
    np.savez(dest/'predictions.npz',episode=data['episode'].cpu().numpy(),ix=data['ix'].cpu().numpy(),code=y.numpy(),target=t.numpy())
    e=y[:,:4]-t[:,:4]
    mm=e[:,:,:6].reshape(-1,2,3).norm(dim=2).mean(0)*1000
    info=dict(study='dev',name=spec['name'],episodes=49,windows=len(t),left_mm=mm[0].item(),right_mm=mm[1].item(),
      base_error=e[:,:,18:21].norm(dim=2).mean().item(),grip_error=float(((y[:,:4,21:23]>0)!=(t[:,:4,21:23]>0)).float().mean()))
    atomic(dest/'summary.json',json.dumps(info,indent=2,allow_nan=False));print(info,flush=True)
if __name__=='__main__':main()

