"""Offline sensitivity only. Compare the same development rows and frozen weights."""
import json
from pathlib import Path
import torch
from mv_fit import MultiView, D, photos

def metrics(y, prediction, t):
    err = (prediction[:, :, 3:6] - y[:, :, 3:6]).norm(dim=-1) * 1000
    closed = prediction[:, 0, 22] > 0
    early = (t < -8) & (y[:, 0, 22] > 0)
    onset = (t >= 0) & (t <= 8)
    return dict(approach=float(err[t < -20, :4].mean()),
                near=float(err[(t >= -20) & (t <= 8), :4].mean()),
                mean16=float(err.mean()), false_close=float(closed[early].float().mean()),
                onset_recall=float(closed[onset].float().mean()))

@torch.inference_mode()
def run():
    d=torch.load(D/'data.pt', mmap=True, weights_only=True, map_location='cpu')
    idx=d['j'][d['dev'][d['j']]]
    t=d['t'][idx]
    y=d['a'][idx]
    assert len(d['ep'][idx].unique())==49
    assert (d['ep'][idx]==d['ep'][idx-2]).all()
    assert (d['ep'][idx]==d['ep'][idx+4]).all()
    assert (d['t'][idx+4]-t==16).all()
    results={}
    for mode in (False, True):
        members=[]
        for seed in (0,1):
            n=2*int(mode)+seed
            z=torch.load(D/'models'/f'{n}.pt',weights_only=True,map_location='cpu')
            info=z['info']
            assert info['k']==n and info['paired']==mode
            net=MultiView()
            net.load_state_dict(z['net'])
            net.eval()
            rows=[]
            for i in idx.split(48):
                x=d['x'][i]
                pred,latent,body,dz=net(photos(d['im'],i),x)
                masked=net.decode(latent,body,torch.zeros_like(dz))
                rows.append(torch.stack([net.targets(o,x) for o in (pred,masked)]))
            outputs=torch.cat(rows,1)
            real=metrics(y,outputs[0],t)
            assert all(abs(info[k]-real[k]) < .003 for k in real), (info,real)
            members.append(outputs)
            results[f'fit{n}']={'original':real,'zero_motion':metrics(y,outputs[1],t)}
        combined=torch.stack(members).mean(0)
        results['paired' if mode else 'direct']={k:metrics(y,out,t) for k,out in zip(('original','zero_motion'),combined)}
    report={'scope':'Fixed-weight offline sensitivity. Zeroing the internal motion vector at inference is a distribution shift, not retraining without it. No post-policy wrist veto, no sim or action ranking.',
            'dev_episodes':49,'windows':len(idx),'fits':results}
    dest=Path('out/recheck/phase-review/motion-sensitivity.json')
    dest.with_suffix('.tmp').write_text(json.dumps(report,indent=2,allow_nan=False))
    dest.with_suffix('.tmp').replace(dest)
    print(len(idx),results['direct'],results['paired'],flush=True)
if __name__=='__main__':
    run()
