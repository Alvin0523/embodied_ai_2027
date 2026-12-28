"""Frozen held-out prediction differences relative to rest and previous commands."""
from generalist_audit import D,read,write
from generalist_audit_modality import ROOT,CACHE,canonical,unpack
import torch,numpy as np

def analyze():
    torch.set_num_threads(1)
    match=read(ROOT/'matches.json')
    jid=(ROOT/'job.id').read_text().strip()
    y,idx,w=canonical(match)
    z=[]
    for i,ep in enumerate(match['episodes']):
        d=unpack(CACHE/f'{ep:03d}.pt')
        z.append(d['context'][match['indices'][i],:98].numpy())
    x=np.stack(z).reshape(-1,98)
    ticks=np.tile(match['query_ticks'],49)
    def summaries(p):
        out={}
        target=y[:,:4,18:20].mean(1)
        command=p[:,:4,18:20].mean(1)
        prev=x[:,95:97]
        speed=lambda a:np.linalg.norm(a,axis=1)
        dv=speed(target-prev)
        delta=speed(command-prev)
        for group,mask in [('reset',ticks==0),('initial',(ticks>0)&(ticks<=144)),('alignment',(ticks>=216)&(ticks<=432)),
                  ('distant',ticks>=504),('same_prior', (ticks>0)&(dv<.01)),
                  ('stopped',(ticks>0)&(speed(target)<.01)&(speed(prev)<.01)),
                  ('change',(ticks>0)&(dv>=.04)),
                  ('change_first_144',(ticks>0)&(ticks<=144)&(dv>=.04))]:
            truth=target[mask]-prev[mask]
            guess=command[mask]-prev[mask]
            denom=float(np.square(truth).sum())
            ratio=float((truth*guess).sum()/denom) if denom>1.e-5 else None
            out[group]=dict(n=int(mask.sum()),episodes=int(mask.reshape(49,20).any(axis=1).sum()),
                speed=float(speed(command)[mask].mean()),teacher_speed=float(speed(target)[mask].mean()),
                repeat_error=float(dv[mask].mean()),error=float(speed(command-target)[mask].mean()),
                prediction_change=float(delta[mask].mean()),accel_projection=ratio,
                lateral_error=float(abs(command[mask,1]-target[mask,1]).mean()),
                p90_lateral_error=float(np.percentile(abs(command[mask,1]-target[mask,1]),90)))
        return out
    results={}
    for i,spec in enumerate(read(ROOT/'plan.json')):
        with np.load(ROOT/jid/str(i)/'measurements.npz') as f:
            assert np.array_equal(y,f['target'])
            data=summaries(f['unaltered'])
            results[spec['name']]=data
            print(spec['name'],[(k,round(data[k]['error'],4),round(data[k]['repeat_error'],4),round(data[k]['accel_projection'] or 0,3),data[k]['n']) for k in ('initial','alignment','change_first_144','stopped')])
    write('feedback-'+jid+'.json',dict(metrics=results,
          note='Mean of four predicted planar base commands at each sampled origin. Error is Euclidean distance to the corresponding label mean. Change groups are analyst-side conditions. Projection estimates how far the predicted update moves in the true direction relative to the prior command.'))
if __name__=='__main__':analyze()

