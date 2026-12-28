"""Only previous accepted public actions are added to the V3 development inputs."""
import numpy as np
import torch
from generalist_demo_devplus import (INPUTS,ROOT,TOTAL,cached,history,source,require,sha,digest)
from generalist_trajectory_codec import T,feedback

OBSERVED=INPUTS+('feedback',)


def independent_feedback(a):
    """Reconstruct the public t-1 observation independently of the training encoder."""
    out=np.zeros((len(a),19),dtype=np.float32)
    b=a[:-1]
    out[1:,:16]=b[:,:16]
    for start in (3,10):
        q=b[:,start:start+4].astype(np.float64)
        mag=np.linalg.norm(q,axis=1,keepdims=True)
        require(np.all(mag>1.e-8),'Invalid demonstration orientation')
        out[1:,start:start+4]=q/mag
    w,x,y,z=b[:,16:].T
    out[1:,16]=(w+x+y+z)*.25
    out[1:,17]=(-w+x+y-z)*.25
    out[1:,18]=(-w+x-y+z)*.25
    return torch.from_numpy(out)


def check_feedback(raw,tracked,episode):
    require(tracked.dtype==torch.float32 and tracked.shape==raw.shape and
            torch.isfinite(tracked).all() and not tracked[0].any(),'Feedback shape, finiteness or reset')
    require(torch.allclose(tracked,raw,atol=2.e-6,rtol=0),'Previous action mismatch '+str(episode))
    return (tracked-raw).abs().max().item()


def previous_for_queries(groups,queries):
    """Validate full feedback traces, then gather starts in exactly the pack order."""
    payload=torch.empty((TOTAL,19),dtype=torch.float32)
    filled=torch.zeros(TOTAL,dtype=torch.bool)
    ordered=[]
    base=[b for b in groups if b['kind']==0]
    require(len(base)==49,'Wrong episode count')
    max_error=0.
    max_context=0.
    count=0
    paths={}
    tensor_ix=torch.from_numpy(queries['ix'])
    for item in base:
        ep=item['ep']
        path=T/'dev'/f'{ep:03}.pt'
        z=cached(path)
        require(z['split']=='dev' and z['episode']==ep and z['action_hash']==item['row']['action_hash'],
                'Track provenance')
        a,q=source(item['row'])
        tracked=z['feedback']
        max_error=max(max_error,check_feedback(independent_feedback(a),tracked,ep))
        paths[str(path)]=sha(path)
        count+=len(a)
        selected=np.flatnonzero(queries['episode']==ep)
        idx=tensor_ix[selected]
        pos=torch.as_tensor(selected)
        require(not filled[pos].any(),'Duplicate assignment')
        filled[pos]=True
        payload[pos]=tracked[idx]
        # Reconstruct the observation-only history at every query, including
        # lag windows that begin before the first command in an episode.
        expected=history(torch.from_numpy(q),torch.from_numpy(a),idx)
        for b in groups:
            if b['ep']!=ep:continue
            d=cached(b['labels'])
            local=np.flatnonzero(queries['kind'][selected]==b['kind'])
            at=pos[local]
            require(d['dev'].all() and torch.equal(d['ix'],tensor_ix[at]) and
                    torch.equal(payload[at,16:19],d['context'][:,95:98]),'Context feedback alignment')
            x=d['context']
            max_context=max(max_context,(x-expected[local]).abs().max().item())
            require(torch.allclose(x,expected[local],atol=2.e-6,rtol=0),'Context mismatch')
            require(torch.equal(x[:,18:95],torch.from_numpy(q)[tensor_ix[at]]),'Measured joint row mismatch')
            summary=feedback(x,payload[at])
            require(summary.shape==(len(at),8) and torch.isfinite(summary).all() and
                    not summary[tensor_ix[at]==0].any(),'Invalid derived feedback')
        ordered.append(ep)
    require(filled.all() and len(set(ordered))==49,'Missing feedback')
    reset=tensor_ix==0
    require(int(reset.sum())==49 and not payload[reset].any(),'Reset rows must be zero')
    require((payload[~reset,3:7].norm(dim=1)>.99).all(),'Missing nonreset orientation')
    return payload,dict(episodes=len(base),traced_rows=count,query_rows=TOTAL,reset_rows=49,
        max_difference=max_error,max_history_difference=max_context,feedback_sha256=digest(payload.numpy().tobytes()),files=paths)


@torch.inference_mode()
def predict(model,inputs,alive=lambda:True):
    require(set(inputs)==set(OBSERVED),'Pass only observed fields plus feedback')
    require(all(len(v)==len(inputs['state']) for v in inputs.values()),'Unpaired input fields')
    y=[]
    for i in range(0,len(inputs['state']),32):
        if i%1024==0:require(alive(),'Stopped')
        batch={k:x[i:i+32] for k,x in inputs.items()}
        p=model.predict(batch)
        require(p.shape==(len(batch['feedback']),16,24),'Prediction shape')
        y.append(p.float())
    output=torch.cat(y).cpu()
    require(torch.isfinite(output).all(),'Invalid predictions')
    return output.numpy()

