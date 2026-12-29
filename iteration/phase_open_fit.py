"""Separate opening and extraction in the action model. Use only pre-apex targets to learn opening."""
import torch,json
from pathlib import Path
from inside_data import I
from inside_fit import Inside, F
from torch import nn
P=I.parent.parent/'phase'
def subsets(d):
    # Earliest cached observation with post-peak label bounds the aperture.
    # Use the final pre-peak sample as a conservative upper bound on all action chunks.
    index=d['episode'].long()
    pre=(d['phase']<2)&(d['offset']<0)
    last=torch.full((int(index.max())+1,),-1,dtype=torch.long)
    last.scatter_reduce_(0,index[pre],d['ix'][pre],'amax')
    first=torch.full_like(last,10**6)
    near=d['phase']==1
    first.scatter_reduce_(0,index[near],d['ix'][near],'amin')
    keep=pre&(d['ix']+15<=last[index])&(d['offset']+15<0)&(d['target'][:,:,22]>0).all(1)
    assert torch.all(d['target'][keep,:,22]>0)
    return keep,(d['ix']>=first[index]-84).float()
def fit(short=False,intent=False):
    assert not intent or short
    torch.manual_seed(225)
    d=torch.load(I/'cache.pt',map_location='cpu',weights_only=True)
    keep,switch=subsets(d)
    out=P/('intent' if intent else 'short' if short else 'opening')
    if short:
        original=json.loads((P/'opening.json').read_text())
        expected=json.loads((P/'instruction.json').read_text())['opening']
        found=torch.zeros_like(keep)
        for eid in d['episode'][keep].unique().tolist():
            z=torch.load(P/'encoded'/f'{eid:03d}.pt',map_location='cpu',weights_only=True)
            j=z['j']
            assert z['prompt']==expected and z['ep']==eid and (d['episode'][j]==eid).all()
            assert torch.equal(d['ix'][j],z['t']) and not found[j].any()
            d['vis'][j]=z['vis']
            found[j]=True
        assert torch.equal(found,keep)
        print('Matched re-encoding',int(found.sum()),flush=True)
    tr=(keep & ~d['dev']).nonzero().flatten();va=(keep & d['dev']).nonzero().flatten()
    n=d['episode'][tr].unique()
    assert not torch.isin(n,d['episode'][va].unique()).any()
    print('Lid only',len(tr),len(n),'dev',len(va),'right close labels',int((d['target'][tr,:,22]<0).sum()),flush=True)
    x=torch.cat([d[k] for k in ('vis','arm','body')],1)
    mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(.02)
    x=((x-mx)/sx).clamp(-5,5)
    y=d['target'].view(len(x),4,4,23).mean(2)
    my=y[tr,:,:21].mean((0,1));sy=y[tr,:,:21].std((0,1)).clamp_min(.035)
    norm=(y[:,:,:21]-my)/sy
    gates=torch.cat([(y[:,:,21:]<0).float(),(y[:,:,18:21].norm(dim=-1,keepdim=True)<.02).float()],2)
    # Two observed cues for approach completion and onset of raising the lid.
    labels=torch.stack([switch,(d['phase']==1).float()],1)
    if intent:
        from hand_intent import Intent,targets
        goal,mask=targets(d,tr)
        model=Intent()
    else:model=Inside()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    best=float('inf')
    for epoch in range(original['epoch'] if short else 34):
        model.train()
        for j in tr[torch.randperm(len(tr))].split(256):
            u=x[j].clone()
            u[:,768:]+=torch.randn_like(u[:,768:])*.10
            if intent:p,g,c,predicted=model(u,report=True)
            else:p,g,c=model(u)
            err=F.smooth_l1_loss(p,norm[j],reduction='none')
            loss=err[:,:,:6].mean()+.35*err[:,:,6:18].mean()+.4*err[:,:,18:].mean()+.32*F.binary_cross_entropy_with_logits(c[:,:2],labels[j])+.25*F.binary_cross_entropy_with_logits(g,gates[j])
            if intent:
                valid=mask[j]
                loss=loss+.35*F.smooth_l1_loss(predicted[valid],goal[j][valid])
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        model.eval()
        with torch.no_grad():
            p,g,c=model(x[va]);dist=((p*sy+my)-y[va,:,:21])[:,0,:6].reshape(-1,2,3).norm(dim=-1)
            near=d['phase'][va]==1
            left,right=dist[near].mean(0).tolist()
            err=float(((c[:,0]>0)!=switch[va].bool()).float().mean())
            score=left+right+.08*err
            if (not short and score<best) or (short and epoch+1==original['epoch']):
                best=score
                info=dict(seed=225,epoch=epoch+1,episodes=len(n),dev_episodes=len(d['episode'][va].unique()),windows=len(tr),validation_windows=len(va),dev_lift_left_m=left,dev_lift_right_m=right,dev_transition_error=err,training_right_close=0)
                if intent:info.update(future_steps=[12,24,36],goal_loss=.35,valid_pairs=mask[tr].sum(0).tolist())
                torch.save(dict(net=model.state_dict(),mx=mx,sx=sx,my=my,sy=sy,info=info),out.with_suffix('.pending'))
            if epoch%8==0:print('Epoch',epoch+1,left,right,err,flush=True)
    obj=torch.load(out.with_suffix('.pending'),weights_only=True)
    model.load_state_dict(obj['net'])
    assert all(torch.isfinite(z).all() for z in model(x[va]))
    (out.with_suffix('.pending')).replace(out.with_suffix('.pt'))
    out.with_suffix('.json').write_text(json.dumps(obj['info'],indent=2))
    print('Ready',obj['info'],flush=True)
if __name__=='__main__':
    import sys
    fit('--short' in sys.argv,'--intent' in sys.argv)
