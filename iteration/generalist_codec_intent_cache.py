"""Gather causal native RGB witnesses and current public proprioception for intent readouts."""
from generalist_codec_intent import ROOT,read,index,emit
from pathlib import Path
import numpy as np,time,torch
from torch.nn.functional import layer_norm
from generalist_pose_codec import features as previous_features
OLD=Path('out/joint-pilot/features')
BASE=Path('out/recheck/generalist')
DENSE=BASE.parent/'night-generalist-dense'
LAGS=(0,50,100,200,400)
CASES=('approach','preclose','carrying','terminal_preclose','terminal_carrying')
def load(p):return torch.load(p,mmap=True,weights_only=True,map_location='cpu')
def collect(row,r,target=None,seq=None):
    e=row['episode'];name=f'{e:03}.pt'
    assert r['split']=='train' and e==r['episode']
    tr=load(BASE/'tracks-v1/train'/name)
    assert tr['action_hash']==r['action_hash'] and tr['episode']==e and tr['split']=='train'
    pairs=[(load(OLD/name),load(BASE/'aligned-v1'/name)),(load(DENSE/'features'/name),load(DENSE/'aligned-v1'/name))]
    for v,h in pairs:
        assert torch.equal(v['ix'],h['ix']) and not h['dev'].any() and (v['episode']==e).all()
    allix=torch.cat([h['ix'] for _,h in pairs]);ix,order=allix.sort()
    assert ix[0]==0 and ix.diff().min()>0 and ix.diff().max()<=16
    assert min(row['pick'])>=0 and min(row['arrival'])>=0
    def events(tag):return [row['events'][v] for v in row[tag]]
    pick=events('pick');terminal=events('arrival')
    def before(event,d):return [z['start']+d for z in event]
    if target is None:target=torch.tensor([before(pick,-144),before(pick,-16),before(pick,48),before(terminal,-16),before(terminal,48)])
    actual=ix[torch.searchsorted(ix,target,right=True)-1]
    desired=actual[:,:,None]-torch.tensor(LAGS)
    use=order[torch.searchsorted(ix,desired.clamp_min(0),right=True)-1]
    past=allix[use]
    assert (past<=desired.clamp_min(0)).all() and (desired-past).max()<16
    assert torch.equal(past[:,:,0],actual)
    assert ((target-actual)>=0).all() and (target-actual).max()<16
    ids,back=use.unique(return_inverse=True)
    pieces=[];contexts=[];offset=0
    for v,h in pairs:
        selected=ids[(ids>=offset)&(ids<offset+len(v['ix']))]-offset
        offset+=len(v['ix'])
        if not len(selected):continue
        z=v['vl'][selected];mask=v['image'][selected].bool()
        assert (mask.sum(1)==192).all()
        spatial=z[mask].reshape(len(z),3,2,4,2,4,2048).float().mean((3,5))
        pieces.append(layer_norm(spatial,(2048,)).bfloat16())
        contexts.append(h['context'][selected])
    pooled=torch.cat(pieces)[back]
    ctx=torch.cat(contexts)[back[:,:,0]]
    prev=tr['feedback'][actual]
    assert torch.equal(ctx[:,:,95:98],prev[:,:,16:19])
    state=ctx.reshape(-1,5,98)
    # Remove active and passive wheel joint positions that integrate travel over time.
    clean=torch.cat([state[:,:,:19],state[:,:,23:24],state[:,:,64:]],2)
    prior=previous_features(ctx.flatten(0,1),prev.flatten(0,1))
    prop=torch.cat((clean.flatten(1),prior),1).reshape(*actual.shape,-1)
    # Final 2 values are previous accepted signed gripper targets, never the next command.
    grip=torch.cat([ctx[:,:,[18+65,18+69]],prev[:,:,14:16]],2)
    if seq is None:seq=[pick]*3+[terminal]*2
    valid=torch.tensor([[z['start']<=t<z['release'] for z,t in zip(events_now,times)] for events_now,times in zip(seq,actual.tolist())])
    hand=torch.tensor([[z['hand'] for z in items] for items in seq])
    retry=torch.tensor([[z['goal_tick']<0 for z in items] for items in seq])
    gap=torch.tensor([[z['start'] for z in items]for items in seq])-actual
    return dict(vl=pooled,prop=prop,grip=grip,actual=actual,prior_ticks=past,eligible=(desired[:,:,-1]>=0),
           loaded=valid,hand=hand,retry=retry,grip_gap=gap,episode=torch.tensor(e))
def main():
    torch.set_num_threads(1)
    source=read(ROOT/'events.json')['records'];records=index()
    assert len(source)==216
    rows=[];start=time.monotonic()
    for j,(row,r) in enumerate(zip(source,records)):
        rows.append(collect(row,r))
        if j%20==0:print('Native train episode',j,'elapsed',round(time.monotonic()-start,1),flush=True)
    arrays={k:torch.stack([m[k]for m in rows])for k in rows[0]}
    assert arrays['vl'].shape==(216,len(CASES),3,len(LAGS),3,2,2,2048)
    assert len(arrays['episode'].unique())==216
    path=ROOT/'native.pt'
    torch.save(arrays,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
    print('Ready',arrays['eligible'].all(2).sum(0),arrays['loaded'].sum((0,2)),flush=True)
if __name__=='__main__':main()
