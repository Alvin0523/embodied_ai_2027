"""How far future labels extend across measured transport. Offline training set only."""
from pathlib import Path
import sys
import numpy as np,torch
from scipy.spatial.transform import Rotation
from generalist_audit import write,read,BASE
from generalist_audit_v2 import digest_file
from generalist_codec_intent import index,raw,NAMES
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
ROOT=BASE/'generalist-render/intent'
CACHE=BASE/'generalist-audit/horizon-samples.npz'
LEADS=np.array([16,48,80,112,144,176,208,240,288,352,432,512])
CASES=('first_early','first_pre','first_after','final_pre','final_after','first_close','final_close','first_support','final_support')
def load(p):return torch.load(p,mmap=True,map_location='cpu',weights_only=True)
def build():
    torch.set_num_threads(1)
    events=read(ROOT/'events.json')['records']
    native=load(ROOT/'native.pt')
    assert native['actual'].shape==(216,5,3)
    rows=[]
    for j,(meta,e) in enumerate(zip(index(),events)):
        i=meta['episode']
        assert e['episode']==i==int(native['episode'][j]) and meta['split']=='train'
        a,q,w,rot,root,obj,_=raw(meta)
        assert len(obj)==meta['frames']==e['frames']
        check=load(ROOT.parent/'targets-v1/train'/f'{i:03}.pt')
        assert check['episode']==i and check['action_hash']==meta['action_hash'] and check['split']=='train'
        first=[e['events'][v]for v in e['pick']]
        final=[e['events'][v]for v in e['arrival']]
        for k in range(3):
            assert first[k]['object']==final[k]['object']==k and final[k]['goal_tick']>=0
            start=np.array([first[k]['start'],final[k]['start'],first[k]['first'],final[k]['first']])
            when=np.r_[native['actual'][j,:,k].numpy(),start]
            edge=np.array([first[k]['start']]*3+[final[k]['start']]*2+start[:2].tolist()*2)
            assert (when>=0).all()
            pos=obj[:,k,:3].astype(float)
            anchor=pos[first[k]['start'],:2]
            # Nominal object travel direction estimated from measured pickup and
            # arrival regions. No part of this code is imported by a policy.
            dest=pos[final[k]['goal_tick'],:2]if k==0 else obj[25,0,:2]
            span=np.linalg.norm(dest-anchor)
            if span<.15:raise ValueError((i,k,span))
            axis=(dest-anchor)/span
            for case,at in enumerate(when):
                event=first[k] if case in (0,1,2,5,7) else final[k]
                ids=at+LEADS
                valid=ids<len(a)
                future=np.minimum(ids,len(a)-1)
                travel=(pos[future,:2]-pos[at,:2])@axis
                extent=(pos[future,:2]-anchor)@axis/span
                base=(root[future,:2]-root[at,:2])@axis
                # Classify the earliest horizon with sustained 50 mm motion along the task axis.
                steps=(pos[at:,:2]-pos[at,:2])@axis
                clear=np.flatnonzero(np.convolve((steps>.05).astype(int),np.ones(12,dtype=int),'valid')==12)
                cross=int(clear[0])if len(clear) else -1
                # Independent frame check of current and 112-tick targets.
                if at+112<len(a):
                    ledger=check['interactive'][at,[0,2]].numpy()
                    start_index=(19,1,10)[k]
                    relative=ledger[:,start_index:start_index+3]
                    observed=Rotation.from_quat(root[at,3:]).apply(relative[1]-relative[0])
                    assert np.max(np.abs(observed-(pos[at+112]-pos[at])))<2.e-6
                rows.append(dict(episode=i,kind=k,case=case,at=at,cross=cross,span=span,
                                 close=edge[case]-at,release=event['release']-at,arrive=final[k]['goal_tick']-at,
                                 valid=valid,travel=travel,extent=extent,base=base,retry=event['goal_tick']<0))
        if j%50==0:print('Read',j+1,flush=True)
    assert len(rows)==216*3*len(CASES)
    np.savez(CACHE,**{k:np.stack([r[k]for r in rows]) for k in rows[0]},leads=LEADS,
             event_sha=digest_file(ROOT/'events.json'))

def summary():
    with np.load(CACHE,allow_pickle=False)as z:
        assert z['event_sha']==digest_file(ROOT/'events.json') and np.array_equal(z['leads'],LEADS)
        out={}
        def stats(v):
            if not len(v):return None
            return np.percentile(v,[10,50,90]).round(3).tolist()
        for case,name in enumerate(CASES):
            group={}
            for k,kind in enumerate(NAMES):
                sel=(z['case']==case)&(z['kind']==k)
                assert sel.sum()==216 and len(set(z['episode'][sel]))==216
                cross=z['cross'][sel]
                dur=z['arrive'][sel]
                g=dict(n=216,p10_med_p90_close=stats(z['close'][sel]),retries=int(z['retry'][sel].sum()),
                       first_50mm_sustained=stats(cross[cross>=0]),no_sustained=int((cross<0).sum()),
                       delivery=stats(dur),span=stats(z['span'][sel]),horizon={})
                for h,lead in enumerate(LEADS):
                    valid=sel&z['valid'][:,h]
                    x=z['travel'][valid,h]
                    b=z['base'][valid,h]
                    p=z['extent'][valid,h]
                    g['horizon'][int(lead)]=dict(n=len(x),signed_object_m=stats(x),signed_base_m=stats(b),
                       object_forward_50=int((x>.05).sum()),object_back_50=int((x<-.05).sum()),
                       motion_100=int((x>.1).sum()),motion_200=int((x>.2).sum()),
                       base_forward_50=int((b>.05).sum()),base_back_50=int((b<-.05).sum()),
                       halfway=int((p>.5).sum()),ever_arrived=int((dur<=lead).sum()))
                if name in ('first_close','first_pre','first_after','final_close'):
                    print(name,kind,g['first_50mm_sustained'],g['delivery'],
                          [g['horizon'][t]['object_forward_50']for t in [48,112,176,240,352,432]],
                          'base',[g['horizon'][t]['base_forward_50']for t in [48,112,176,240,352,432]])
                group[kind]=g
            out[name]=group
        write('horizon.json',dict(study='Measured training geometry, 216 episodes only. The task axis is fixed from initial pickup to chamber or measured exterior goal. Signed distances are horizontal metres projected onto this axis. A horizon can include later releases, especially for the sponge. This quantifies label availability only.',cases=out))
if __name__=='__main__':
    if not CACHE.exists() or '--refresh' in sys.argv:build()
    summary()

