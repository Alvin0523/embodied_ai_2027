"""Training-only feasibility study for human-demonstrated left-to-right transfers.
Never imported by the actor. Supports event sampling, never hand selection.
"""
import sys,csv,time,hashlib,json
from pathlib import Path
import numpy as np,torch
sys.path.extend(['ecm2027_sim_track','ecm2027_sim_track/.venv/lib/python3.12/site-packages'])
from generalist_codec_audit import load,train_rows
from generalist_codec_open import fingers
from generalist_codec_intent import ROOT as INTENT,runs,read,emit
from generalist_balance_rows import tags
from geometry import fk
from night_start import allowed
ROOT=Path('out/recheck/night-generalist-load-measured')
def identify(a,q,ticks):
    # Positive candidates require an intact left hold during right approach and
    # right grip continuing after left opens. No task time or objects are used.
    left,right=[runs(v<0)for v in a[:,14:16].T]
    g=q[:,[65,69]]
    measured=(g>.4)&(g<1.665)
    rows=[]
    for l,r in left:
        for i,j in right:
            if not (l+20<i<=r+16 and j>r+16):continue
            k=np.arange(max(l,i-10),min(j,r+20))
            if not len(k):continue
            pos=fk(torch.from_numpy(q[k]))[:,0].numpy()
            c,R,h=fingers(q[k],pos[...,:3,3],pos[...,:3,:3])
            mid=c.mean(2)
            gap=np.linalg.norm(mid[:,1]-mid[:,0],axis=-1)
            m=int(np.argmin(gap));dist=float(gap[m])
            jointly=int((measured[k].all(1)&(gap<.13)).sum())
            prior=float(measured[max(l,i-20):i,0].mean())
            after=float(measured[r:min(j,r+32),1].mean())
            # The 100 mm sponge length allows opposed fingers at different ends.
            # A 30 mm margin covers pad dimensions. Geometry is only a training
            # label proxy, never independently sufficient evidence of a transfer.
            likely=(dist<.13 and prior>=.6 and after>=.6 and 0<r-i<=100)
            windows={}
            for key,u in [('left_pick',l),('right_take',i),('left_release',r)]:
                windows[key]=dict(pre=int(((ticks>=u-48)&(ticks<u)).sum()),
                    near=int(((ticks>=u-3)&(ticks<=u)).sum()),
                    forecast=int(((ticks>=u-15)&(ticks<=u)).sum()))
            rows.append(dict(left_on=int(l),left_off=int(r),right_on=int(i),right_off=int(j),
                minimum_pad_gap_mm=round(dist*1e3,2),closest_tick=int(k[m]),joint_ticks=jointly,
                prior_measured=prior,after_measured=after,overlap=int(r-i),likely=bool(likely),visual=windows))
    return rows
def main():
    torch.set_num_threads(1);assert __debug__ and allowed(ROOT)
    tab=tags();data=[];start=time.monotonic()
    for j,row in enumerate(train_rows()):
        i=int(row['episode']);assert row['split']=='train' and allowed(ROOT)
        _,a,q,_=load(row)
        records=identify(a,q,tab[i][:,1])
        data.append(dict(episode=i,batch=row['batch'],action_hash=row['action_hash'],candidates=records))
        if (j+1)%100==0:print('public recordings',j+1,round(time.monotonic()-start,2),flush=True)
    assert len(data)==802
    # Only at assessment time compare with independent measured training trajectories.
    gt=read(INTENT/'events.json')['records']
    exact={e['episode']:e for e in gt}
    assert len(exact)==216 and set(exact)<=set(tab)
    truth={}
    for e,r in exact.items():
        s=[v for v in r['events'] if not v['ambiguous'] and v['object']==1]
        truth[e]=[(u['start'],v['start']) for u,v in zip(s,s[1:]) if u['hand']==0 and v['hand']==1
                    and u['start']<v['start']<u['release']<v['release']]
    matched=[];support=[];missed=[];other=[]
    for r in data:
        e=r['episode']
        for b in r['candidates']:
            if b['likely']:support.append((e,b))
            if e in truth:
                b['attributed']=bool((b['left_on'],b['right_on'])in truth[e])
                if b['attributed'] and b['likely']:matched.append(e)
                elif b['likely']:other.append(e)
        if e in truth:
            for l,i in truth[e]:
                if not any(x['likely'] and x['left_on']==l and x['right_on']==i for x in r['candidates']):missed.append(e)
    audit=dict(candidates=sum(len(v['candidates']) for v in data),likely=len(support),episodes=len(set(e for e,b in support)),
        matched=matched,other=other,missed=missed,
        measured_truth=sum(map(len,truth.values())),with_overlap=sum(b['joint_ticks']>0 for e,b in support))
    for batch in sorted({r['batch']for r in data}):
        batch_rows=[r for r in data if r['batch']==batch]
        audit['batch_'+batch]=dict(episodes=len(batch_rows),likely=sum(v['likely'] for r in batch_rows for v in r['candidates']))
    any_stats=lambda key:{f:sum(b['visual'][key][f] for e,b in support) for f in ('pre','near','forecast')}
    audit['visual']={key:any_stats(key) for key in ['left_pick','right_take','left_release']}
    print('Audit',audit,flush=True)
    emit(ROOT/'handoff-study.json',dict(split='train',notes='Public actions, measured finger joints and authored FK geometry only. Verify the grasped object posthoc where training-only state exists. Never an inference input. No development or test windows used.',audit=audit,records=data))
if __name__=='__main__':main()

