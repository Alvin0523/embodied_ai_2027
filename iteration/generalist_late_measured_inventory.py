"""Training-only inventory of potential sponge starts and measured retries. No actor code."""
from generalist_late_measured_handoff import *
from generalist_demo_late_targets import raw,index
from generalist_balance_rows import MIX
from generalist_codec_late import LATE
from generalist_late_data import sha
OUT=ROOT/'handoff'
HAND=('left','right')
def proposals(a,q):
    # Every commanded closure must include an observed descent to table height.
    # Exclude high table-independent events, but keep unheld attempts for audit.
    candidates=[]
    for arm in (0,1):
        for u,v in runs(a[:,14+arm]<0):
            if v-u<8:continue
            onset=np.arange(max(0,u-4),min(v,u+18))
            k=np.arange(u,min(u+140,v))
            stack=np.unique(np.r_[onset,k])
            candidates.append((arm,int(u),int(v),onset,k,stack))
    if not candidates:return []
    ticks=np.unique(np.concatenate([r[-1]for r in candidates]))
    pos=fk(torch.from_numpy(q[ticks]))[:,0].numpy()
    pads=fingers(q[ticks],pos[...,:3,3],pos[...,:3,:3])[0].mean(2)
    rows=[]
    for arm,u,v,onset,k,stack in candidates:
        around=pads[np.searchsorted(ticks,onset),arm]
        p=pads[np.searchsorted(ticks,k),arm]
        local=q[k,65+4*arm]
        low=float(around[:,2].min())
        raised=p[:,2]-low
        supported=(local>.40)&(local<1.665)
        grip_lift=max([int(b-a)for a,b in runs((raised>.06)&supported)],default=0)
        if not .70<=low<=.815:continue
        good=.725<=low<=.797 and grip_lift>=10
        j=int(np.argmin(around[:,2]))
        rows.append(dict(arm=arm,onset=u,release=v,low_mm=round(1000*low,2),
                pad=around[j],rise_mm=round(1000*float(raised.max()),2),grip_lift_ticks=grip_lift,likely=bool(good)))
    return sorted(rows,key=lambda z:z['onset'])
def measured(row,meta,r):
    a,q,w,R,b,pose,lid=raw(row)
    x=pose[:,1,:3];event=meta['first_interior'];n=len(x)
    gt=torch.load(LATE/'train'/f"{row['episode']:03d}.pt",weights_only=True,map_location='cpu')
    assert gt['action_hash']==row['action_hash'] and gt['split']=='train'
    hold=gt['held'].numpy()
    assert x[event,0]<-.1 and x[event,2]<1.2
    starts={}
    for arm in (0,1):
        for u,v in runs(a[:,14+arm]<0):
            if u>=event or v-u<8:continue
            # A recorded table sponge, near an actually commanded finger midpoint.
            # This assessment alone can assign an outcome. It is never used by an actor.
            if x[u,0]<.1 or abs(x[u,2]-.765)>.04:continue
            t=np.arange(max(0,u-4),min(v,u+20))
            pad=fingers(q[t],w[t],R[t]@np.diag([1.,-1.,-1.]))[0][:,arm].mean(1)
            near=np.linalg.norm(pad-x[t],axis=1)
            if near.min()>.09:continue
            # Verify a same-hand hold or a continuous episode through an overlapping
            # handoff. The other hand must actually take support before the first releases.
            avail=np.flatnonzero(hold[u:min(v,event+1),arm])
            completed=False;linked=False;confidence='unresolved'
            if len(avail):
                last=int(avail[-1]+u)
                if hold[event,arm] and u<=event<v:completed=True
                elif last<event:
                    overlap=np.where((hold[u:last+1,arm]&hold[u:last+1,1-arm]))[0]
                    if len(overlap) and hold[event,1-arm]:
                        s=int(overlap[-1]+u)
                        # Require a single uninterrupted receiving command through entry.
                        linked=bool((a[s:event,15-arm]<0).all())
                        completed=linked
            if completed:confidence='held_entry'
            elif v<event and abs(x[v,2]-.765)<.05 and x[v,0]>.10:
                # Count a retry only after confirming a later measured table attempt.
                confidence='possible_retry'
            starts[int(arm),int(u)]=dict(measured=confidence,attribution=linked,
                min_gap_mm=round(1e3*float(near.min()),2),support_ticks=len(avail),
                first_interior=int(event),end=int(v),arm=arm,onset=int(u))
    for z in starts.values():
        if z['measured']=='possible_retry':
            later=any(other['onset']>=z['end'] and other['measured']=='held_entry'for other in starts.values())
            z['measured']='retry'if later else'unresolved'
    return starts
def counts(rows):
    import collections
    c=collections.Counter()
    for row in rows:
        for z in row['events']:
            k=HAND[z['arm']]
            c[k,'public']+=int(z['likely'])
            if row['measured']:
                c[k,'verified_public']+=int(z['likely'])
                c[k,z['status']]+=1;c[k,'public_'+z['status']]+=int(z['likely'])
                if z['linked']:c[k,'linked_entry']+=1
            if z['likely'] and z['transfer']:c[k,'transfers']+=1
    return {h:{k:v for (hand,k),v in c.items() if hand==h} for h in HAND}
def main():
    assert __debug__ and allowed(OUT) and not (OUT/'inventory.json').exists()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);start=time.monotonic()
    tab=tags();refs={r['episode']:r for r in index()}
    records={r['episode']:r for r in read(LATE/'index.json')['records']}
    transfer={r['episode']:r['candidates']for r in read(ROOT/'handoff-study.json')['records']}
    assert len(refs)==len(records)==216 and len(transfer)==802
    rows=[]
    for j,r in enumerate(train_rows()):
        assert allowed(OUT)
        e=int(r['episode']);_,a,q,_=load(r)
        prop=proposals(a,q);ticks=tab[e][:,1]
        assert len(a)==int(r['frames'])
        gt=measured(refs[e],records[e],r)if e in refs else {}
        for z in prop:
            arm=z['arm'];t=z['onset'];key=arm,t
            b=gt.get(key)
            z['status']=b['measured'] if b else ('unrelated' if e in refs else 'unverified')
            z['linked']=bool(b and b['attribution'])
            z['matched']=b
            z['transfer']=next((x for x in transfer[e] if x['left_on']==t and x['likely']),None)if not arm else None
            z['starts']=np.sort(ticks[(ticks>=t-48)&(ticks<=t+12)])
        rows.append(dict(episode=e,batch=r['batch'],split='train',action_hash=r['action_hash'],
            measured=e in refs,events=prop,truth=list(gt.values())))
        if (j+1)%200==0:print('Public cue audit',j+1,round(time.monotonic()-start,2),flush=True)
    summary=counts(rows);print('Totals',summary)
    for hand in (0,1):
        for status in ['held_entry','retry','unresolved']:
            eids=[i['episode']for i in rows for z in i['truth']if z['arm']==hand and z['measured']==status]
            print(HAND[hand],status,len(eids),len(set(eids)),eids[:14],flush=True)
    pins=[Path(__file__),ROOT/'handoff-study.json',LATE/'index.json',MIX/'queries.npz',MIX/'cohorts.json']
    emit(OUT/'inventory.json',dict(split='train',episodes=802,summary=summary,records=rows,sources={str(p):sha(p)for p in pins},
       notes='Training-only worktable cues use measured forward kinematics, observed jaw position and action history. Likely requires table-level finger descent and measured partial-closure lift. Public-only examples have no successful or retry labels. Measured held_entry is within a single grasp command through entry or a verified overlapping transfer. Retry requires a preserved table sponge and a later held_entry from a new worktable attempt.'))
if __name__=='__main__':main()

