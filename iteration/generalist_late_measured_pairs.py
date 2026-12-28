"""Offline verified pickup pairs and transfer-window inventory. Excludes every non-training recording."""
from generalist_late_measured_inventory import *
from scipy.optimize import linear_sum_assignment
from collections import Counter
OUTCOME={'unverified':-2,'unresolved':-1,'unrelated':0,'retry':1,'held_entry':2}
ROLES={'worktable':0,'handoff_start':1,'right_take':2,'left_release':3}
def block(z,role='worktable'):
    # Query offsets are relative to the corresponding command transition,
    # independent of the episode clock. Labels are for offline indexing only.
    a=np.asarray(z['starts'],dtype=np.int64)
    return np.column_stack([np.full(len(a),z['episode']),a,np.full(len(a),ROLES[role]),
          np.full(len(a),z['arm']),np.full(len(a),z['onset']),a-z['onset'],
          np.full(len(a),OUTCOME[z['status']]),np.full(len(a),int(z['batch']))]).astype('int64')
def count(a):
    return dict(rows=len(a),episodes=len(np.unique(a[:,0])),unique_windows=len(np.unique(a[:,:2],axis=0)),
        near=int(((a[:,5]>=-3)&(a[:,5]<=0)).sum()),pre=int(((a[:,5]>=-48)&(a[:,5]<0)).sum()),
        forecast=int(((a[:,5]>=-15)&(a[:,5]<=0)).sum()))
def pair(rows):
    # Bipartite event-level matching without replacement. Require the same
    # verified outcome and batch, and prefer exact query-offset overlap.
    # No mirrored or fabricated observations or commands.
    ll=[z for z in rows if z['arm']==0];rr=[z for z in rows if z['arm']==1]
    a=[block(z)for z in ll];b=[block(z)for z in rr]
    score=np.full((len(a),len(b)),-1.e6);match={}
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            if ll[i]['episode']==rr[j]['episode'] or ll[i]['batch']!=rr[j]['batch'] or ll[i]['status']!=rr[j]['status']:continue
            offsets,ix,jx=np.intersect1d(x[:,5],y[:,5],return_indices=True)
            early=(offsets>=-3)&(offsets<=0)
            if not len(ix):continue
            score[i,j]=len(ix)+2*int(early.sum())-.001*abs(ll[i]['low_mm']-rr[j]['low_mm'])
            match[i,j]=np.stack([x[ix],y[jx]],1)
    ii,jj=linear_sum_assignment(-score)
    assert len(ii)==len(ll) and np.min(score[ii,jj])>0
    pairs=np.concatenate([match[i,j]for i,j in zip(ii,jj)])
    for i in (0,1):
        m=pairs[:,i];assert (m[:,3]==i).all() and count(m)['rows']==count(m)['unique_windows']
    assert np.array_equal(pairs[:,0,5:],pairs[:,1,5:])
    assert not (pairs[:,0,0]==pairs[:,1,0]).any()
    return pairs,dict(events=len(ii),rows=len(pairs),L=count(pairs[:,0]),R=count(pairs[:,1]))
def transfer_rows(tab,r,b,initial):
    ticks=tab[r['episode']][:,1].astype('int64')
    roles=[('handoff_start',0,b['left_on']),('right_take',1,b['right_on']),('left_release',0,b['left_off'])]
    # Preserve individual transition identities where forecast windows overlap.
    # The unique query key is (episode,ix), never a new input field.
    out=[]
    for key,arm,onset in roles:
        times=np.sort(ticks[(ticks>=onset-48)&(ticks<=onset+12)])
        v=dict(episode=r['episode'],starts=times,arm=arm,onset=onset,batch=r['batch'],status='unverified')
        m=block(v,key)
        # Status here refers only to available evidence of transfer. Keep it
        # distinct from held chamber entry or later verified retry.
        z=np.column_stack([m,np.full(len(m),int(bool(b.get('attributed',False)))),np.full(len(m),int(initial))])
        out.append(z)
    return np.concatenate(out)
def main():
    assert __debug__ and allowed(OUT) and not (OUT/'cohorts.json').exists()
    tab=tags()
    v=read(OUT/'inventory.json')
    assert all(sha(Path(f))==digest for f,digest in v['sources'].items())
    artifacts=read(ROOT/'handoff-study.json')
    trans={r['episode']:r['candidates']for r in artifacts['records']}
    assert len(tab)==len(v['records'])==len(trans)==802
    measured=[];primary=[];other=[];transfers=[]
    truth=Counter()
    for r in v['records']:
        assert r['split']=='train'
        first=next(z for z in r['events']if z['likely'])
        for z in r['events']:
            row=dict(z,episode=r['episode'],batch=r['batch'])
            if z is first:primary.append(row)
            if row['status'] in ('held_entry','retry'):
                assert r['measured'] and z['matched'] and z['matched']['measured']==row['status']
                measured.append(row)
            elif row['status'] in ('unresolved','unverified')and z is first:other.append(row)
        for z in r['truth']:truth[z['arm'],z['measured']]+=1
        for b in trans[r['episode']]:
            if not b['likely']:continue
            initial=bool(first['arm']==0 and first['onset']==b['left_on'])
            transfers.append(transfer_rows(tab,r,b,initial))
    assert len(primary)==802
    report={};tensors={}
    for group,source in [('first',primary),('verified_entry',[r for r in measured if r['status']=='held_entry']),
                         ('verified_retry',[r for r in measured if r['status']=='retry']),('unresolved',other)]:
        report[group]={}
        for hand in [0,1]:
            pool=[r for r in source if r['arm']==hand]
            if group.startswith('verified'):
                assert len(pool)==truth[hand,{'verified_entry':'held_entry','verified_retry':'retry'}[group]]
            x=np.concatenate([block(r) for r in pool])
            tensors[group+'_'+HAND[hand]]=torch.from_numpy(x)
            report[group][HAND[hand]]=dict(events=len(pool),**count(x))
    for status in ['held_entry','retry']:
        p,audit=pair([z for z in measured if z['status']==status])
        tensors['pairs_'+status]=torch.from_numpy(p)
        report['pairs_'+status]=audit
    all_transfer=np.concatenate(transfers)
    tensors['transfers']=torch.from_numpy(all_transfer)
    report['transfers']=dict(events=len(transfers),all=count(all_transfer),
         table=count(all_transfer[all_transfer[:,9]==1]),measured=count(all_transfer[all_transfer[:,8]==1]))
    for key,idnum in list(ROLES.items())[1:]:
        x=all_transfer[all_transfer[:,2]==idnum]
        report['transfers'][key]=dict(all=count(x),table=count(x[x[:,9]==1]),table_verified=count(x[(x[:,9]==1)&(x[:,8]==1)]))
    # Direction-specific sets retain the real query identity and must agree
    # exactly with the existing frozen visual cache.
    look={e:set(v[:,1].tolist())for e,v in tab.items()}
    for key,val in tensors.items():
        assert val.dtype==torch.int64 and val.numel()
        for item in val.reshape(-1,val.shape[-1]).tolist():
            e,ix,role,arm,t,delta,status,batch=item[:8]
            assert ix in look[e] and ix-t==delta and -48<=delta<=12
            if key.startswith('pairs_'):assert status in (1,2)
    p=OUT/'cohorts.pt';tmp=p.with_suffix('.tmp')
    labels=['episode','ix','role','arm','onset','offset','outcome','batch']
    torch.save(dict(split='train',roles=ROLES,outcome=OUTCOME,columns=labels,
          transfer_columns=labels+['verified_transfer','transfer_after_table_pick'],**tensors),tmp)
    tmp.replace(p)
    check=torch.load(p,map_location='cpu',weights_only=True)
    assert all(torch.equal(v,check[k])for k,v in tensors.items())
    print(json.dumps(report),flush=True)
    emit(OUT/'cohorts.json',dict(split='train',episodes=802,results=report,
          files={str(x):sha(x)for x in [Path(__file__),p,OUT/'inventory.json',ROOT/'handoff-study.json']},
          notes=['Training-only diagnostic. All starts are present in the existing RGB cache. No actor inputs or actions are created.',
                 'First is the first plausible external table lift per recording. Unverified entries have no object or completion claim. Counts for unresolved include unverified public-only events.',
                 'Matched pairs have exact onset offsets, same verified outcome and same batch. Each left event matches one distinct right event with no replacement. Additional right starts remain available in the full inventory.',
                 'Transfers retain role labels for left acquisition, right take and left release. Intersecting role windows can refer to identical query keys. Deduplicate by episode and ix before any sampling. Verify transfer separately from successful chamber entry.']))
if __name__=='__main__':main()

