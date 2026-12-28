"""Independent audit of V17 and V19 paired records and their public sensor histories."""
from generalist_audit_new_pair import (np,torch,sys,Path,D,BASE,read,write,digest_file,npz,PROMPT,STOCK,
    check,validate_pair,drift,summarize,denied_case,actual,action_ledger,context_check,LID,outcome,physical,RUNNER,PARALLEL)
from generalist_audit_anchor_check import design,moments,draw,unpack
from geometry import fk
from scipy.spatial.transform import Rotation
from functools import lru_cache
PINS={'public':'f454bb0917498ecf10aa09f235153daf0c37b6649dba6efa8a2fd4f6673ba004',
      'route':'052b20f4c0f08427f1460e88bf0c258bf635830dd02142ecfc0f6d54ff12b0b8'}
CLAIMS=read(D/'public-route-alignment.json')
MOD={'night_generalist_pair17':'public','night_generalist_pair19':'route'}
@lru_cache(maxsize=8)
def training(path):
    f=path.parents[2]
    kind=f.name.removeprefix('night-generalist-')
    assert kind in PINS and f.resolve()==(BASE/('night-generalist-'+kind)).resolve()
    disp=read(f/'dispatch.json')
    assert disp['plan_hash']==PINS[kind]==digest_file(f/'plan.json')
    assert disp['entry_hash']==digest_file('iteration/night_generalist_'+kind+'_fit.py')
    assert (f/'job.id').read_text().strip()==path.parents[1].name
    spec=read(f/'plan.json')[int(path.parent.name)]
    assert all(digest_file(k)==v for k,v in spec['files'].items())
    assert CLAIMS['pins']['generalist_'+kind]==digest_file('iteration/generalist_'+kind+'.py')
    outer,meta=design()
    base=next(s for s in outer if s['frame']=='base'and s['seed']==spec['seed'])
    assert all(spec[k]==v for k,v in base.items()if k not in ('name','files'))
    assert all(spec['files'][k]==v for k,v in base['files'].items())
    info=read(path.with_suffix('.json'))
    assert path.name=='epoch-1-shard-12.pt'and read(path.parent/'summary.json')==dict(info,checkpoints=['epoch-1-shard-6','epoch-1-shard-12'])
    assert info['name']==spec['name'] and info['windows']==info['public_sensor_queries']==366173
    assert info['episodes']==802 and info['epochs_completed']==1 and info['dev_is_missing_sensors']
    draw(spec,info,meta)
    z=unpack(path)
    assert z['spec']==spec and z['info']==info
    stats=moments(spec)
    extra=unpack(BASE/'generalist-render/public-v18/stats.pt')
    stats['om']=extra['mean'].float();stats['os']=extra['std'].float()
    mode=None
    if kind=='route':
        labels=CLAIMS['latents'][spec['route_type']]
        stats['prior_probs']=torch.tensor(spec['learned_prior'],dtype=torch.float32)
        n=torch.tensor(labels['counts'])
        assert torch.equal(n/n.sum(),stats['prior_probs'])
        assert z['context']['intent_latent.weight'].shape==(256,12)
        mode=labels['map']
    assert set(stats)==set(z['stats']) and all(torch.equal(v,z['stats'][k]) for k,v in stats.items())
    assert all(not z['projections']['action_decoder.layer2.'+k][...,24:].count_nonzero()for k in ('W','b'))
    assert all(torch.isfinite(v).all() for k in ('projections','positions','block','context')for v in z[k].values())
    assert z['context']['s.0.weight'].shape==(256,560)
    return dict(name=spec['name'],sha256=digest_file(path),episodes=info['episodes'],step=info['step'],
       prior_pos=spec['prior_pos'],prior_rot=spec['prior_rot'],prior_noise=spec['prior_noise'],
       history=spec['history'],schema=spec['schema'],body_warp=spec['warp'],flow_steps=spec['flow_steps'],
       frame=spec['frame'],use_world=spec['use_world'],latent=mode)
def evidence(q,p,r,world,t):
    q,p,r,world=map(np.asarray,(q,p,r,world))
    n=len(q);assert world.shape==(n,50)
    A=fk(torch.from_numpy(q).float())[:,0].numpy().astype(float)
    B=Rotation.from_quat(r.reshape(-1,4)).as_matrix().reshape(n,2,3,3)@np.diag([1.,-1.,-1.])
    M=B@A[:,:,:3,:3].swapaxes(-1,-2)
    origins=p-(M@A[:,:,:3,3:4])[...,0]
    dif=float(abs(origins[:,0]-origins[:,1]).max())
    rot=float(abs(M[:,0]-M[:,1]).max())
    x=np.column_stack((origins[:,:,:2].mean(1),M[:,:,:2,0].mean(1),p.reshape(n,6)))
    idx=np.maximum(np.asarray(t)[:,None]-np.asarray([0,4,12,32,64]),0)
    ids=np.searchsorted(t,idx)
    assert np.array_equal(np.asarray(t)[ids],idx)
    known=x[ids];expected=np.column_stack((known[:,0],(known[:,:1]-known[:,1:]).reshape(n,-1)))
    err=float(abs(expected-world).max())
    assert err<2e-5 and dif<2.e-5 and rot<2.e-5 and not world[0,10:].any()
    return dict(max_history_abs=err,bilateral_m=dif,bilateral_rotation=rot,initial_xyyaw=[float(x[0,0]),float(x[0,1]),float(np.degrees(np.arctan2(x[0,3],x[0,2])))])
def verify(folder,spec):
    source=read(folder/'source.json')
    assert source['prompt']==PROMPT and source['base']==spec['base']==STOCK
    assert spec['rate']==50 and spec['prefix'] in (1,2,4)
    assert all(source[k]==spec[k] for k in ('checkpoint','files','sha256'))
    assert all(digest_file(k)==v for k,v in spec['files'].items())
    proof=training(Path(spec['checkpoint']))
    assert proof['name']==spec['variant'] and proof['episodes']==802
    assert all(proof[k]==source[k] for k in ('history','frame','schema','body_warp','flow_steps','sha256','prior_pos','prior_rot'))
    summary=read(folder/'summary.json')
    sent,applied,events=actual(folder,spec,summary)
    robot,trace,flow=[npz(folder,k) for k in ('robot','trace','flow')]
    ledger=action_ledger(spec,trace,robot,flow['code'],sent,applied)
    ledger.update(checkpoint=proof,**context_check(robot,flow['context']))
    ledger.update(physical(flow,robot,proof))
    ledger['public_world']=evidence(robot['q'],robot['p'],robot['r'],flow['odometry'],robot['tick'])
    assert ledger['queries']==summary['queries']
    details=outcome(sent,events,robot)
    assert all(details[k]==summary[k] for k in ('first_close','closes','opens','premature'))
    assert events.get(LID)==summary['stable']
    left=np.flatnonzero(sent[:,14]<0);details['left_close']=int(left[0])if len(left)else None
    return dict(folder=str(folder),variant=spec['variant'],scene=spec['scene'],steps=len(sent),events=events,
       rate=spec['rate'],prefix=spec['prefix'],score=len(events),complete=summary['complete'],source_reviewed=True,ledger=ledger,outcome=details)
def inspect(tag):
    assert tag.startswith(('v17-','v19-'))and Path(tag).name==tag
    folder=BASE/('night-generalist-'+tag)
    job=(folder/'job.id').read_text().strip()
    d=read(folder/'dispatch.json')
    script=d['script'];assert digest_file(folder/'plan.json')==d['plan_hash']
    assert d['entry_hash']==digest_file('iteration/'+script+'.py')==CLAIMS['pins'][script]
    assert digest_file(PARALLEL)==RUNNER
    records=[]
    for i,entry in enumerate(read(folder/'plan.json')):
        validate_pair(entry['cases'])
        s=entry['cases'][0]
        if not set(z['scene']for z in entry['cases']).issubset({6361,5523,5213,7458}):continue
        assert Path(s['checkpoint']).parents[2]==BASE/('night-generalist-'+MOD[script])
        proof=training(Path(s['checkpoint']))
        assert s['sha256']==proof['sha256']
        if s['prefix']!=4 or s['steps']<1200:continue
        path=folder/job/str(i)
        complete=(path/'summary.json').is_file()
        if complete:rows,timing=check(folder,path,entry,sys.modules[__name__])
        for j,sp in enumerate(entry['cases']):
            dst=path/str(j)
            basic=dict(job=job,index=f'{i}/{j}',scene=sp['scene'],variant=sp['variant'],rng=sp['rng'])
            if not(dst/'summary.json').is_file():item=denied_case(dst,sp)or dict(status='Pending',events={})
            else:
                r=rows[j]if complete else verify(dst,sp)
                item=summarize(r,sp)
                item.update(drift=drift(r),pair_complete=complete,sensors=r['ledger']['public_world'])
                if complete:item['timing']=timing
            x=dict(**basic,**item);records.append(x)
            print(job,x['index'],x['scene'],x['variant'],x['status'],x['events'],x.get('close'),x.get('drift',{}),x.get('sensors'))
    write('new-pair-'+job+'.json',dict(job=job,panel=tag,rows=records,
       limits='Development only. Camera and sensor offsets use observed robot states. Alignment does not show that the policy used each observation.'))
if __name__=='__main__':
    torch.set_num_threads(1)
    for arg in sys.argv[1:]:inspect(arg)
