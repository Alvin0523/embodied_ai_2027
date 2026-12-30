"""CPU control audit for V20 and solver comparisons. No control or model imports."""
from generalist_audit_public_pair import (training,evidence,CLAIMS,torch,np,Path,D,BASE,read,write,digest_file,
   npz,PROMPT,STOCK,check,validate_pair,drift,summarize,denied_case,actual,action_ledger,context_check,LID,outcome,
   physical,RUNNER,PARALLEL,lru_cache,sys)
from generalist_audit_alignment_arm import schedule
from generalist_audit_reach import pose,proximity,values
from generalist_codec_open import HINGE,HANDLE
from scipy.spatial.transform import Rotation
PINS={**CLAIMS['pins'],'night_generalist_pair23':'e934e51b310afc385f74bd04be2202f11e61caf6e225faead48acb135fbd7228'}
ALIGNS={'alignment-public':'0c36002eda535b5e9dececdd0bddeccbea2ba0b89368509e587e6092fa12311e',
        'alignment-route':'b52e0b760e85698c65edfb4942b669c9283d79e84b44989861b02d72766a1a4d',
        'recovery-route':'313f99c8e3a24152afaa9ef02ffcde2f61b52bdaa1b92e64e56dbf454b831fca'}
@lru_cache(maxsize=16)
def outcome_proof(path):
    f=path.parents[2]
    key=f.name.removeprefix('night-generalist-')
    if key in ('route','public'):return training(path)
    checkpoint=json_load=lambda x:torch.load(x,map_location='cpu',weights_only=True,mmap=True)
    assert f.resolve()==(BASE/('night-generalist-'+key)).resolve()
    assert digest_file(f/'plan.json')==ALIGNS[key]==read(f/'dispatch.json')['plan_hash']
    assert path.parents[1].name==(f/'job.id').read_text().strip() and path.name=='epoch-1-shard-12.pt'
    j=int(path.parent.name)
    table=read(f/'plan.json')
    s=table[j];info=read(path.parent/'summary.json')
    assert all(digest_file(k)==v for k,v in s['files'].items())
    basis=Path(s['warm'])
    old=training(basis)
    assert old['name']==s['initial_name']and old['use_world']
    u=checkpoint(basis);z=checkpoint(path)
    assert z['spec']==s and z['info']==info==read(path.with_suffix('.json'))
    assert info['step']==1600 and info['episodes']==802 and info['dev_is_missing_sensors']
    assert all(torch.isfinite(v).all()for name in ('context','positions','block','projections')for v in z[name].values())
    assert all(not z['projections']['action_decoder.layer2.'+k][...,24:].count_nonzero()for k in ('W','b'))
    assert u['stats'].keys()==z['stats'].keys() and all(torch.equal(v,z['stats'][k])for k,v in u['stats'].items())
    if key.startswith('alignment-'):
        control=schedule(s['seed'])
        assert all(info[k]==control[k]for k in ('draw','keep_draw','opening_examples','near_examples','pair_sha256','switches'))
        assert info['sensor_only_perturbed']==s['perturbed']and info['original_examples']==38400 and info['paired_examples']==12800
    else:
        assert info['paired_schedule']==s['paired_schedule']==table[j^1]['paired_schedule']
        assert info['draw']==s['paired_schedule']['actual_draw'] and info['compare_changes']==s['compare_changes']
    return dict(old,name=info['name'],sha256=digest_file(path),step=1600)
def proof_for(spec):
    p=outcome_proof(Path(spec['checkpoint']))
    assert p['sha256']==spec['sha256'] and p['flow_steps']==4
    if 'integration_steps'in spec:
        assert spec['integration_steps']==1 and spec['trained_variant']==p['name']and spec['variant']==p['name']+'-euler1'
        assert spec['family']==('public'if p['latent']is None else 'route')
        return dict(p,flow_steps=1,name=spec['variant'],trained_flow_steps=4)
    return p

def approach(folder,events):
    d=npz(folder,'robot');flow=npz(folder,'flow')
    tick=d['tick'];cut=int(round(50*events.get('1a_lid_lifted_1cm',10.)))
    use=tick<=min(cut,500)
    key=read(D/'human-support-v20.json')['groups']
    lo,mid,hi=np.asarray(key['reverse']['measured'])[:,5]
    xy=flow['odometry'][:,:4]
    body=np.column_stack([1000*(xy[:,:2]-HINGE[:2]),np.degrees(np.arctan2(xy[:,3],xy[:,2]))])
    same=(body>=lo[:3])&(body<=hi[:3])
    dist=np.linalg.norm(body[:,:2]-mid[:2],axis=1)
    m=Rotation.from_quat(d['r'].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
    c,U,h=pose(d['q'],d['p'],m)
    B,W,L,S=proximity(c,U,h)
    gap,delta,line,top,axial=values(c,U,h,B,1)
    ok=(gap<=.003)&(gap>=-.004)&(delta[:,2]<0)&(abs(axial)<=h[1,0,0])&(abs(top)<.005)
    p=U[:,1,0,:,0]
    angles=np.column_stack([np.degrees(np.arctan2(p[:,0],p[:,1])),np.degrees(np.arcsin(p[:,2].clip(-1,1)))])
    u=1000*delta
    def best(v):return int(np.where(use,v,np.inf).argmin())
    def at(i):
        return dict(t=int(tick[i]),base=body[i].round(1).tolist(),base_error_mm=round(float(dist[i]),1),
           pad=u[i].round(1).tolist(),pad_az_el_deg=angles[i].round(1).tolist(),sat_mm=round(float(1000*gap[i]),1),
           rail_gap_mm=round(float(1000*L[i].min()),1),shell_gap_mm=round(float(1000*W[i].min()),1),
           right_jaw=round(float(d['q'][i,69]),3))
    def any_t(v):
        found=np.flatnonzero(v&use)
        return int(tick[found[0]]) if len(found)else None
    i=best(dist);j=best(gap)
    s0=at(0);b=at(i);a=at(j)
    # At the same grid point, compare both orientations, pad position and base geometry to expert marginals.
    all_features=np.column_stack([body,u,angles])
    inrange=((all_features>=lo[:-1])&(all_features<=hi[:-1])).all(1)
    return dict(t0=s0,early={str(t):at(int(t//4))for t in [80,120,160,200,240,300]if t<=min(500,cut)},
          base_closest=b,pad_closest=a,first_inside_xy=any_t(same[:,:2].all(1)),first_inside_base=any_t(same.all(1)),
          first_all_axes=any_t(inrange),first_under=any_t(ok),first_shell=any_t(W.min((1,2))<.003),
          first_plate=any_t(L.min((1,2))<.003),best_planar_progress=float(1-dist[i]/dist[0]),
          short=[b['base_error_mm'],b['t'],b['base'][2],a['sat_mm'],a['t'],a['base'][2],*a['pad_az_el_deg']])

def verify(folder,spec):
    source=read(folder/'source.json')
    assert source['prompt']==PROMPT and source['base']==spec['base']==STOCK
    assert spec['rate']==50 and spec['prefix'] in (1,2,4)
    assert all(source[k]==spec[k] for k in ('checkpoint','files','sha256'))
    assert all(digest_file(k)==v for k,v in spec['files'].items())
    proof=proof_for(spec)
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
    assert tag.startswith(('v20-','v23-','v21-','v22-'))and Path(tag).name==tag
    folder=BASE/('night-generalist-'+tag)
    job=(folder/'job.id').read_text().strip()
    d=read(folder/'dispatch.json')
    script=d['script'];assert digest_file(folder/'plan.json')==d['plan_hash']
    assert d['entry_hash']==digest_file('iteration/'+script+'.py')==PINS[script]
    assert digest_file(PARALLEL)==RUNNER
    records=[]
    for i,entry in enumerate(read(folder/'plan.json')):
        validate_pair(entry['cases'])
        s=entry['cases'][0]
        if not set(z['scene']for z in entry['cases']).issubset({6361,5523,5213,7458}):continue
        proof=proof_for(s)
        assert script==('night_generalist_pair23' if proof['flow_steps']==1 else 'night_generalist_pair19' if proof['latent'] is not None else 'night_generalist_pair17')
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
                item.update(drift=drift(r),pair_complete=complete,sensors=r['ledger']['public_world'],arrival=approach(dst,r['events']))
                if complete:item['timing']=timing
            x=dict(**basic,**item);records.append(x)
            print(job,x['index'],x['scene'],x['variant'],x['status'],x['events'],x.get('close'),x.get('arrival',{}).get('short'))
    write('new-pair-'+job+'.json',dict(job=job,panel=tag,rows=records,
       limits='Development only. Camera and sensor offsets use observed robot states. Alignment does not show that the policy used each observation.'))
if __name__=='__main__':
    torch.set_num_threads(1)
    for arg in sys.argv[1:]:inspect(arg)
