"""Independent physical transport and causal handoff checks, strictly separate from resets.

Only the two explicitly named train/dev demonstration sources are eligible.
Starts use one state, a causal buffer of robot observations, and a preceding
accepted command. No official or autonomous-from-reset result is inferred.
"""
from pathlib import Path
from functools import lru_cache
import sys,json
import numpy as np, torch
from scipy.spatial.transform import Rotation
import generalist_audit_v4 as v4
from generalist_audit import BASE,D,read,write,memory,digest,PROMPT
from generalist_audit_v2 import digest_file
from generalist_codec import decode,accepted
from generalist_demo_late_wire import CAMS
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
PINS=dict(night_generalist_pickup='a00c4e0972c72594de016a3de3256126c2666286c02a3c9ff04d6f2a969c7b07',
          night_generalist_isolated='b5b56e8c5c4964319d0f907c695db0bcd88661e6f9fa30e9fe38c5d559eeaf33',
          night_generalist_closure='59284650b21d8b01256f31f8c97e9016bd6c0bfc92a787289e19e8e6c3acc41a',
          generalist_demo_late_private_isaac='56e9e31bb484f9bf8dcb4382fc36b32d5224707044ebdd85c7d488bd99c8b618',
          night_generalist_late='1330c186f21f3d4ddaea576003ad8b5575953d7ec5a02c699062a9b77e286017',
          night_generalist_handoff='ee7729b2520294f53f979a778149da4c6c60c68807a96d28757a42dbb775e753',
          generalist_demo_late_handoff_isaac='33ed8c93cbef1dc552fd44719951efb2af3876fb30c0f68b673a4cae43d2e08f',
          generalist_demo_late_wire='b6b62292a1231d9688e573f6533c91376c20898ce99c1112dd756deff13cb50c',
          generalist_demo_late_isaac='99ababa6c4cbbc56f92140e4e45a540330beb9d44bb86f28ca320d528116d3d2',
          generalist_demo_late_handoff='868cab4eeaa3ea015a214055260d6c2b308645fb2cc4c3b90724cc5d8e2b102d',
          generalist_demo_late_handoff_audit='7f36a04b68cabd412b39652364a320b3577d06b608a52efedbc3dfc8f9e0ff10',
          generalist_demo_late_prepare='35346299217ec535369f38b23cbaaa3bddca21a5d7ae965e05e3cc4477402795')
SOURCES={541:('dev','out/recheck/generalist-dev-original/541/galbot_success.hdf5'),1:('train','pilot/original1/galbot_success.hdf5')}
@lru_cache(maxsize=24)
def checkpoint(path,module):
    if module=='generalist_pose':return v4.training(Path(path))
    if module=='generalist_spatial':from generalist_audit_v6 import training
    elif module=='generalist_transport':from generalist_audit_v7 import training
    else:raise ValueError(module)
    return training(Path(path))
@lru_cache(maxsize=512)
def sha(path):return digest_file(path)
def bundle(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def record(root,spec):
    e,t=spec['episode'],spec['start']
    assert e in SOURCES and spec['split']==SOURCES[e][0]
    dst=root/'input'/f'{e:03}-{t}'
    src=read(dst/'source.json')
    assert src['source']==SOURCES[e][1] and src['observation']==t and src['state']==t-1
    hist=bundle(dst/'history.npz')
    assert set(hist)=={'joints','base','prior'}
    with h5py.File(dst/'snapshot.hdf5')as f,h5py.File(src['source'])as archive:
        d=archive['data/demo_0']
        g=f['data/demo_0']
        assert set(g)=={'initial_state'}
        env={}
        def inspect(k,v):
            if isinstance(v,h5py.Dataset):
                assert np.array_equal(v[()],d['states/'+k][t-1:t])
                env[k]=v[0]
        g['initial_state'].visititems(inspect)
        assert len(env)==16
        q=d['obs/joint_pos'][t-64:t:4]
        a=d['actions'][t-65:t]
        prior=accepted(torch.from_numpy(a)).numpy()
        assert np.array_equal(hist['base'],prior[:-1:4,16:])
        assert np.array_equal(hist['prior'],prior[-1]) and np.array_equal(hist['joints'],q)
        target=d['states/rigid_object/Chamber002/root_pose'][25,:3]
        assert np.array_equal(target,bundle(dst/'audit.npz')['part'])
        human=None
        if spec['probe']=='replacement':
            a=d['actions'][t:]
            p=d['states/rigid_object/Chamber002_01/root_pose'][t-1:,:3]
            base=d['states/articulation/robot/root_pose'][t-1:,:3]
            human=transport(p,base,a,target)
    return env,hist,target,human

def transport(xyz,base,a,target):
    closed=a[:,15]<0
    steps=np.flatnonzero(closed)
    close=int(steps[0]) if len(steps) else None
    op=np.flatnonzero((~closed)&(np.arange(len(a))>=(len(a) if close is None else close)))
    release=int(op[0]) if len(op)else None
    end=release if release is not None else len(a)
    error=np.linalg.norm(xyz-target,axis=1)
    first=np.flatnonzero(xyz[:,2]>xyz[0,2]+.01)
    stop=np.flatnonzero(error<=.05)
    scaled=lambda x:(np.asarray(x)*1000).round(1).tolist()
    region=np.zeros(len(xyz),dtype=bool)
    if close is not None:region[close+1:end+1]=True
    return dict(close_after=close,open_after=release,first_lift=int(first[0])if len(first)else None,
            first_within_50mm=int(stop[0])if len(stop)else None,min_error_mm=round(float(error.min())*1000,1),
            held_min_error_mm=round(float(error[region].min())*1000,1) if region.any()else None,
            release_error_mm=round(float(error[end])*1000,1) if release is not None else None,
            end_error_mm=round(float(error[-1])*1000,1),first_release_xyz_mm=scaled(xyz[end]),
            base_shift_on_release_mm=scaled(base[end,:2]-base[0,:2]),
            base_shift_at_200_mm=scaled(base[200,:2]-base[0,:2]),
            release_minus_target_mm=scaled(xyz[end]-target))


def verify(root,folder,spec,env,hist,target,human,source):
    s=read(folder/'summary.json')
    assert all(s[k]==spec[k]for k in ('probe','steps','episode','split','start','prefix','rate','variant','anchor_job'))
    assert s['assisted'] and not s['official'] and not s['autonomous_from_reset']
    assert s['prompt']==PROMPT and s['expert_steps_issued']==s['post_start_restorations']==0
    assert s['readback']['restorations']==1 and s['readback']['passed']
    assert s['checkpoint_sha256']==source['sha256']==spec['sha256']
    n=s['steps']
    assert s['prefix']==4 and s['rate']==50 and s['queries']*4==n
    if spec.get('retry_of'):
        r=spec['retry_of']
        assert r['policy_steps']==0 and r['state_readback']==False
        assert sha(r['source_log'])==r['log_hash']
    for k in ('trace.npz','physical.npz','rgb.npz','readback.json'):
        assert digest_file(folder/k)==s['hashes'][k]
    d=bundle(folder/'physical.npz')
    tr=bundle(folder/'trace.npz')
    for k,v in env.items():
        x=d[k][0].copy()
        if k.endswith('root_pose') and np.dot(x[3:],v[3:])<0:x[3:]*=-1
        assert np.abs(x-v).max()<=(.002 if k.endswith('velocity') else .0002)
    q=d['joint_pos'][:-1:4]
    prior=d['actions'][:-1:4].copy()
    prior[0]=hist['prior']
    assert np.array_equal(q,tr['q'])and np.array_equal(prior,tr['prior'])
    inputs=dict(q=np.vstack((hist['joints'],q)),prev=np.vstack((np.pad(hist['base'],((0,0),(16,0))),prior)),
                tick=np.arange(0,n+64,4))
    expected=memory(inputs)[16:]
    lag_error=float(np.abs(expected-tr['context']).max())
    assert lag_error<1.e-5
    # No live observation is a reset in this assisted panel. Even the first
    # measured observation has a preceding accepted action.
    p,r,u,v=v4.bases(q,prior,np.zeros(len(q),bool))
    raw,code=tr['raw'],tr['code']
    assert raw.shape==code.shape==(len(q),16,24)
    assert np.isfinite(raw).all()and np.isfinite(code).all()
    origin=u if source['prior_pos'] else p
    basis=v if source['prior_rot'] else r
    vec=raw[:,:,:6].astype(float)
    frame=source.get('frame','increments')
    if frame=='increments':vec=vec.cumsum(1)
    elif frame=='wrist':vec=(basis[:,None]@vec.reshape(len(vec),16,2,3,1)).reshape(vec.shape)
    else:assert frame=='base'
    xyz=vec+origin[:,None]
    rotation=basis[:,None]@v4.six_to_rotation(raw[:,:,6:18])
    delta=float(abs(xyz-code[:,:,:6]).max())
    angular=float(abs(v4.flatten(rotation)-code[:,:,6:18]).max())
    body=float(abs(v4.units(code[:,:,18:21].astype(float))-raw[:,:,18:21]).max())
    assert delta<1.e-6 and angular<4.e-6 and body<1.e-6
    assert np.array_equal(raw[:,:,21:24],code[:,:,21:24])
    cmd=decode(torch.from_numpy(code)).numpy()
    assert np.array_equal(cmd,tr['chunks'])
    issued=cmd[:,:4].reshape(n,20)
    assert np.array_equal(d['issued'],issued)
    applied=issued.copy()
    for sl in (slice(3,7),slice(10,14)):
        segment=issued[:,sl].astype(float)
        applied[:,sl]=segment/np.linalg.norm(segment,axis=1,keepdims=True)
    acc=float(abs(d['actions'][1:]-accepted(torch.from_numpy(issued)).numpy()).max())
    act=float(abs(d['normalized']-applied).max())
    assert acc<1.e-5 and act<1.e-6
    images={}
    with np.load(folder/'rgb.npz',allow_pickle=False)as z:
        assert set(z.files)=={'ticks',*CAMS}
        assert np.array_equal(z['ticks'],np.arange(0,n,4))
        for k,shape in CAMS.items():
            view=z[k]
            assert view.shape==(n//4,*shape) and view.dtype==np.uint8
            hashes=[digest(x)for x in view]
            images[k]=dict(first=hashes[0],unique=len(set(hashes)))
    report=dict(index=folder.name,name=spec['name'],variant=s['variant'],episode=s['episode'],start=s['start'],
        split=s['split'],probe=s['probe'],assisted=True,from_reset=False,queries=n//4,steps=n,images=images,
        max_history_error=lag_error,max_body_error=body,max_xyz_error=delta,max_rotation_error=angular,
        max_accept_error=acc,max_applied_error=act,decode_exact=True,prefix_exact=True,
        initial_context_sha=digest(tr['context'][0]),first_prior_sha=digest(prior[0]),
        context_sha=digest(tr['context']),issued_sha=digest(issued),checkpoint=source['sha256'])
    if s['probe']=='replacement':
        part=d['rigid_object/Chamber002_01/root_pose'][:,:3]
        base=d['articulation/robot/root_pose'][:,:3]
        report.update(expert=human,transport=transport(part,base,issued,target))
    if s['probe'] in ('carry','sponge'):
        part=d['rigid_object/spongebody/root_pose'][:,:3]
        wrist=d['eef_pos'][:,1]
        local=Rotation.from_quat(d['eef_quat'][:,1]).inv().apply(part-wrist)
        grip=d['gripper_pos'][1:,1]
        x,y,z=(part[1:]-target).T
        dist=np.stack((x+.344,.344-x,y+.347,.347-y,z+.183),axis=1)
        touch=(d['pair_contact'][1:]>0)&(dist.min(1)>=-.01)&(dist.min(1)<=.08)&(z+.183<=.3)
        candidate=((issued[:,15]<0)&(grip>=.50)&(grip<=1.67)&(local[1:,0]>=-.35)
                   &(local[1:,0]<=-.20)&(np.linalg.norm(local[1:,1:],axis=1)<.1))
        motion=np.zeros(n,bool)
        for start in np.flatnonzero(np.lib.stride_tricks.sliding_window_view(candidate,25).all(1)):
            j=start+1
            if np.linalg.norm(local[j:j+25]-local[j],axis=1).max()>.015:continue
            if any(np.linalg.norm(p[j:j+25]-p[j],axis=1).max()<.01 for p in (wrist,part)):continue
            motion[start:start+25]=True
        def bounds(x):
            i=np.flatnonzero(x)+1
            return [int(i[0]),int(i[-1])]if len(i)else []
        report.update(inside_contact_ticks=int(touch.sum()),inside_bounds=bounds(touch),
            potential_motion_ticks=int(motion.sum()),motion_bounds=bounds(motion),
            motion_plus_inside=int((motion&touch).sum()),candidate_plus_inside=int((candidate&touch).sum()),
            min_ee_sponge_at_touch_mm=round(float(np.linalg.norm(local[1:][touch],axis=1).min()*1000),1)if touch.any()else None,
            max_sponge_rise_mm=round(1000*float((part[:,2]-part[0,2]).max()),2),
            physical_wipe_limit='Contact is broad simulator contact within chamber bounds. Motion is 25 consecutive steps with closed loaded-looking jaws, sponge inside wrist envelope, 10 mm travel of both wrist and sponge, and at most 15 mm of wrist-relative slip. This cannot prove force or coverage.')
    if s['probe']=='carry':
        part=d['rigid_object/spongebody/root_pose'][:,:3]
        wrist=d['eef_pos'][:,1]
        local=Rotation.from_quat(d['eef_quat'][:,1]).inv().apply(part-wrist)
        shift=np.linalg.norm(local-local[0],axis=1)
        shock=np.abs(d['gripper_pos'][:,1]-d['gripper_pos'][0,1])
        ever=np.flatnonzero((shift[1:13]>.015)|(shock[1:13]>.2))
        ambiguous=bool(len(ever)and np.all(issued[:ever[0]+1,15]<0))
        assert ambiguous==s['handoff']['early_restoration_ambiguity']
        contact=d['pair_contact'][1:]>0
        closing=d['issued'][:,15]<0
        grip=d['gripper_pos'][1:,1]
        release=np.flatnonzero(~closing)
        active=contact&closing&(grip>.5)&(grip<1.67)
        report.update(contact_ticks=int(contact.sum()),potential_held_contact_ticks=int(active.sum()),
                      initial_release=int(release[0])+1 if len(release)else None,
                      first_contact=int(np.flatnonzero(contact)[0])+1 if contact.any()else None)
        report.update(initial_wrist_slip_mm=1000*float(shift[:13].max()),initial_motor_change=float(shock[:13].max()),
                      carry_ambiguous=ambiguous)
    if s['probe']=='closure':
        angle=d['articulation/Chamber001_01/joint_position'][:,0]
        vel=d['articulation/Chamber001_01/joint_velocity'][:,0]
        part=d['rigid_object/Chamber002_01/root_pose'][:,:3]
        speed=np.linalg.norm(d['rigid_object/Chamber002_01/root_velocity'][:,:3],axis=1)
        seat=np.linalg.norm(part-target,axis=1)
        closed=bool(abs(angle[0])>.6 and np.all((abs(angle[-50:])<.008)&(abs(vel[-50:])<.1)))
        stable=bool(np.all((seat[-50:]<=.05)&(speed[-50:]<.05)))
        assert closed==s['handoff']['closed'] and (closed and stable)==s['handoff']['closure_while_seated']
        from generalist_audit_reach import pose
        from generalist_codec_open_clear import distances,GEO
        wrist=Rotation.from_quat(d['eef_quat'].reshape(-1,4)).as_matrix().reshape(len(angle),2,3,3)
        c,U,size=pose(d['joint_pos'],d['eef_pos'],wrist)
        lid=Rotation.from_euler('x',-angle.reshape(-1,1)).as_matrix()
        pos=np.einsum('tij,thfj->thfi',lid,c)
        axes=lid[:,None,None]@U
        contact=distances(pos,axes,size,list(GEO['lid'].values()))
        clearance=contact.min((1,2,3))
        ok=(abs(angle)<.008)&(abs(vel)<.1)
        held=np.flatnonzero(~ok)
        close_start=0 if not len(held)else int(held[-1])+1
        hold=len(angle)-close_start
        clear=np.flatnonzero(clearance<.01)
        hand,pad,k=np.unravel_index(contact[-1].argmin(),contact[-1].shape)
        report.update(last_lid_distance_mm=round(1000*float(clearance[-1]),1),last_lid_box=list(GEO['lid'])[k],
            last_pad=[int(hand),int(pad)],final_steady_ticks=hold,
             final_steady_start=close_start if hold else None,
             final_both_pad_clear_10mm_ticks=min(hold,len(angle)-1-int(clear[-1]))if clear.size else hold,
             minimum_lid_clearance_last_50_mm=round(1000*float(clearance[-50:].min()),1),
             min_lid_box_distance_mm=round(1000*float(clearance.min()),1))
        report.update(closed=closed,stable_at_end=stable,maximum_part_error_mm=1000*float(seat.max()),
                      angle_end_deg=float(np.rad2deg(angle[-1])))
    return report

def main(name):
    root=BASE/('night-generalist-'+name)
    if not (root/'job.id').is_file():return
    job=(root/'job.id').read_text().strip()
    receipt=read(root/'dispatch.json')
    assert receipt['entry_hash']==PINS[receipt['script']]
    assert receipt['plan_hash']==digest_file(root/'plan.json')
    plan=read(root/'plan.json')
    out=dict(job=job,assisted=True,official=False,rows=[],pending=[],
             limitations=['Actuator and contact caches were not restored.',
             'The historical sensor buffer and prior command are from the demonstrator.',
             'Provenance from raw predictions through application was checked. Neural inference was not recomputed.'])
    for i,spec in enumerate(plan):
        module=spec.get('module','generalist_pose')
        assert spec['assisted'] and not spec['official']
        for k,v in {**spec['files'],**spec['inputs']}.items():
            assert sha(k)==v,k
        env,hist,target,human=record(root,spec)
        source=checkpoint(spec['checkpoint'],module)
        assert source['sha256']==spec['sha256'] and source['name']==spec['variant']
        folder=root/job/str(i)
        if not (folder/'summary.json').is_file():
            out['pending'].append(i)
            continue
        rec=verify(root,folder,spec,env,hist,target,human,source)
        out['rows'].append(rec)
        print('Verified',job,i,rec['steps'],rec['probe'],rec.get('transport',{}).get('release_error_mm'))
    for a in out['rows']:
        for b in out['rows']:
            if a['start']==b['start']and a['episode']==b['episode']and a['index']!=b['index']:
                assert a['initial_context_sha']==b['initial_context_sha']and a['first_prior_sha']==b['first_prior_sha']
                a['paired_rgb_match']={k:x['first']==b['images'][k]['first'] for k,x in a['images'].items()}
    out.update(steps=sum(v['steps'] for v in out['rows']),queries=sum(v['queries']for v in out['rows']))
    write('handoff-'+job+'.json',out)
if __name__=='__main__':
    torch.set_num_threads(1)
    for name,h in PINS.items():assert digest_file('iteration/'+name+'.py')==h,name
    for k in sys.argv[1:]or ['late','handoff-v4']:main(k)

