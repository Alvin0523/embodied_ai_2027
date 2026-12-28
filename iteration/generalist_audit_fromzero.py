"""CPU-only audit, isolated train/development start, no demonstration actions or official claim."""
from pathlib import Path
import sys,json,torch,numpy as np,av,cv2
from scipy.spatial.transform import Rotation
from generalist_audit_handoffs import (BASE,D,read,write,bundle,PINS,sha,v4,h5py,digest,accepted,decode)
from generalist_audit import memory
from generalist_audit_v6 import physical
from generalist_audit_anchor_check import training
from generalist_audit_signed import audit
from ground_data import load,CAMS
from generalist_codec import encode
from geometry import fk
ROOT=BASE/'night-generalist-handoff-fromzero-v11'
PLAN='9b2532195a3db6f765c824f2d9eec260690284c7bc44cf40de66b27b62645693'
ENTRY='d21d9b5b39c18a85ac8c3db0b130069aa3c14b7357459717e9c2f31ba0400ed5'
def xyz(x):return [round(v,3)for v in x.tolist()]
def first(v):
    ix=np.flatnonzero(v)
    return int(ix[0])if len(ix)else None
def torso(s):
    return s['articulation/robot/root_pose']
def image_check(dst,origin,episode):
    r={};images=[]
    with np.load(dst/'rgb.npz',allow_pickle=False)as z:
        assert set(z.files)=={'ticks',*CAMS}
        assert np.array_equal(z['ticks'],np.arange(0,1200,4))
        for name in CAMS:
            v=z[name]
            frames=next((origin/'videos'/('observation.images.'+name)).rglob('*.mp4'))
            with av.open(str(frames))as video:
                st=video.streams.video[0];st.thread_count=1
                assert float(st.average_rate)==30
                train=[]
                for i,f in enumerate(video.decode(video=0)):
                    if i%4==0:train.append(f.to_ndarray(format='rgb24'))
                    if i==32:break
            a,b=train[0],v[0]
            assert a.shape==b.shape and b.dtype==np.uint8
            def compare(a,b):
                x,y=a.astype(float),b.astype(float)
                return dict(mae=round(float(abs(x-y).mean()),3),means=[round(float(z.mean()),3)for z in (x,y)],
                     correlation=round(float(np.corrcoef(x.ravel(),y.ravel())[0,1]),5) if min(x.std(),y.std())>0 else None)
            result=compare(a,b)
            result['updates']=len(v)
            result['unique_live']=len(set(digest(x)for x in v))
            result['query0_sha']=[digest(x)for x in (a,b)]
            result['next_mae']=[compare(x,y)['mae']for x,y in zip(train,v)]
            if name==CAMS[0]:
                for label,(x,y,w,h) in dict(floor=(502,145,115,41),chamber=(20,234,139,108),table=(195,238,211,152),sky=(90,10,420,70)).items():
                    zone=np.s_[y:y+h,x:x+w]
                    result[label]=compare(a[zone],b[zone])
                    if label not in ('floor','sky'):
                        patch=a[zone];match=cv2.matchTemplate(b[y-10:y+h+10,x-10:x+w+10],patch,cv2.TM_CCOEFF_NORMED)
                        j,i=np.unravel_index(match.argmax(),match.shape)
                        result[label].update(dxy=[int(i)-10,int(j)-10],ncc=round(float(match[j,i]),5))
            r[name]=result
            view=lambda x:cv2.resize(x,(400,300)if name==CAMS[0] else(300,300))
            images.append(np.vstack((view(a),view(b),view(cv2.absdiff(a,b)))))
    out=np.hstack(images)
    prefix='fromzero-' if dst.parents[1]==ROOT else 'fromzero-'+dst.parent.name+'-'
    assert cv2.imwrite(str(D/f'{prefix}{episode}-head-hands.jpg'),cv2.cvtColor(out,cv2.COLOR_RGB2BGR))
    return r
def summarize(d,s,tr,expert,q,recorded):
    n=s['steps'];a=d['issued'];t=4*np.arange(len(tr['q']))
    prior=d['actions'][:-1:4]
    robot=dict(q=d['joint_pos'][:-1:4],tick=t,prev=prior)
    assert n==1200 and len(t)==300 and not prior[0].any()and not robot['q'][0].any()
    assert np.array_equal(robot['q'],tr['q'])and np.array_equal(prior,tr['prior'])
    live_memory=memory(robot)
    gap=float(abs(live_memory-tr['context']).max())
    assert gap<1e-5
    train_memory=memory(dict(q=q[t],prev=accepted(torch.from_numpy(np.concatenate([np.zeros_like(expert[:1]),expert[t[1:]-1]]))).numpy(),tick=t))
    assert np.array_equal(live_memory[0],train_memory[0])
    commands=decode(torch.from_numpy(tr['code'])).numpy()
    assert np.array_equal(commands,tr['chunks']) and np.array_equal(a,commands[:,:4].reshape(-1,20))
    assert np.max(abs(d['actions'][1:]-accepted(torch.from_numpy(a)).numpy()))<1e-5
    expected=a.copy()
    for sl in [slice(3,7),slice(10,14)]:
        p=expected[:,sl].astype(float)
        expected[:,sl]=p/np.linalg.norm(p,axis=-1,keepdims=True)
    assert abs(expected-d['normalized']).max()<1e-6
    def pose(a):
        x=a[:,:14].reshape(len(a),2,7)
        return x[:,:,:3],Rotation.from_quat(x[:,:,3:].reshape(-1,4)).as_matrix().reshape(len(x),2,3,3)
    def angle(x,y):return np.rad2deg(Rotation.from_matrix((x.swapaxes(-1,-2)@y).reshape(-1,3,3)).magnitude().reshape(len(x),2))
    goal,orientation=pose(a);demo,reference=pose(expert[:n])
    rot=angle(orientation,reference)
    e=np.linalg.norm(goal-demo,axis=2)*1000
    measured=fk(torch.from_numpy(d['joint_pos']))[:,0].numpy()
    train=fk(torch.from_numpy(q[:n+1]))[:,0].numpy()
    ee_gap=np.linalg.norm(measured[:,:,:3,3]-train[:,:,:3,3],axis=2)*1000
    ee_rot=angle(measured[:,:,:3,:3],train[:,:,:3,:3])
    velocity=lambda a:accepted(torch.from_numpy(a)).numpy()[:,16:]
    v=velocity(a)-velocity(expert[:n])
    channels={}
    for k in ('articulation/robot','rigid_object/Chamber002','rigid_object/Chamber002_01','rigid_object/spongebody','rigid_object/Table291'):
        err=np.linalg.norm(d[k+'/root_pose'][:,:3]-recorded[k+'/root_pose'][:,:3],axis=-1)*1000
        channels[k]=dict(at_ticks={str(i):round(float(err[i]),5)for i in (0,1,2,4,8,16,32,64,120,240)},first_over_1mm=first(err>1))
    diff={}
    for i in (0,1,2,3,4,8,12,16,32,64,120,160,240,300,400,600,1000,1199):
        diff[str(i)]=dict(target_mm=xyz(e[i]),target_deg=xyz(rot[i]),measured_mm=xyz(ee_gap[i]),measured_deg=xyz(ee_rot[i]),
                          delta_base=xyz(v[i]),grip=xyz(a[i,14:16]),prior_row_max=float(abs(d['actions'][i]-accepted(torch.from_numpy(expert[i-1]if i else np.zeros(20,dtype='f'))).numpy()).max()))
    def stats(a):
        hinge=-a['articulation/Chamber001_01/joint_position'][:,0]
        return dict(lift_1degree=first(np.rad2deg(hinge)>1),peak_deg=float(np.rad2deg(hinge.max())),end_deg=float(np.rad2deg(hinge[-1])))
    return dict(memory_error=gap,initial_memory_matches=True,tick_differences=diff,object_motion_gap_mm=channels,
       first_target_10mm=[first(v>10)for v in e.T],first_measured_10mm=[first(v>10)for v in ee_gap.T],
       first_target_5deg=[first(v>5)for v in rot.T],first_measured_5deg=[first(v>5)for v in ee_rot.T],
       commanded_close=[first(w<0)for w in a[:,14:16].T],demo_close=[first(w<0)for w in expert[:n,14:16].T],
       hinge_live=stats(d),hinge_demo=stats(recorded),contact_ticks=int((d['pair_contact']>0).sum()),
       signed=audit(robot,a,n,False,False)['summary'],prediction_sha=digest(tr['code']),public_trace_sha=digest(a))
def review(i,s,job,proof,root=ROOT):
    e=s['episode'];split=s['split']
    assert (e,split)==((67,'train'),(541,'dev'))[i]
    assert s['start']==0 and s['reset_only']and not s['official']and s['module']=='generalist_spatial'
    assert s['variant']==proof['name'] and s['sha256']==proof['sha256']
    assert proof['prior_pos']==proof['prior_rot']==False and proof['frame']=='base'
    for k,v in {**s['inputs'],**s['files']}.items():assert sha(k)==v,k
    src=root/'input'/f'{e:03}-0'
    meta=read(src/'source.json');origin=BASE/f'generalist-{split}-original/{e}/galbot_success.hdf5'
    assert sha(origin)==meta['source_sha256'] and meta['initial_state_only']
    path,a,q=load(e);assert digest(a)==meta['action_hash']
    states={}
    with h5py.File(origin)as f,h5py.File(src/'snapshot.hdf5')as g:
        d=f['data/demo_0'];h=g['data/demo_0']
        assert np.array_equal(a,d['actions'][:len(a)]) and np.array_equal(q,d['obs/joint_pos'][:len(q)])
        assert set(h)=={'initial_state'}and not d['obs/actions'][0].any()and not q[0].any()
        assert g['data'].attrs['env_args']==f['data'].attrs['env_args']
        def check(k,v):
            if not isinstance(v,h5py.Dataset):return
            assert np.array_equal(d['initial_state/'+k][:],v[:])
            states[k]=np.concatenate([v[:],d['states/'+k][:s['steps']]])
        h['initial_state'].visititems(check)
        assert len(states)==16
    p=root/job/str(i)
    out=dict(episode=e,split=split,source_verified=True,assisted=True,official=False,preflight=True)
    if (p/'readback.json').exists():
        r=read(p/'readback.json')
        assert r['restorations']==1 and r['passed']and r['contact_available'] and not r['actuator_and_contact_caches_restored']
        out['readback']=r['max_abs_error']
    if not(p/'summary.json').exists():return out
    summary=read(p/'summary.json')
    assert summary['initial_state_only']and summary['expert_steps_issued']==summary['post_start_restorations']==0
    assert summary['prefix']==4 and summary['rate']==50 and not summary['official']
    assert summary['checkpoint_sha256']==s['sha256']
    assert all(sha(p/k)==v for k,v in summary['hashes'].items())
    d=bundle(p/'physical.npz');tr=bundle(p/'trace.npz')
    for k,v in states.items():
        x=d[k][0].copy()
        if k.endswith('root_pose')and np.dot(x[3:],v[0,3:])<0:x[3:]*=-1
        assert abs(x-v[0]).max()<=(.002 if k.endswith('velocity')else .0002)
    out.update(verified=True,steps=summary['steps'],comparison=summarize(d,s,tr,a,q,states),
        reconstruction=physical(tr,dict(q=tr['q'],prev=tr['prior']),proof),initial_rgb=image_check(p,path,e))
    return out
def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    job=(ROOT/'job.id').read_text().strip()
    assert job=='96110'
    dispatch=read(ROOT/'dispatch.json')
    assert sha(ROOT/'plan.json')==dispatch['plan_hash']==PLAN
    assert sha('iteration/night_generalist_fromzero.py')==dispatch['entry_hash']==ENTRY
    assert all(sha('iteration/'+k+'.py')==v for k,v in PINS.items())
    plan=read(ROOT/'plan.json')
    assert len(plan)==2 and plan[0]['checkpoint']==plan[1]['checkpoint']
    proof=training(Path(plan[0]['checkpoint']))
    rows=[]
    for i,s in enumerate(plan):
        r=review(i,s,job,proof);rows.append(r)
        print(r['episode'],r.get('verified'),max(r.get('readback',{'n':0}).values()))
        if r.get('verified'):
            c=r['comparison']
            print(c['tick_differences']['0'],c['first_measured_10mm'],c['hinge_live'])
            print('camera',[(k,v['mae'],v['correlation'])for k,v in r['initial_rgb'].items()])
    write('fromzero-96110.json',dict(job=job,rows=rows,official=False,
        limits='Initial-state restoration only. No expert action. First image is live raw RGB compared to a lossy recorded frame. Camera correlation does not imply feature identity. The source stores poses, not solver or actuator caches. A difference after distinct commands is not a physics-only test.'))
if __name__=='__main__':main()
