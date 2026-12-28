"""Independent CPU-only source, sensor, training bank and feature checks for V17/19/20."""
from generalist_audit import D,BASE,read,write
from generalist_audit_v2 import digest_file
from generalist_trajectory_data import load
from generalist_data import LAGS,measure,context
from generalist_opening_starts import BANK
from generalist_warpstudy import Bank
from generalist_route_train import training_routes
from generalist_odopublic_codec import reading,history
from generalist_spatial_codec import absolute,encode
import generalist_public as a17,generalist_route as a19
from pathlib import Path
import torch,numpy as np
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
R=BASE/'generalist-render'
def cameras(cls,bank):
    # Confirm independently by channel-first 2D pooling of each native 8x8 camera.
    torch.manual_seed(151)
    cue=cls().eval()
    v=bank['vl'][:3].float();mask=bank['image'][:3].bool()
    assert (mask.sum(1)==192).all()
    x=v[mask].reshape(9,8,8,2048)
    first=F.avg_pool2d(x.permute(0,3,1,2),2).permute(0,2,3,1).reshape(3,3,4,4,2048)
    coded=cue.z(first)
    small=F.avg_pool2d(coded.reshape(9,4,4,64).permute(0,3,1,2),2).permute(0,2,3,1).reshape(3,-1)
    big=cue.visual(coded.reshape(3,-1))
    pose,dense,pooled=cue.cameras(v,mask)
    err=[float((u-w).abs().max())for u,w in ((pose,cue.location(big)),(dense,big),(pooled,small))]
    assert max(err)<6e-6
    varying=[]
    for i in range(3):
        w=v.clone();w[0,torch.where(mask[0])[0][i*64:i*64+64]]=0
        change=cue.cameras(w,mask)[2]-pooled
        assert not change[1:].any()
        diff=change[0].reshape(3,-1).abs().max(1).values
        assert (diff>0).nonzero().flatten().tolist()==[i]
        varying.append(float(diff[i]))
    return dict(max_pool_error=err,isolated_camera_peak_delta=varying)
def live(f):
    with np.load(f/'physical.npz')as d:
        q,p,r=[torch.from_numpy(d[k]) for k in ('joint_pos','eef_pos','eef_quat')]
        b=d['articulation/robot/root_pose']
    yaw=Rotation.from_quat(b[:,3:]).as_matrix()[:,:2,0]
    actual=torch.from_numpy(np.column_stack([b[:,:2],yaw,p.numpy().reshape(len(b),-1)])).float()
    now,pos,rot=reading(q,p,r,True)
    assert (now-actual).abs().max()<2.e-5
    assert torch.equal(now[:,4:],p.flatten(1))
    k=torch.arange(0,1200,4)
    by_input=history(now[k][(torch.arange(len(k))[:,None]-torch.tensor([0]+[l//4 for l in LAGS])).clamp_min(0)])
    by_tick=actual[(k[:,None]-torch.tensor((0,)+LAGS)).clamp_min(0)]
    direct=torch.cat([by_tick[:,0],(by_tick[:,:1]-by_tick[:,1:]).flatten(1)],1)
    err=float(abs(by_input-direct).max())
    assert err<4.e-5 and not by_input[0,10:].any()
    return dict(init=now[0,:4].tolist(),max_lag_abs=err,max_now_abs=float((now-actual).abs().max()))
def bankcheck(rows):
    bank=Bank(index_hash='a961aa604faf6e6a84fc93b37ea09570100cad600189d5ff0831381a2dbd0628')
    x=bank.paired;y=bank.common
    assert len(bank)==14188 and all(r['split']=='train' for r in bank.meta['records'])
    assert {r['episode']for r in bank.meta['records']}=={r['episode']for r in rows}
    for k in ['target','feedback']:
        z=x[k]
        assert torch.equal(z[0,...,:16],z[1,...,:16])
    assert torch.equal(x['target'][0,...,:18],x['target'][1,...,:18])
    assert torch.equal(x['target'][0,...,21:23],x['target'][1,...,21:23])
    assert torch.equal(x['context'][...,:18],x['context'][0:1,...,:18].expand_as(x['context'][...,:18]))
    assert torch.equal(x['context'][...,95:98],x['feedback'][...,16:19])
    assert torch.equal(y['has_odo'],torch.ones_like(y['has_odo']))
    # Use root xy and heading estimated only from public sensors. Independently
    # account for small nonplanar components by comparing changes at fixed local q.
    def unfold(v,n):
        z=v.reshape(2,len(bank),5,n)
        return torch.cat([z[:,:,:1],z[:,:,:1]-z[:,:,1:]],2)
    u=unfold(x['odometry'],10);v=unfold(x['context'],98)
    assert not torch.any(abs(v[0,:,:,:18]-v[1,:,:,:18])>2.e-6)
    angle=torch.atan2(u[...,3],u[...,2]).diff(dim=0)[0]
    cos=angle.cos()[...,None];sin=angle.sin()[...,None]
    wrist=u[...,4:].reshape(2,len(bank),5,2,3)
    local=wrist[...,:2]-u[...,:2].unsqueeze(3)
    reconstructed=torch.stack((cos*local[0,...,0]-sin*local[0,...,1],sin*local[0,...,0]+cos*local[0,...,1]),-1)
    err=float(abs(reconstructed-local[1]).max());assert err<5.e-6
    assert (wrist[0,...,2]-wrist[1,...,2]).abs().max()<1e-6
    worst=0.
    for j in range(2):
        for i in range(0,len(bank),512):
            d=slice(i,i+512);target=x['target'][j,d];args=(x['context'][j,d],x['feedback'][j,d],False,False,False)
            raw=encode(target,*args)
            z=absolute(raw,*args)
            worst=max(worst,float(abs(z-target).max()))
    assert worst<4.e-6
    shift=u[1,:,0,:2]-u[0,:,0,:2]
    return dict(pairs=len(bank),source_count=len(y['episode'].unique()),max_abs_frame=err,max_abs_decode=worst,
             shift_p50_p95_mm=(1000*shift.norm(dim=-1).quantile(torch.tensor([.5,.95]))).tolist(),max_tick=int(y['ix'].max()))
def labels(rows):
    public,route=[read(BASE/('night-generalist-'+k)/'plan.json')for k in ('public','route')]
    for plan in (public,route):
        assert all(r['frame']=='base' and not r['prior_pos']and not r['prior_rot'] for r in plan)
        assert all(r['files']==plan[0]['files']for r in plan)
    for seed in (2519,7193):
        assert len({r['expected_draw']for r in public+route if r['seed']==seed})==1
    assert all(r['use_world']for r in route)
    result={}
    for row in route[:3]:
        kind=row['route_type']
        labels,distribution=training_routes(kind,rows)
        assert distribution==row['learned_prior']
        use=labels[torch.tensor([r['episode']for r in rows])]
        one=a19.route_code(use);count=one.sum(0)
        assert torch.equal(count/count.sum(),torch.tensor(distribution))
        assert int((one.sum(1)==0).sum())==int(kind=='joint')
        result[kind]=dict(map=int(count.argmax()),counts=count.int().tolist(),unknown=int((use<0).sum()))
    return result
@torch.no_grad()
def main():
    torch.set_num_threads(1)
    rows=read(R/'public-v18/index.json')['records']
    assert len(rows)==802 and all(r['split']=='train'for r in rows)
    assert a17.CAMS==a19.CAMS==('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb')
    data=load(Path(read(BANK/'index.json')['parts'][0]['path']))
    observations={}
    for group,job in [('v11','96110'),('067','96140')]:
        for i in (0,1):
            observations[f'{job}-{i}']=live(BASE/('night-generalist-handoff-fromzero-'+group)/job/str(i))
    names=['generalist_public','generalist_route','night_generalist_pair17','night_generalist_pair19','night_generalist_alignment_fit','generalist_alignment_plan','generalist_warpstudy','generalist_odopublic_codec']
    pins={k:digest_file('iteration/'+k+'.py')for k in names}
    results=dict(pins=pins,observations=observations,camera17=cameras(a17.SpatialContext,data),camera19=cameras(a19.SpatialContext,data),latents=labels(rows),offsets=bankcheck(rows))
    write('public-route-alignment.json',results)
    print(results['camera17'],results['camera19'],results['latents'],results['offsets'])
if __name__=='__main__':main()
