"""Independent CPU diagnostic of command integration error with measured A/B checkpoints."""
from generalist_codec_expand_sources import *
from generalist_codec_sync_audit import independent
from generalist_codec_bar import body_rot
from generalist_codec_sync_data import emit
from scipy.spatial.transform import Rotation
import argparse,time

def stats(x):
    return dict(n=len(x),median_p90_p95_p99_max=np.percentile(x,[50,90,95,99,100]).round(4),
                mean=round(float(x.mean()),4),over20_fraction=round(float((x>20).mean()),5),
                over50_fraction=round(float((x>50).mean()),5))
def collect(ds,record,mode,path):
    e=record['episode'];n=record['frames']
    src,r,metadata=ds.source(e,verify=False)
    assert metadata==record['source']
    sl=slice(r['offset'],r['offset']+n)
    with h5py.File(src,'r') as f:
        d=f['data/demo_0'];a=d['actions'][sl]
        assert npdigest(a)==r['action_hash']
        k='articulation/robot/root_pose'
        root=np.concatenate([d['initial_state/'+k][()],d['states/'+k][()]])[sl].astype('d')
        w=d['obs/eef_pos'][sl].astype('d')
    p=root[:,:3];R=body_rot(root);Rt=R.transpose(0,2,1)
    measured=np.einsum('nji,nhj->nhi',R,w-p[:,None,:])
    predicted,BR=independent(a);BRt=BR.transpose(0,2,1)
    v=load(path/'train'/f'{e:03}.pt');u=ds.old_tensor(e,SYNC)
    assert torch.equal(v['ix'],u['ix']) and v['measured']
    t=v['ix'].numpy(); per={}; maxima={}
    for h in (1,4,8,16):
        j=np.flatnonzero(t+h<n);start=t[j];end=start+h
        loc=Rt[start]@(p[end]-p[start])[...,None];rel=Rt[start]@R[end]
        guess_loc=BRt[start]@(predicted[end]-predicted[start])[...,None];guess_rel=BRt[start]@BR[end]
        truth=(Rt[start,None]@(w[end]-p[start,None])[...,None])[...,0]
        guess=(guess_rel[:,None]@measured[end,...,None])[...,0]+guess_loc[:,None,:,0]
        assert abs(v['tcp'][j,h-1].numpy().reshape(-1,2,3)-truth).max()<1e-6
        discrepancy=float(abs(u['tcp'][j,h-1].numpy().reshape(-1,2,3)-guess).max())
        if e not in ds.old:assert discrepancy<1.e-5,(e,discrepancy)
        err=np.linalg.norm(guess-truth,axis=2)*1e3
        movement=np.linalg.norm(measured[end]-truth,axis=2)*1e3
        rerr=np.linalg.norm((loc-guess_loc)[...,0],axis=1)*1e3
        tilt=Rotation.from_matrix(rel.transpose(0,2,1)@guess_rel).magnitude()*180./np.pi
        origin_world=np.abs(p[end,2]-p[start,2])*1e3
        turn=np.arctan2(rel[:,1,0],rel[:,0,0])
        cmd_turn=np.arctan2(guess_rel[:,1,0],guess_rel[:,0,0])
        k,s=np.unravel_index(err.argmax(),err.shape)
        maxima[h]=dict(episode=e,t=int(start[k]),side='LR'[s],mm=err[k,s],dZ_mm=origin_world[k],
                       measured_dxy_mm=1e3*loc[k,:2,0],approx_dxy_mm=1e3*guess_loc[k,:2,0],
                       measured_yaw_deg=np.rad2deg(turn[k]),approx_yaw_deg=np.rad2deg(cmd_turn[k]),
                       rotation_error_deg=tilt[k],onset=mode['onset'],stop=mode['stop'])
        per[h]=dict(error=err.ravel(),motion=movement.ravel(),translation=np.repeat(rerr,2),
                    rotation=np.repeat(tilt,2),z=np.repeat(origin_world,2),episode=np.full(2*len(err),e),
                    lag=np.repeat(start-mode['onset'],2),phase=np.repeat(start-mode['stop'],2))
    return per,maxima

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--version',default='v12')
    version=parser.parse_args().version
    assert version.isalnum()
    dest=SYNC2/f'motion-{version}.json'
    assert not dest.exists()
    torch.set_num_threads(1);ds=Dataset()
    path=ROOT/f'sync-{version}';bp=ROOT/f'bar-{version}'
    modes=read(bp/'index.json'); modes={r['episode']:r for r in modes['records']}
    rows=read(path/'index.json')['records']
    assert all(r['episode']in ds.rows and r['episode']in modes and r['split']=='train' for r in rows)
    results=[];began=time.monotonic()
    for j,r in enumerate(rows):
        results.append(collect(ds,r,modes[r['episode']],path))
        if j%100==0:print('audit',j+1,round(time.monotonic()-began,1),flush=True)
    report={}
    for h in (1,4,8,16):
        series={k:np.concatenate([g[h][k]for g,_ in results])for k in results[0][0][h]}
        e=series['episode'];orig=np.isin(e,list(ds.old))
        peak=sorted([m[h] for _,m in results],key=lambda x:-x['mm'])
        err=series['error'];rot=series['rotation'];trans=series['translation']
        near=(series['lag']>=-48)&(series['lag']<=0)
        opening=series['phase']<=0
        moving=series['motion']>20
        subsets={'all':e>=0,'original':orig,'added':~orig,'travel':series['lag']<-48,
             'near':near,'rise':opening&(series['lag']>0),'post':~opening,'opening':opening,
             'moving':moving,'near_added':near&~orig,'opening_added':opening&~orig,
             'moving_added':moving&~orig,'opening_moving':opening&moving}
        info={k:stats(err[m])for k,m in subsets.items()}
        far=(err>50)
        if far.any():
            info['high_error']=dict(n=int(far.sum()),episodes=len(np.unique(e[far])),
                    opening_count=int((far&opening).sum()),near_count=int((far&near).sum()),
                    dZ_mm=np.percentile(series['z'][far],[50,90]),rotation_error_deg=np.percentile(rot[far],[50,90]),
                    translation_error_mm=np.percentile(trans[far],[50,90]),tilt_or_translation_fraction=float(
                    ((rot[far]>2.)|(trans[far]>30)).mean()))
        info['largest_in_added']=[r for r in peak if r['episode']not in ds.old][:5]
        info['largest_overall']=peak[:5]
        report[h]=info
        print('Horizon',h,{k:info[k]['median_p90_p95_p99_max'].tolist()for k in ('added','near','opening','moving')},info.get('high_error'),flush=True)
    emit(dest,dict(version=version,episodes=len(results),added=len(results)-216,
          index_sha256=sha(path/'index.json'),source_sha256=sha(Path(__file__)),summary=report,
          note='Training-only diagnostic. Compare measured bilateral wrist xyz at query t+h in base at t vs four-step command-integrated trajectory, holding observed relative wrist motion fixed. Per-side query Euclidean millimetres. Rotation in degrees, translation in millimetres. Near is last 48 ticks through measured onset. Movement criterion >20 mm displacement due to base alone. Large residuals indicate motion not explained by integrated controls, not necessarily any particular contact.'))
if __name__=='__main__':main()
