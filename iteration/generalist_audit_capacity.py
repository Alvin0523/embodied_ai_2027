"""Train-067 capacity cross-check and independent reset query comparison.
Saved tensors only. Distinguish frozen-camera teacher forcing from actual feedback.
"""
import numpy as np,torch
from pathlib import Path
from scipy.spatial.transform import Rotation
from generalist_audit_fromzero import ROOT as LIVE,BASE,D,read,write,sha,digest,accepted,decode,encode,load,memory,bundle,training
from generalist_trajectory_data import files,load as cache
from generalist_data import manifest
ROOT=BASE/'night-generalist-capacity'
PLAN='0d0bb6bf73d265fe783140d41e9755cde43b95191059f834dd615dd6adcd0fae'
ENTRY='9a4d33cc055d45c5d6236bd63a2c6be009479634245e52bcc4cc7397e5d142b0'
def groups(x,y):
    x,y=x.reshape(-1,20),y.reshape(-1,20)
    px,py=[a[:,:14].reshape(len(a),2,7)for a in (x,y)]
    r,t=[Rotation.from_quat(p[:,:,3:].reshape(-1,4))for p in (px,py)]
    deg=(r.inv()*t).magnitude().reshape(-1,2)*180/np.pi
    delta=np.linalg.norm(px[:,:,:3]-py[:,:,:3],axis=-1)*1000
    b,c=[accepted(torch.from_numpy(a)).numpy()[:,16:]for a in (x,y)]
    return dict(n=len(x),L_R_mm=delta.mean(0).round(3).tolist(),L_R_deg=deg.mean(0).round(3).tolist(),
                signed_body_delta=(b-c).mean(0).round(5).tolist(),body_rms=float(np.sqrt(np.mean((b-c)**2))),
                grip_sign=(np.sign(x[:,14:16])!=np.sign(y[:,14:16])).sum(0).tolist())
def verify(receipt,i,e,before):
    a_name='fit'if i==0 else'control'
    name=('before-'if before else 'after-')+a_name
    path=receipt/(name+'.npz')
    if not path.exists():return None
    row=next(r for r in manifest()if int(r['episode'])==e)
    assert row['split']==('train'if i==0 else'dev')
    x=bundle(path);idx=x['tick']
    known=np.sort(np.concatenate([cache(f)['ix'].numpy()for _,_,f,_ in files([row],['edges','approach','dense']if i==0 else [],dev=i==1)]))
    assert np.array_equal(idx,known)and idx[0]==0
    path_demo,a,q=load(e)
    assert row['action_hash']==digest(a)
    prev=accepted(torch.from_numpy(np.concatenate([np.zeros_like(a[:1]),a[:-1]]))).numpy()
    causal=memory(dict(q=q,tick=np.arange(len(q)),prev=prev))
    assert np.array_equal(x['feedback'],prev[idx]) and abs(causal[idx]-x['context']).max()<1e-5
    truth=a[idx[:,None]+np.arange(16)]
    assert x['pred'].shape==truth.shape and np.isfinite(x['pred']).all()
    assert float((encode(torch.from_numpy(truth))-encode(torch.from_numpy(x['truth']))).abs().max())<2.e-6
    pred=x['pred'];report=dict(episode=e,split=row['split'],queries=len(idx),source=str(path),sha=sha(path),
       reset_action=groups(pred[0,0],truth[0,0]),reset_chunk4=groups(pred[0,:4],truth[0,:4]),
       reset_chunk16=groups(pred[0],truth[0]),early_teacher4=groups(pred[idx<=160,:4],truth[idx<=160,:4]),
       all_teacher4=groups(pred[:,:4],truth[:,:4]))
    if before:
        live=LIVE/'96110'/str(i)
        if (live/'summary.json').exists():
            tr=bundle(live/'trace.npz')
            assert not tr['prior'][0].any()and np.array_equal(tr['context'][0],x['context'][0])
            assert np.array_equal(tr['q'][0],q[0])and not q[0].any()
            initial=tr['chunks'][0]
            report.update(live_reset_action=groups(initial[0],truth[0,0]),
               live_minus_cache_at_reset=groups(initial[0],pred[0,0]),
               live_minus_cache_chunk4=groups(initial[:4],pred[0,:4]))
            ticks,lhs,rhs=np.intersect1d(idx,np.arange(len(tr['q']))*4,return_indices=True)
            use=ticks<=160
            report['matched_rows_0_160']=dict(cache=groups(pred[lhs[use],:4],truth[lhs[use],:4]),
                live=groups(tr['chunks'][rhs[use],:4],truth[lhs[use],:4]))
    print(name,len(idx),report['reset_action']['L_R_mm'],report['early_teacher4']['L_R_mm'],report.get('live_minus_cache_at_reset',{}).get('L_R_mm'))
    return report
def main():
    torch.set_num_threads(1)
    assert sha(ROOT/'plan.json')==PLAN and sha('iteration/night_generalist_capacity.py')==ENTRY
    spec,=read(ROOT/'plan.json')
    assert spec['diagnostic']and spec['train_episode']==67 and spec['control_episode']==541 and spec['windows']==617
    assert all(sha(k)==h for k,h in spec['files'].items())
    proof=training(Path(spec['warm']))
    assert all(s['checkpoint']==spec['warm']and s['sha256']==proof['sha256']for s in read(LIVE/'plan.json'))
    if not (ROOT/'job.id').exists():print('Plan verified, not dispatched yet');return
    job=(ROOT/'job.id').read_text().strip()
    r=read(ROOT/'dispatch.json')
    assert r['plan_hash']==PLAN and r['entry_hash']==ENTRY
    folder=ROOT/job/'0'
    report=[x for before in (True,False)for i,e in enumerate((67,541))if(x:=verify(folder,i,e,before))]
    output=dict(job=job,checkpoint=proof['sha256'],results=report,limits='One-sequence action tuning plus image-only regularization. Development control 541. First query holds public state/history and text constant between matched actor runs. Remaining teacher-forced and live observations differ. First differences also include batch shape and feature extraction numerics.')
    if (folder/'summary.json').exists():
        done=read(folder/'summary.json')
        assert done['adaptation_episodes']==1 and done['eligible']==False and done['updates']==1600 and done['examples']==38400
        rng=torch.Generator().manual_seed(2519)
        idx=torch.cat([torch.randperm(617,generator=rng) for i in range((38400-1)//617+1)])[:38400].numpy()
        assert digest(idx)==done['draw_sha256'] and len(np.unique(idx))==617
        z=cache(folder/'epoch-1-shard-12.pt')
        assert z['spec']==spec and z['info']==done
        assert all(not z['projections']['action_decoder.layer2.'+k][...,24:].count_nonzero()for k in ('W','b'))
        assert all(torch.isfinite(t).all()for k in ('context','projections','positions','block')for t in z[k].values())
        output.update(schedule_verified=True)
    write('capacity-parity-'+job+'.json',output)
if __name__=='__main__':main()
