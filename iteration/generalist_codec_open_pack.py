"""Train-only opening attribution and geometry labels. Versioned and independent of the actor."""
import sys,torch,time
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
from generalist_codec_open_extend import *
from generalist_render_targets import sha,published,load,allowed
TARGET=ROOT.parent/'opening-v1'
V2=ROOT.parent/'targets-v2'
def measured_pad(r,v):
    e=r['episode'];n=r['frames'];offset=r['offset']
    assert v['episode']==e
    d=public(r);end=int(v['mid'])+1;sl=slice(offset,offset+end)
    src=Path('pilot/original1/galbot_success.hdf5')if e==1 else Path(f'out/recheck/generalist-train-original/{e}/galbot_success.hdf5')
    with h5py.File(src,'r') as f:
        z=f['data/demo_0']
        def state(name):
            return np.concatenate((z['initial_state/'+name][()],z['states/'+name][:end+offset]))[sl]
        root=state('articulation/robot/root_pose')
        theta=-state('articulation/Chamber001_01/joint_position')[:,0]
        q=z['obs/joint_pos'][sl]
        wrist=z['obs/eef_pos'][sl];rot=Rotation.from_quat(z['obs/eef_quat'][sl].reshape(-1,4)).as_matrix().reshape(end,2,3,3)
    assert end<=len(d['outer'])
    assert theta[-1]>.62 and .014<theta[v['onset']]<.1
    b=Rotation.from_quat(root[:,3:]).as_matrix()
    lw=Rotation.from_euler('x',-theta[:,None].astype('d')).as_matrix()
    handle=HINGE+np.einsum('tij,hj->thi',lw,HANDLE)
    relative=np.einsum('tji,thj->thi',b,handle-root[:,None,:3])
    # Public track 'outer' is USD fingers [left r_finger, right l_finger]. These
    # are the two pads nearest their matching bars in the measured demonstrations.
    local=d['outer'][:end].astype('d')
    target=local-relative
    # Independent world-frame derivation from the HDF5 end-effector convention.
    # The HDF5 quaternion is a local X half-turn from the authored arm_link7 frame.
    pad_world=fingers(q,wrist,rot@np.diag([1.,-1.,-1.]))[0][:,[0,1],[1,0]]
    reference=np.einsum('tji,thj->thi',b,pad_world-handle)
    err=np.linalg.norm(reference-target,axis=-1).max(0)
    assert np.max(err)<6e-6,(e,err)
    # Check bar order, sign and hinge motion throughout the measured opening.
    a=dict(np.load(OUT/'raw'/f'{e:03}.npz'))
    take=a['t']<=v['mid'];ix=a['t'][take]
    lid_point=np.einsum('tji,thj->thi',lw[ix],np.einsum('tij,thj->thi',b[ix],target[ix]))
    ref=a['finger'][take][:,[0,1],[1,0]]-HANDLE
    assert abs(ref-lid_point).max()<6.e-6
    assert abs(target).max()<3 and np.isfinite(target).all()
    return torch.from_numpy(target).float(),err
def main():
    assert __debug__ and not (TARGET/'index.json').exists()
    torch.set_num_threads(1)
    folder=TARGET/'train';folder.mkdir(exist_ok=True,parents=True)
    idx=index();by_id={r['episode']:r for r in idx}
    ext=read(OUT/'extension.json');rough={x['episode']:x for x in ext['records']}
    a,sty,models=loadrows()
    real={int(e):dict(episode=int(e),style=int(sty[i]),active=int(a['h'][i]),onset=int(a['onset'][i]),mid=int(a['mid'][i]),
                       confidence=1.,stop=int(a['mid'][i]))for i,e in enumerate(a['episode'])}
    assert set(real)==set(by_id)
    records=[];sum1=torch.zeros(2,3,dtype=torch.float64);sum2=sum1.clone();count=torch.zeros(2,dtype=torch.int64)
    started=time.monotonic();coverage=np.zeros((2,4),dtype='i8')
    for j,r in enumerate(allrows()):
        assert allowed(TARGET)
        e=int(r['episode']);n=int(r['frames']);measured=e in real;v=real[e] if measured else rough[e]
        assert measured!=rough[e]['estimated'] and int(v['episode'])==e
        label=int(v['style']);confidence=float(v['confidence']);stop=int(v['stop'])
        assert label in [-1,0,1,2] and int(v['active'])==(-1 if label<0 else int(label>0))
        if label<0:assert stop==-1 and confidence==0 and not measured
        else:assert 0<int(v['onset'])<stop<=v['mid']<n and confidence>=.8
        m=torch.arange(n)<=stop
        pads=torch.zeros(n,2,3,dtype=torch.float32);pad_mask=torch.zeros(n,2,dtype=torch.bool)
        if measured:
            ref=by_id[e];assert ref['action_hash']==r['action_hash'] and ref['frames']==n
            p,err=measured_pad(ref,v)
            assert p.shape==(stop+1,2,3)
            pads[m]=p;pad_mask[m]=True
            count+=pad_mask.sum(0);sum1+=p.double().sum(0);sum2+=p.double().square().sum(0)
        else:err=np.zeros(2)
        meta=dict(episode=e,split='train',action_hash=r['action_hash'],frames=n,measured=measured,style=label,active=int(v['active']),
             confidence=confidence,onset=int(v['onset']),mid=int(v['mid']),stop=stop)
        item=dict(meta,approach_mask=m,pads=pads,pad_mask=pad_mask)
        dest=folder/f'{e:03}.pt'
        digest=published(dest,item)
        copy=load(dest)
        for k,val in item.items():
            if isinstance(val,torch.Tensor):assert torch.equal(copy[k],val)
            else:assert copy[k]==val
        assert not pads[~pad_mask].any() and not pad_mask[~m].any() and not m[stop+1:].any()
        records.append(dict(meta,sha256=digest,approach_count=int(m.sum()),pad_count=pad_mask.sum(0).tolist(),max_pad_error=err.tolist()))
        coverage[int(measured),label+1]+=1
        if j%200==0:print('Checked',j,round(time.monotonic()-started,1),flush=True)
    mu=sum1/count[:,None];sd=(sum2/count[:,None]-mu.square()).clamp_min(0.).sqrt().clamp_min(.02)
    stats=dict(pads_mean=mu.float(),pads_std=sd.float(),pad_mean=mu.float(),pad_std=sd.float(),pad_count=count,
               style_count=torch.tensor(coverage[:,1:].sum(0)),train=802,measured=216)
    digest=published(TARGET/'stats.pt',stats)
    assert len(records)==802 and sum(r['measured']for r in records)==216 and coverage[1,0]==0
    assert np.array_equal(coverage,np.array([[165,58,230,133],[0,38,111,67]]))
    assert sha(TARGET/'stats.pt')==digest
    for r in records:assert sha(folder/f"{r['episode']:03}.pt")==r['sha256']
    audits={str(Path(__file__).with_name(f'generalist_codec_open{k}.py')):sha(Path(__file__).with_name(f'generalist_codec_open{k}.py')) for k in ('','_geom','_clear','_styles','_extend','_pack','_public')}
    docs={k:sha(OUT/k)for k in ('authored.json','clearance.json','styles.json','extension.json')}
    meta=dict(split='train',count=802,measured=216,rows=sum(r['frames']for r in records),source_code_sha256=sha(Path(__file__)),code_hashes=audits,source_hashes=docs,
        stats_sha256=digest,coverage=coverage.tolist(),coverage_order=['unknown','left','right_far','right_near'],
        style_counts=stats['style_count'].tolist(),pad_counts=count.tolist(),approach_samples=sum(r['approach_count']for r in records),
        max_pad_error=np.max([r['max_pad_error']for r in records],axis=0).tolist(),validation=ext['validation'],
        note='Training only. Styles are -1 unknown, 0 left, 1 farther right, 2 nearer right. Active is -1 unknown, 0 left, 1 right. Approach mask covers reset through mid on 216 measured demos. On accepted estimates it ends at onset plus 60 ticks. Uncertain episodes carry no style or pad loss. Preserve later actions and all uncertain examples. Estimates are based on public FK from offline expert trajectories. The confidence is a quality margin rather than a probability. Mid is an imprecise duration proxy for unmeasured episodes. Pairs are aligned left r_finger/right l_finger center minus moving left/right bar centers in current robot frame, m. Only pad_mask true has targets. These are supervised labels, never policy inputs.',
        records=records)
    emit(TARGET/'index.json',meta)
    print('Locked',coverage.tolist(),count.tolist(),meta['max_pad_error'],meta['approach_samples'],sha(TARGET/'index.json'),flush=True)
if __name__=='__main__':main()
