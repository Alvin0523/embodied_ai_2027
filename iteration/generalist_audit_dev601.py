"""Isolated 601 replay verification, only saved train-free development source."""
from generalist_audit_handoffs import BASE,Path,read,torch,sha,np,h5py,bundle,PINS,accepted,checkpoint,verify,write
ROOT=BASE/'night-generalist-handoff-v6-dev601'
ARCHIVE=BASE/'generalist-dev-original/601/galbot_success.hdf5'
def main():
    torch.set_num_threads(1)
    job=(ROOT/'job.id').read_text().strip()
    assert job=='95882'
    r=read(ROOT/'dispatch.json')
    assert r['entry_hash']==sha('iteration/night_generalist_dev601.py')=='14a7f48be1bd1c9545f3bf79f71fbfb812e9275dcc99ff16f765fae0587c0986'
    assert r['plan_hash']==sha(ROOT/'plan.json')=='bfb0fdeac5dd3434751056031a5424cb26876d2dd2a012b1c68c4f277f36cc7b'
    assert all(sha('iteration/'+k+'.py')==h for k,h in PINS.items())
    rows=[]
    for i,s in enumerate(read(ROOT/'plan.json')):
        assert s['episode']==601 and s['split']=='dev' and s['assisted'] and not s['official']
        t=s['start'];assert t==(1076,1416)[i]
        assert s['module']=='generalist_spatial'
        assert all(sha(k)==h for k,h in {**s['inputs'],**s['files']}.items())
        src=ROOT/'input'/f'601-{t}'
        m=read(src/'source.json')
        assert m['split']=='dev'and m['episode']==601 and m['offset']==0 and m['state']==t-1
        assert m['last_accepted']==t-1 and m['observation']==t
        assert sha(ARCHIVE)==read(ARCHIVE.parent/'source.json')['files'][ARCHIVE.name]['sha256']
        if i==0:assert m['source_sha']==sha(ARCHIVE.parent/'source.json')
        else:assert Path(m['source'])==ARCHIVE
        hist=bundle(src/'history.npz')
        with h5py.File(ARCHIVE)as a,h5py.File(src/'snapshot.hdf5')as b:
            d=a['data/demo_0'];g=b['data/demo_0'];assert set(g)=={'initial_state'}
            src_state={}
            def gather(k,v):
                if isinstance(v,h5py.Dataset):
                    assert np.array_equal(v[()],d['states/'+k][t-1:t])
                    src_state[k]=v[0]
            g['initial_state'].visititems(gather)
            assert len(src_state)==16
            assert np.array_equal(d['obs/joint_pos'][t-64:t:4],hist['joints'])
            prior=accepted(torch.from_numpy(d['actions'][t-65:t])).numpy()
            assert np.array_equal(hist['prior'],prior[-1])and np.array_equal(hist['base'],prior[:-1:4,16:])
            target=d['states/rigid_object/Chamber002/root_pose'][25,:3]
            assert np.array_equal(target,bundle(src/'audit.npz')['part'])
        folder=ROOT/job/str(i)
        if not (folder/'summary.json').exists():continue
        proof=checkpoint(s['checkpoint'],s['module'])
        row=verify(ROOT,folder,s,src_state,hist,target,None,proof)
        rows.append(row)
        print(job,i,row['steps'],row['probe'],row['motion_bounds'],row['inside_bounds'],row['motion_plus_inside'])
    write('dev601-independent.json',dict(assisted=True,job=job,rows=rows))
if __name__=='__main__':main()
