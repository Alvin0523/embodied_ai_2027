"""Cross-check measured labels against raw public training wrist observations independently."""
import sys,json,time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from generalist_render_targets import TARGET,TRAIN,READY,ORIG,indices,load,read,sha,Path,emit,allowed
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
def audit(ep,record):
    path=TRAIN/f'{ep:03}.pt';meta=read(READY/f'{ep:03}.json')
    assert record['split']==meta['split']=='train' and record['action_hash']==meta['action_hash']
    assert meta['sha256']==sha(path)
    d=load(path);offset=meta['offset'];n=meta['frames']
    src=ORIG/str(ep)/'galbot_success.hdf5' if ep!=1 else Path('pilot/original1/galbot_success.hdf5')
    with h5py.File(src,'r') as f:
        z=f['data/demo_0'];idx=slice(offset,offset+n)
        eef=z['obs/eef_pos'][idx].astype('d')
        grip=-z['actions'][idx,14:16]
        root=np.concatenate([z['initial_state/articulation/robot/root_pose'][()],z['states/articulation/robot/root_pose'][()]])[idx].astype('d')
        joint=np.concatenate([z['initial_state/articulation/Chamber001_01/joint_position'][()],z['states/articulation/Chamber001_01/joint_position'][()]])[idx]
        assert np.array_equal(d['interactive'][:,0,0].numpy(),-joint[:,0])
    assert eef.shape==(n,2,3)
    R=Rotation.from_quat(root[:,3:]);xyz=root[:,:3]
    errs={}
    for k,t in enumerate([4,16,48]):
        actual=eef[t:]-eef[:-t]
        local=np.einsum('nij,nkj->nki',R[:-t].inv().as_matrix(),actual)
        target=d['world'][:-t,k].numpy()
        body=R[:-t].inv().apply(xyz[t:]-xyz[:-t])
        turn=(R[:-t].inv()*R[t:]).as_euler('xyz')[:,2]
        wrist_error=np.linalg.norm(local-target[:,:6].reshape(-1,2,3),axis=2)
        assert np.max(abs(target[:,6:8]-body[:,:2]))<2e-6
        assert np.max(abs(target[:,8]-turn))<2e-6
        assert np.array_equal(target[:,9:11],grip[t:])
        errs[t]=dict(max=float(wrist_error.max()),p99=float(np.quantile(wrist_error,.99)),max_index=int(wrist_error.max(1).argmax()),
            rows_above_1mm=int((wrist_error.max(1)>.001).sum()))
    for k,t in enumerate([0,48,112]):
        assert np.array_equal(d['interactive'][:n-t,k,-2:].numpy(),grip[t:])
        assert d['interactive_mask'][:,k].sum()==n-t
    return dict(episode=ep,offset=offset,wrist=errs)
def check_stats(ordered):
    stats=load(TARGET/'stats.pt')
    errors={}
    for kind,mask in [('world','mask'),('interactive','interactive_mask'),('se2',None)]:
        values=[]
        for i in ordered:
            d=load(TRAIN/f'{i:03}.pt')
            x=d[kind].numpy()
            if mask:values.append([x[:,j][d[mask][:,j].numpy()] for j in range(3)])
            else:values.append([x.copy()])
        means=[];sd=[]
        for j in range(len(values[0])):
            x=np.concatenate([v[j] for v in values])
            means.append(x.mean(axis=0,dtype='d'));sd.append(np.maximum(x.std(axis=0,dtype='d'),.02))
        errors[kind]=float(max(abs(np.asarray(means)-stats[kind+'_mean'].numpy()).max(),abs(np.asarray(sd)-stats[kind+'_std'].numpy()).max()))
        assert errors[kind]<1.e-6,errors
    return errors
def main():
    torch.set_num_threads(1)
    order,rows=indices();completed={}
    start=time.monotonic()
    while time.monotonic()-start<2400:
        for i in order:
            if i in completed or not (READY/f'{i:03}.json').exists():continue
            assert allowed(TARGET)
            completed[i]=audit(i,rows[i])
            if len(completed)%25==0:print('Independent training wrist checks',len(completed),completed[i],flush=True)
        if len(completed)==216 and (TARGET/'index.json').exists():
            records=[completed[k] for k in order]
            summary={}
            for t in [4,16,48]:
                rows=[m['wrist'][t] for m in records]
                summary[t]=dict(max=max(x['max'] for x in rows),max_p99=max(x['p99'] for x in rows),
                                rows_above_1mm=sum(x['rows_above_1mm'] for x in rows))
            print('Wrist residuals m',summary,flush=True)
            stats=check_stats(order)
            print('Independent population statistics',stats,flush=True)
            emit(TARGET/'audit.json',dict(wrist_m=summary,statistics_max_error=stats,records=records))
            return
        if '--follow' not in sys.argv:
            print('All available episodes checked',len(completed));return
        time.sleep(15)
    raise RuntimeError('Still awaiting training labels')
if __name__=='__main__':main()
