"""Matched dev rows with identical proprioception at time zero."""
from generalist_audit_modality import ROOT,CACHE,D,read,write,unpack
import numpy as np
from pathlib import Path

def main():
    pair=read(ROOT/'matches.json')
    jid=(ROOT/'job.id').read_text().strip()
    samples={}
    for j,episode in enumerate(pair['episodes']):
        d=unpack(CACHE/f'{episode:03d}.pt')
        if d['context'][0,18:95].any():continue
        f=unpack(Path('out/joint-pilot/features')/f'{episode:03d}.pt')
        assert f['ix'][0]==d['ix'][0]==0
        samples[j]=(d['context'][0].numpy(),f['state'][0].numpy(),f['vl'][0].float().numpy())
    selected=np.array(sorted(samples))
    donor=np.array(pair['donor_row'])[selected]
    assert len(selected)==4 and sorted(donor.tolist())==selected.tolist()
    for j,k in zip(selected,donor):
        a,b=samples[j],samples[k]
        assert np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1]) and not np.array_equal(a[2],b[2])
    stats={}
    for i,meta in enumerate(read(ROOT/'plan.json')):
        folder=ROOT/jid/str(i)
        if not (folder/'summary.json').exists():continue
        with np.load(folder/'measurements.npz') as f:
            assert np.array_equal(f['unaltered'][selected*20],f['proprioception'][selected*20])
            assert np.array_equal(f['unaltered'][donor*20],f['vision'][selected*20])
            a=f['unaltered'][selected*20,:4]
            b=f['vision'][selected*20,:4]
            y=f['target'][selected*20,:4]
            norm=lambda x:np.linalg.norm(x[:,:,:6].reshape(4,4,2,3),axis=-1).mean((0,1))*1000
            mean=lambda x:np.round(np.asarray(x,dtype=float),5).tolist()
            result=dict(name=meta['name'],shift_mm=mean(norm(a-b)),wrist_err_mm=mean(norm(a-y)),
                 body_shift=mean(np.linalg.norm((a-b)[:,:,18:21],axis=2).mean()),
                 body_err=mean(np.linalg.norm((a-y)[:,:,18:21],axis=2).mean()),
                 wrist_swap_err_mm=mean(norm(b-y)),body_swap_err=mean(np.linalg.norm((b-y)[:,:,18:21],axis=2).mean()))
        stats[str(i)]=result
        print(meta['name'],result['shift_mm'],result['wrist_err_mm'],result['body_shift'])
    write('matched-reset-'+jid+'.json',dict(episodes=np.array(pair['episodes'])[selected].tolist(),
         donors=np.array(pair['episodes'])[donor].tolist(),independent_pairs=2,rows=stats,
         limitation='Two independent reset pairs. Demonstrates image sensitivity at fixed measurements. Does not establish accuracy improvements.'))

if __name__=='__main__':main()

