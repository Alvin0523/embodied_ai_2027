"""CPU-only action, clock and training-input audit. Never opens a nontraining episode."""
import csv,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
from safetensors.numpy import load_file
from generalist_codec import encode,decode,accepted,previous,fit_stats,wheel_commands,wheel_coordinates,fk
from geometry import defaults,mat
from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA

ROOT=Path('out/recheck/generalist-codec')
CHECK=Path('pilot/batch-1798098725/checkpoints/001000/pretrained_model')
def save(name,contents):
    ROOT.mkdir(exist_ok=True,parents=True)
    def cv(x):
        if isinstance(x,(np.ndarray,torch.Tensor)):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    (ROOT/name).write_text(json.dumps(contents,indent=2,default=cv,allow_nan=False))

def train_rows():
    with Path('out/anchor-check/manifest.csv').open() as stream:
        rows=[v for v in csv.DictReader(stream) if v['split']=='train']
    assert len(rows)==len(set(r['episode'] for r in rows))==802
    return rows

def load(r):
    assert r['split']=='train'
    rec=json.loads((Path('out/galbot-live/validated')/('%03d.json'%int(r['episode']))).read_text())
    assert rec['split']=='train' and rec['fps']==30 and int(rec['frames'])==int(r['frames'])
    path=Path(rec['path']);f=next((path/'data').rglob('*.parquet'))
    table=pq.read_table(f,columns=['action','observation.state','timestamp','frame_index'],use_threads=False)
    def vec(n):
        col=table[n].combine_chunks()
        return col.values.to_numpy().reshape(len(col),-1).astype('f',copy=True)
    a=vec('action');q=vec('observation.state')
    assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash']
    assert np.isfinite(a).all() and np.isfinite(q).all()
    assert a.shape==(int(r['frames']),20) and q.shape==(len(a),77)
    idx=table['frame_index'].to_numpy()
    assert np.array_equal(idx,np.arange(len(a)))
    err=abs(table['timestamp'].to_numpy()*30-idx)
    assert err.max()<.1
    return path,a,q,float(err.max())

def normstats():
    return load_file(str(next(CHECK.glob('policy_preprocessor*.safetensors'))))

class Stats:
    def __init__(self,d):
        self.count=0;self.low=np.full(d,np.inf);self.high=-self.low
        self.sum=np.zeros(d);self.squares=np.zeros(d)
    def add(self,x):
        self.low=np.minimum(self.low,x.min(0));self.high=np.maximum(self.high,x.max(0))
        self.count+=len(x);self.sum+=x.sum(axis=0,dtype='d')
        self.squares+=np.square(x,dtype='d').sum(axis=0)
    def export(self):
        mu=self.sum/self.count
        return dict(count=self.count,mu=mu,sd=np.sqrt(np.maximum(0,self.squares/self.count-mu**2)),
                 low=self.low,high=self.high)

def run():
    rows=train_rows()
    cached=normstats()
    a_stats=Stats(20);z_stats=Stats(24);q_stats=Stats(77)
    escaped={'action':np.zeros(20,np.int64),'observation.state':np.zeros(77,np.int64)}
    grip_count=[Counter(),Counter()]
    peak=dict(clock_frames=0.,quat_norm=0.,translation=0.,matrix=0.,gripper=0.,wheels=0.,body=0.,rot_dot=0.)
    sign=np.zeros(2,dtype=np.int64)
    offsets=[];chunks=0
    for i,r in enumerate(rows):
        path,a,q,clock=load(r)
        for key,data in [('action',a),('observation.state',q)]:
            escaped[key]+=((data<cached[key+'.min'])|(data>cached[key+'.max'])).sum(0)
        a_stats.add(a);q_stats.add(q)
        u=torch.from_numpy(a)
        z=encode(u)
        p=decode(z)
        z_stats.add(z.numpy())
        assert np.isfinite(z.numpy()).all() and torch.isfinite(p).all()
        peak['clock_frames']=max(peak['clock_frames'],clock)
        for j in [0,1]:
            v,n=np.unique(a[:,14+j],return_counts=True)
            grip_count[j].update({str(float(k)):int(o) for k,o in zip(v,n)})
        qa=u[:,:14].reshape(-1,2,7)[...,3:]
        qp=p[:,:14].reshape(-1,2,7)[...,3:]
        sign+=((qa*qp).sum(-1)<0).sum(0).numpy()
        for k,d in [('quat_norm',qa.norm(dim=-1)-1),('translation',(u-p)[:,[0,1,2,7,8,9]]),
                    ('matrix',mat(qa)-mat(qp)),('gripper',(u-p)[:,14:16]),('wheels',(u-p)[:,16:]),
                    ('body',(accepted(u)-accepted(p))[:,16:]),
                    ('rot_dot',1-(qa*qp).sum(-1).abs())]:
            peak[k]=max(peak[k],float(d.abs().max()))
        ix=torch.tensor([0,1,len(u)//2,len(u)-16],dtype=torch.long)
        pa=previous(u,ix)
        assert not pa[0].any() and torch.equal(pa[1:],accepted(u[ix[1:]-1]))
        ori=fk(torch.from_numpy(q[ix]))
        measured=ori[:,0,:,:3,3].flatten(1)
        offsets.append((z[ix,:6]-measured).reshape(-1,2,3).norm(dim=-1).numpy())
        y=u[ix[:,None]+torch.arange(16)]
        code=encode(y,ori,'relative6')
        assert (encode(decode(code,ori,'relative6'),ori,'relative6')-code).abs().max()<3e-6
        chunks+=len(ix)
        if i%100==0:print('train',i,len(a),peak,flush=True)
    total=q_stats.count
    assert max(peak[k] for k in ['translation','matrix','gripper','wheels','body'])<1e-5
    summary=dict(episodes=len(rows),frames=total,windows_checked=chunks,grip=[dict(c) for c in grip_count],
           max_error=peak,quaternion_sign_changes=sign,legacy=a_stats.export(),code=z_stats.export(),
           state=q_stats.export(),outside_pilot_minmax=escaped,
           sampled_fk_command_gap_mm=np.percentile(1000*np.concatenate(offsets),[50,90,99],axis=0),
           fields=list(OBSERVATION_SCHEMA))
    save('train.json',summary)
    print('PASS',len(rows),total,summary['grip'],peak,'max null',
          max(abs(z_stats.low[-1]),abs(z_stats.high[-1])),flush=True)
    print('Clipped fractions, pilot stats',
          {k:np.round(v/total,5) for k,v in escaped.items()},flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    run()
