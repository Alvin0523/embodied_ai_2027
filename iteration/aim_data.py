"""Fit grasp-centered targets on successful demonstration windows."""
from contact_model import features,torch,encode,base,fk
from contact_frames import R,index,np
from pathlib import Path
D=Path('out/finish/aim')
def state(raw,prev,older):
    o=fk(raw)[:,0]
    cmd=encode(prev,None,'absolute6')[:,:18]
    meas=o[:,:,:3,3].flatten(1)
    return torch.cat([meas,o[:,:,:2,:3].flatten(1),cmd,cmd[:,:6]-meas,raw[:,[65,69]],prev[:,14:16].sign(),prev[:,7:10]-older[:,7:10]],1)
def main():
    parts=[]
    for row in index():
        ep=int(row['episode'])
        with np.load(R/'samples'/('%03d.npz'%ep)) as d:
            t=d['delta']
            g=int(np.flatnonzero(t==0)[0])
            prev=d['prev'];y=d['y']
            assert np.array_equal(prev[1:],y[:-1,3])
            parts.append(dict(im=d['images'],raw=d['raw'],prev=prev,y=y,old=prev[np.maximum(np.arange(len(t))-2,0)],offset=t,ep=d['episode'],goal=np.repeat(y[g:g+1,0,7:10],len(t),0),dev=np.full(len(t),row['split']=='dev')))
    z={k:torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in parts[0]}
    del parts
    z['x']=state(z.pop('raw'),z['prev'],z.pop('old'))
    y=z.pop('y')
    z['a']=torch.cat([encode(y,None,'absolute6')[...,:18],base(y),y[...,14:16].sign()],2)
    z['goal']-=z['prev'][:,7:10]
    print(z['x'].shape,z['im'].shape,z['a'].shape)
    assert z['x'].shape[1]==49
    torch.save(z,D/'data.tmp')
    (D/'data.tmp').replace(D/'data.pt')
if __name__=='__main__':main()
