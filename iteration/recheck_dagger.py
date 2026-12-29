"""One round of simulated teacher relabeling. The model only changes base feedback.
Two W1 learner histories, two held-out W2 histories from the same starting grasps.
No human, environment state, simulator point or privileged object position enters training.
"""
import json,numpy as np,torch,sys
from pathlib import Path
from geometry import fk,mat,base
from confirm_watch import atomic
R=Path('out/recheck')
W=Path('out/wipe')
def teacher(x,gain,cap):
    # Task-space reference = earlier gripper center at the inside-part grip.
    # Velocity gains and conservative speed limits come from demonstrations.
    return np.clip(x*gain,-cap,cap)
def query(p):
    z=np.load(p/'robot.npz');cmd=np.load(p/'trace.npz')['cmd']
    i=np.flatnonzero(np.diff((cmd[:,15]<0).astype(int))==1)+1
    assert len(i)==2
    frames=np.arange(i[1]+124,len(cmd),4)//4
    assert (i%4==0).all()
    held=(z['g'][frames,1]>.85)&(z['g'][frames,1]<1.665)
    frames=frames[np.logical_and.accumulate(held)]
    rr=mat(torch.tensor(z['r'][:,1])).numpy()
    tip=z['p'][:,1]-.21*rr[:,:,0]
    local=fk(torch.tensor(z['q'][frames]))[:,0,1,:3,:3].numpy()
    rb=(rr[frames]*[1,-1,-1])@local.transpose(0,2,1)
    d=((tip[i[0]//4]-tip[frames])[:,None]@rb)[:,0,:2]
    speed=base(torch.tensor(cmd[4*frames])).numpy()[:,:2]
    assert len(d)>2 and np.isfinite(d).all()
    return d,speed
def predict(x,z):
    # Zero error must give zero additional velocity.
    act=np.tanh(x@z['a']+z['b'])-np.tanh(z['b'])
    return np.clip(act@z['w'],-z['cap'],z['cap'])
def fit(k):
    seed=1911+k;rng=np.random.default_rng(seed)
    with np.load(R/'envelope.npz') as z:
        tr=z['arr_1']==0
        assert tr.sum()==712
        dx=np.stack([z['arr_'+str(i)][tr,:2] for i in (2,3,4)],1)
        # Approximate contact envelope. These are demonstration examples only.
        demos=-dx.reshape(-1,2)
        low=np.median(z['arr_5'][tr],0)
        base_z=np.median(z['arr_8'][tr])
    with np.load(W/'transfer-v2.npz') as z:
        gain=z['gain'][:2];cap=z['vmax'][:2]*.7
    def live(keys):
        rows=[query(next((W/'assisted').glob(k+'-*'))) for k in keys]
        return tuple(np.concatenate(q) for q in zip(*rows))
    x,v=live(['w1-0','w1-2'])
    test,_=live(['w2-0','w2-2'])
    def expert(a):return teacher(a,gain,cap)
    # High disagreement is an automatic screen. It is neither HG-DAgger nor Twin-DAgger.
    diff=np.linalg.norm(expert(x)-v,axis=1)
    hard=x[diff>=np.median(diff)]
    a=rng.normal(0,3.,size=(2,18));b=rng.normal(0,.5,size=(18,))
    def phi(q):return np.tanh(q@a+b)-np.tanh(b)
    scores=[]
    for key,relabel in [('demo',x[:0]),('aggregate',x),('disagree',hard)]:
        mat0=phi(demos);rhs=expert(demos)
        t=phi(relabel);extra=expert(relabel)
        weight=.4*len(demos)/max(1,len(t))
        w=np.linalg.solve(mat0.T@mat0+weight*t.T@t+.1*np.eye(len(b)),mat0.T@rhs+weight*t.T@extra)
        z=dict(a=a,b=b,w=w,cap=cap,low=low,dz=base_z,gain=gain)
        def err(q):return float(np.mean(np.linalg.norm(predict(q,z)-expert(q),axis=1)))
        row=dict(seed=seed,mode=key,demos=len(demos),labels=len(relabel),eval_frames=len(test),W2_velocity_error=err(test),demo_fit_error=err(demos))
        print(row,flush=True);scores.append(row)
        assert np.isfinite(w).all() and np.max(np.abs(predict(np.zeros((1,2)),z)))<1e-8
        np.savez(R/'models'/f'anchor-{key}-{k}.npz',**z)
    atomic(R/'results'/f'dagger-{k}.json',json.dumps(scores,indent=2))
if __name__=='__main__':fit(int(sys.argv[1]))
