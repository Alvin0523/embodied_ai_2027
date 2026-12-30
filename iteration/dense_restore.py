"""Local training experiment. Compare restored scene states against uninterrupted physics."""
import os,json,time
from pathlib import Path
root=Path(os.environ['GALBOT_TRAIN_ROOT'])
folder=root/'out/finish/dense'/os.environ['DENSE_NAME']
folder.mkdir(parents=True,exist_ok=True)
os.environ['ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA']='0.1'
from robofinals.applications.eval.entrypoints import env_server as factory
from robofinals.distributed.eval_config import load_eval_config
import numpy as np,torch
from robofinals.utils.isaac_data_compat import as_torch
def snapshot(env):
    def clone(obj):
        if isinstance(obj,dict):return {k:clone(v) for k,v in obj.items()}
        return as_torch(obj).detach().clone()
    return clone(env.unwrapped.scene.get_state(is_relative=True))
def diff(x,y):
    out={}
    for category,objects in x.items():
        for name,values in objects.items():
            for key,a in values.items():
                b=y[category][name][key]
                if not a.numel():continue
                assert a.shape==b.shape and torch.isfinite(b).all()
                k='/'.join([category,name,key])
                if key in ('root_pose','root_state') and a.shape[-1]>=7:
                    out[k+'/pos_mm']=float(abs(a[...,:3]-b[...,:3]).norm(dim=-1).max()*1000)
                    out[k+'/rot_deg']=float(2*torch.acos((a[...,3:7]*b[...,3:7]).sum(-1).abs().clamp(max=1)).max()*180/np.pi)
                else:out[k]=float((a.float()-b.float()).abs().max())
    return out
def run():
    cfg=load_eval_config(str(root/'chamber_server.local.json'))
    cfg.seed=6361
    path=next((root/'out/approach-study/confirm/guardedC29').glob('6-*/trace.npz'))
    with np.load(path) as z:a=z['cmd'].copy().astype('f')
    for s in (slice(3,7),slice(10,14)):
        a[:,s]=a[:,s]/np.linalg.norm(a[:,s].astype('d'),axis=1,keepdims=True)
    a=torch.from_numpy(a)
    assert torch.isfinite(a).all() and a.shape[1]==20
    env=factory.make_env(cfg,factory.app_launcher_args)
    env.reset()
    cuts=[176,344,800,948,1040,1352]
    events=[];bank={};future={};lag=16
    def step(i):
        _,_,term,trunc,_=env.step(a[i:i+1].clone())
        assert not term.any() and not trunc.any()
    def publish():
        tmp=folder/'results.tmp'
        tmp.write_text(json.dumps(events,indent=2,allow_nan=False));tmp.replace(folder/'results.json')
    try:
        print('scene keys',list(snapshot(env)),flush=True)
        for i in range(cuts[-1]+lag):
            if i in cuts:
                bank[i]=snapshot(env)
                torch.save(bank[i],folder/f'state-{i}.pt')
                print('captured',i,flush=True)
            step(i)
            if i+1-lag in cuts:future[i+1-lag]=snapshot(env)
        for t in cuts:
            env.reset_to(bank[t],env_ids=None,is_relative=True)
            start=diff(bank[t],snapshot(env))
            for i in range(t,t+lag):step(i)
            after=diff(future[t],snapshot(env))
            events.append(dict(tick=t,lag=lag,immediate=start,after=after))
            publish()
            print('restored',t,sorted(after.items(),key=lambda v:-v[1])[:3],flush=True)
        print('restore sweep complete',flush=True)
    finally:
        env.close()
        factory.simulation_app.close()
if __name__=='__main__':run()
