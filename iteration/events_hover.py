"""Evaluate the next command on one recorded hover, not a counterfactual rollout."""
from carry_parity import *
from carry_events import settings
from joint_features import Whole
from front_data import projection
from grip_validation import done,folder
from progress_watch import O,atomic
def ensemble(idx):
    out=[]
    for k in [idx*2,idx*2+1]:
        z=torch.load(R/'events'/f'{k}.pt',map_location='cpu',weights_only=True)
        assert z['info']['config']==settings(k)
        m=Carry();m.load_state_dict(z['net']);out.append((m.cuda().eval(),z))
    return out
@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    r=done('guardedC05')[2];p=folder(r)
    raw=torch.from_numpy(np.load(p/'robot.npz')['q']).float()
    a=torch.from_numpy(np.load(p/'trace.npz')['cmd']).float()
    tlist=list(range(1300,1501,20))
    views={}
    for c in CAMS:
        video=cv2.VideoCapture(str(next(p.rglob(c+'.mp4'))))
        frames=[]
        for t in tlist:
            video.set(cv2.CAP_PROP_POS_FRAMES,t)
            ok,v=video.read();assert ok
            frames.append(cv2.cvtColor(v,cv2.COLOR_BGR2RGB))
        views[c]=np.stack(frames)
        video.release()
    context=SimpleNamespace(m=Whole(),guard=SimpleNamespace(min_quiet=10),proj=projection().cuda())
    Placement.configure(context,3)
    nets=[context.ensemble]+[ensemble(i) for i in range(4)]
    runs=[]
    for j,t in enumerate(tlist):
        q=raw[t//4:t//4+1];arm=arm_state(q)
        obs={c:views[c][j] for c in CAMS}
        token=context.m.build({c:obs[c][None] for c in CAMS},q)
        cached=SimpleNamespace(build=lambda *args:token)
        for k,m in enumerate(nets):
            ex=SimpleNamespace(m=cached,ensemble=m,proj=context.proj,cmd=list(a[:t].split(4)),grasp_tick=r['grasp_tick'],votes=0,carry_log=[],release_tick=None)
            b=Placement.pack(ex,obs,q,arm)
            runs.append(dict(method=k-1,t=t,delta_mm=float((b[0,9]-a[t-1,9])*1000),probability=ex.carry_log[0][1],actual_change_mm=float((a[t,9]-a[t-1,9])*1000)))
    out=[]
    for k in range(-1,4):
        v=[x for x in runs if x['method']==k]
        out.append(dict(method=k,median_delta=float(np.median([x['delta_mm'] for x in v])),max_vote=max(x['probability'] for x in v),negative=sum(x['delta_mm']<0 for x in v),median_abs_disagreement=float(np.median([abs(x['delta_mm']-x['actual_change_mm']) for x in v]))))
    print(out)
    atomic(O/'GalBot-hover-study.json',json.dumps(dict(summary=out,rows=runs,note='One trajectory. Re-encoded video and recorded robot state. Teacher forced. Negative means a lower new commanded target. Method -1 is the controller used on this run.'),indent=2))
if __name__=='__main__':run()
