"""Offline first-change test of hybrid_center against archived, causal images.

Only the first different command is physically interpretable. Subsequent
observations on the recorded path are never interpreted as new outcomes.
No episodes, processes or scores are changed. CPU only.
"""
import cv2,json,numpy as np,torch
from pathlib import Path
from types import SimpleNamespace
from aim_policy import Focused,Aimed
from hybrid_center import install,Recenter,Proposal,Lateral
from mv_pick import MultiPickup,CAMS

D=Path('out/recheck/claude-evidence')
def read(p):return json.loads(p.read_text())

def cases():
    matched=read(D/'pickup-request.json')
    paths=[Path(r['path'])for r in matched if r['first'] is not None]
    extra=[p.parent for p in Path('out/recheck/hybrid').glob('*/*/*/summary.json')
           if read(p).get('permission') is not None and p.parent not in paths and not read(p)['assisted']]
    return paths,sorted(extra)


def diagnostic(obs,out,asked,view):
    image=obs[CAMS[2]]
    assert not asked and view<.35
    # A trusted reference frame with a known proposal cannot unilaterally
    # trigger a move. Bad states, stale views and low confidence fail shut.
    for mod in ('stale','zero','empty','other','disagree','nan','moving','closed','request','positive','nonfinite','outlier'):
        probe=Lateral()
        x={k:v.copy()for k,v in obs.items()}
        pred=out.copy()
        im=image.copy()
        if mod!='stale':im[0,0,0]^=1
        x[CAMS[2]]=im
        assert probe.apply(obs,out,False,view,lambda _:1.)is out
        if mod=='zero':x[CAMS[2]]=np.zeros_like(im)
        if mod=='empty':del x[CAMS[2]]
        if mod=='disagree':x['eef_pos'][1,0]+=.04
        if mod=='nan':x['eef_pos'][1,0]=np.nan
        if mod=='moving':pred[0,17]=.5
        if mod=='closed':pred[0,15]=-1.
        if mod=='outlier':x['eef_quat']*=2
        if mod=='nonfinite':x['joint_pos'][69]=np.nan
        change=probe.apply(x,pred,mod=='request',.8 if mod=='positive'else view,
                           lambda _:.1 if mod=='other' else 1.)
        assert change is pred and not probe.events,mod


@torch.inference_mode()
def check(p,models):
    s=read(p/'summary.json')
    z=np.load(p/'robot.npz')
    tr=np.load(p/'trace.npz')
    perm=tr['guard'][:,2]>0
    first=int(np.flatnonzero(perm)[0])
    close=s['first_close']
    assert first*4==s['permission'] and int(z['stride'])==4 and not s['assisted']
    last=min(int(np.flatnonzero(perm)[-1]),close//4 if close is not None else len(perm)-1)
    caps=[cv2.VideoCapture(str(next((p/'run'/'episodes').rglob(k+'.mp4'))),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])for k in CAMS]
    for c in caps:c.set(cv2.CAP_PROP_POS_FRAMES,(first-2)*4)
    direct=Focused.__new__(Focused)
    direct.old,direct.aim,model=models
    direct.old.buffer.clear()
    direct.aim.history.clear()
    direct.aim.log=[]
    direct.log=[]
    direct.mode='veto'
    direct.local=None
    policy=SimpleNamespace(wrist=Recenter(direct,model)if s['adjust']else direct)
    wrapper=install(policy)
    errors=[]
    decision=None
    try:
        for j in range(first-2,last+1):
            ob={k:z[name][j].copy()for k,name in zip(('joint_pos','eef_pos','eef_quat','gripper_pos','actions'),('q','p','r','g','prev'))}
            for k,c in zip(CAMS,caps):
                ok,bgr=c.read()
                assert ok
                ob[k]=bgr[:,:,::-1].copy()
                for _ in range(3):c.grab()
            if not perm[j]:
                wrapper.observe(ob)
                continue
            result=wrapper.predict(ob)
            if wrapper.lateral.events:
                proposal=wrapper.lateral.events[0]
                original=result.copy()
                original[:4,7:9]-=np.array([.5,.75,1.,1.])[:,None]*proposal['delta']
                diagnostic(ob,original,bool(direct.log[-1][4]),direct.log[-1][1])
                decision=dict(t=4*j,**proposal)
                assert close is None or 4*j<close
                assert min(result[:4,15])>0 and max(abs(result[:4,16:]).ravel())<.01
                break
            errors.append(float(np.linalg.norm(tr['cmd'][j*4,7:10]-result[0,7:10])*1000))
    finally:
        for c in caps:c.release()
    result=dict(path=str(p),scene=s['scene'],permission=s['permission'],first_close=close,carry=s['carry'],
                median_error_mm=float(np.median(errors))if errors else None,first_proposal=decision)
    print(str(p),close,s['carry'],None if not decision else (decision['t'],np.round(decision['error'],3)),flush=True)
    return result


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    models=MultiPickup(False,device='cpu'),Aimed(3,device='cpu'),Proposal()
    base,additional=cases()
    by={}
    for group,items in [('new',additional),('archived',list(reversed(base)))]:
        by[group]=[]
        for p in items:
            by[group].append(check(p,models))
            (D/'center-check.json').write_text(json.dumps(by,indent=2)+'\n')

if __name__=='__main__':main()
