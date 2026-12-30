"""Pre-wipe arm geometry using bilateral public sensors only."""
from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation as R
from g1_world_codec import observe
from tray_geometry import arms,default

D=Path('out/recheck')
FOLDERS=['hybrid/restore-a/97059/0','hybrid/regturn-0/97351/0','night-shift/94411/0','night-wipe/94267/0',
         'hybrid-diagnostics/turn-early-v2/97453/0','hybrid-diagnostics/roll-late-1/97491/0']


def arm(q,b):
    mat=b.copy()
    result={}
    for j,a,axis,c in arms[1]:
        rot=np.tile(np.eye(4),(len(q),1,1))
        rot[:,:3,:3]=R.from_rotvec((q[:,j]+default[j])[:,None]*np.array(axis)).as_matrix()
        mat=mat@a@rot@c
        if j in (51,56,60,64):
            result[j]=mat[:,:3,3].copy()
    return result


def rot(r):
    return R.from_quat(r).as_matrix()*[1.,-1.,-1.]


def readings(path):
    prefix='diagnostic_'if 'diagnostics'in str(path)else ''
    pf=path/(prefix+'robot.npz')
    if not pf.exists():return
    z=dict(np.load(pf))
    cmd=np.load(path/('diagnostic_commands.npz' if prefix else 'trace.npz'))['cmd']
    q,p,r,g=(z[k]for k in ('q','p','r','g'))
    n=min(len(q),len(cmd)//4)
    c=np.flatnonzero(np.diff(np.r_[False,cmd[:,15]<0].astype(int))==1)
    start=c[0]//4;close=c[1]//4
    q,p,r=q[:n],p[:n],r[:n]
    t=np.arange(n)*4
    last=cmd[np.maximum(0,t-1)]
    w=rot(r[:,1])
    _,b=observe(q,p,r)
    B=b[:,:3,:3]
    Bt=B.transpose(0,2,1)
    loc=b[:,:3,3]
    j=arm(q,b)
    assert np.max(np.linalg.norm(j[64]-p[:,1],axis=1))<.001
    wrist=p[:,1]
    tip=wrist-.21*w[:,:,0]
    sponge=wrist+w@np.array([-.27709,-.00447,.00468])
    origin=tip[start]
    column=tip-origin
    pr=R.from_quat(last[:,10:14]).as_matrix()
    attitude=Bt@w
    rel=pr.transpose(0,2,1)@attitude
    orientation=np.rad2deg(R.from_matrix(rel).magnitude())
    lag=(Bt@(wrist-loc)[...,None])[...,0]-last[:,7:10]
    local=(Bt@(tip-loc)[...,None])[...,0]
    el=j[56];sh=j[51]
    shoulder=np.linalg.norm(sh-wrist,axis=1)
    axis=np.rad2deg(np.arccos(np.clip(w[:,2,0],-1,1)))
    data=dict(t=t,root=loc,frame=B,tip=tip,local=local,wrist=wrist,elbow=el,shoulder=sh,
              sponge=sponge,orientation=orientation,lag=lag,relative=column,jaw=g[:n,1],inclination=axis,
              roll=w[:,2,1],axis=w[:,:,0],R=w,stretch=shoulder,q=q)
    return start,close,data


def report(folder):
    p=D/folder
    loaded=readings(p)
    if loaded is None:return
    a,b,d=loaded
    tip=d['tip']
    start=b+80
    stop=min(start+425,len(tip))
    ix=start+np.argmin(tip[start:stop,2])
    if 'diagnostics'in folder:
        events=json.loads((p/'diagnostic_control.json').read_text())['events']
    elif (p/'handoff.json').exists():
        events=json.loads((p/'handoff.json').read_text())['wiped']
    else:
        s=json.loads((p/'summary.json').read_text())
        events=[dict(tick=s[k],phase=k)for k in ('begin_descent','contact','wall_proxy')]
    print(folder,'anchor',tip[a].round(3),'base',d['root'][ix].round(3),'jaw',d['jaw'][ix].round(3))
    ev={e['tick']//4+(b if 'diagnostic' in folder else 0):e['phase']for e in events if e['tick'] is not None};ev[ix]='low'
    for i in sorted(ev):
        if i>=len(tip):continue
        print(i*4,ev[i],np.round(np.r_[d['local'][i],d['tip'][i],d['elbow'][i],d['stretch'][i],d['lag'][i,2]]*1000).astype(int),
        np.round([d['inclination'][i],d['orientation'][i],d['roll'][i],d['jaw'][i]],3))


if __name__=='__main__':
    for folder in FOLDERS:report(folder)
