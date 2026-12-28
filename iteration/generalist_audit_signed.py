"""Signed reference drift of executed 20D targets relative to measured wrists.
No command adjustment, score or policy call. Every case is a verified preview."""
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from generalist_audit import BASE,D,write,read
from generalist_audit_camera import model_rows
from generalist_audit_v4 import bases
from generalist_audit_v2 import npz
CUTS=(120,240,350,600,1200)
def rounded(x):return np.round(np.asarray(x,dtype=float),2).tolist()
def mm(x):return rounded(1.e3*np.asarray(x))
def onset(t,x,v,n=3):
    ids=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(np.asarray(x)>v,n).all(-1))
    return int(t[ids[0]])if len(ids)else None
def audit(z,cmd,n,origin,rot):
    t=z['tick'];p,r,u,v=bases(z['q'],z['prev'],t==0)
    p=p.reshape(-1,2,3);u=u.reshape(-1,2,3)
    xyz=cmd[:,:14].reshape(n,2,7)[:,:,:3].astype(float)
    assert t[0]==0 and t[-1]<n and np.all(np.diff(t)==4)
    assert np.max(abs(u[1:]-xyz[t[1:]-1]))<1.e-6
    goal=xyz[t]
    a=goal-p
    e=u-p
    d=goal-u
    assert np.max(abs(a-e-d))<1.e-9
    yaw=Rotation.from_matrix((r.swapaxes(-2,-1)@v).reshape(-1,3,3)).magnitude().reshape(-1,2)
    error=np.linalg.norm(e,axis=2)
    rise=abs(e[:,:,2])
    hands=[]
    for h in (0,1):
        def snap(j,cut):
            last=xyz[cut-1,h]
            ids=(t<=t[j])&(t>t[j]-40)
            last_query=np.minimum(n-1,t[ids]+3)
            increment=xyz[last_query,h]-u[ids,h]
            overrun=xyz[last_query,h]-p[ids,h]
            return dict(query=int(t[j]),prior_minus_measured_mm=mm(e[j,h]),command0_minus_prior_mm=mm(d[j,h]),
                command0_minus_measured_mm=mm(a[j,h]),end_minus_measured_mm=mm(last-p[j,h]),
                end_minus_prior_mm=mm(last-u[j,h]),end_mm=mm(last),measured_mm=mm(p[j,h]),
                prior_tracking_mm=mm(error[j,h]),end_tracking_mm=mm(np.linalg.norm(last-p[j,h])),
                prior_rotation_deg=rounded(np.rad2deg(yaw[j,h])),previous40_mean_chunk_change_mm=mm(increment.mean(0)),
                previous40_mean_chunk_overrun_mm=mm(overrun.mean(0)))
        cases={str(k):snap(np.flatnonzero(t<k)[-1],k) for k in CUTS if k<=n}
        pre=t<1200
        hands.append(dict(hand=h,first_sustained_100mm=onset(t,error[:,h],.1),
            first_sustained_250mm=onset(t,error[:,h],.25),first_sustained_500mm=onset(t,error[:,h],.5),
            first_sustained_z_100mm=onset(t,rise[:,h],.1),first_sustained_z_250mm=onset(t,rise[:,h],.25),
            first_sustained_rotation_45deg=onset(t,yaw[:,h],np.pi/4),
            peak_tracking_1200_mm=mm(error[pre,h].max()),peak_signed_z_1200_mm=mm(e[pre,h,2][rise[pre,h].argmax()]),
            tracking_median_1200_mm=mm(np.median(error[pre,h])),n_over_250=int((error[pre,h]>.25).sum()),
            peak_rotation_1200_deg=rounded(np.rad2deg(yaw[pre,h].max())),at=cases))
    return dict(hands=hands,query_count=len(t),anchor='prior'if origin else 'measured',rotation='prior'if rot else 'measured',
        summary=dict(peak_mm=mm(error[t<1200].max()),initial_240_peak_mm=mm(error[t<240].max()),
            first_sustained_100mm=onset(t,error.max(1),.1),first_sustained_250mm=onset(t,error.max(1),.25),
            first_sustained_500mm=onset(t,error.max(1),.5),first_sustained_1m=onset(t,error.max(1),1.)))
def tab(c):
    u=c['hands']
    def z(key):return '/'.join(str(round(x['at'][key]['end_minus_measured_mm'][2]))for x in u)
    return [z(str(k))for k in CUTS]
def main():
    torch.set_num_threads(1)
    rows=[]
    for r in model_rows():
        path=Path(r['folder']);key=r['ledger'].get('checkpoint',{})
        if 'prior_pos' not in key or r['steps']<1200 or r['prefix']!=4:continue
        if not any('-v%d-'%i in r['folder']for i in range(4,17)):continue
        z=npz(path,'robot');cmd=npz(path,'trace')['cmd']
        out=audit(z,cmd,r['steps'],key['prior_pos'],key['prior_rot'])
        rows.append(dict(variant=r['variant'],scene=r['scene'],job=path.parts[-3],folder=str(path),
               checkpoint=key['sha256'],jitter=key['prior_noise'],events=r['events'],**out))
    rows.sort(key=lambda r:(r['job'],r['scene']))
    method=('Relative to robot-base FK measured at the last causal query before each cutoff. Per-query prior is the immediately preceding normalized accepted action, replaced by measured FK only at reset. End residual uses last command strictly before cutoff, so up to 3 intervening control steps. Left/right signed z in mm. Sustained means 3 consecutive 4-tick queries with a 3D prior tracking error over the indicated threshold. A large lag is not an independent safety limit. Post-run measurements only.')
    lines=['# Signed wrist-target errors','',method,'',
       '| Job | Model | Scene | XYZ origin | 120 | 240 | 350 | 600 | 1200 | First >250 mm | Peak 3D mm |',
       '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        s=r['summary'];first=s['first_sustained_250mm']
        lines.append(f"| {r['job']} | {r['variant']} | {r['scene']} | {r['anchor']} | "+' | '.join(tab(r))+f" | {first if first is not None else '–'} | {s['peak_mm']:.0f} |")
    (D/'signed-tracking.md').write_text('\n'.join(lines)+'\n')
    write('signed-tracking.json',dict(rows=rows,method=method))
    print('\n'.join(lines[6:]))
if __name__=='__main__':main()

