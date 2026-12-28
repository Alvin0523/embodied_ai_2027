"""Supplementary CPU-only camera check for 95924/2 after action validation.
Uses hand boxes only as a post-run diagnostic. No force or exact angle claims.
"""
from generalist_audit_hinge import (BASE,D,read,write,track,npz,torch,np,Rotation)
from generalist_audit_reach import proximity
from pathlib import Path
def trial(row):
    f=Path(row['approach']['path']);i=f.name
    assert row['status']=='Verified'and row['accepted']==1200
    z=npz(f,'robot');cmd=npz(f,'trace')['cmd'];t=z['tick']
    assert cmd[:,14:16].min()>0
    path=D/f'hinge-95924-{i}.npz'
    if not path.exists():track(f,z)
    p=np.load(path)
    assert np.array_equal(t,p['t'])
    # Independent visual checks of head frames. Reject front-edge aliases on the fixed
    # chamber rim. Censor side 0 once the moving rim leaves the image. No pad priors.
    a,b,c=p['profiles'].transpose(1,0,2)
    robust=a+.60*(b+c)
    best=np.argmax(robust[:,20:],axis=1)+20
    front=np.argmax(a[:,20:],axis=1)+20
    t0,t1=(256,640)if i=='0'else(240,1196)
    good=(t>=t0)&(t<=t1)&(abs(front-best)<=6)
    angle=best*.5
    X=Rotation.from_euler('x',np.deg2rad(angle[:,None])).as_matrix()
    c=np.einsum('tij,thfj->thfi',X,p['c'])
    bars,shell,surface,pillars=proximity(c,X[:,None,None]@p['U'],p['h'])
    surface=surface.min(2)
    bar=bars.min((2,3))
    support=[]
    for j in np.flatnonzero(good):
        if t[j]not in (240,256,272,292,320,332,400,444,480,560,600,640,700,800,920,1000,1140,1196):continue
        support.append(dict(t=int(t[j]),angle=float(angle[j]),front_peak=float(front[j]*.5),frame_gap_mm=np.round(surface[j]*1000,1).tolist(),
                         bar_gap_mm=np.round(bar[j]*1000,1).tolist()))
    g=z['g']
    contacts=[]
    for h in [0,1]:
        u=t[g[:,h]>.2]
        contacts.append(dict(min_gripper_command=float(cmd[:,14+h].min()),peak_angle=float(g[:,h].max()),
                             passive_over_point2=[[int(q[0]),int(q[-1])]for q in np.split(u,np.flatnonzero(np.diff(u)>4)+1)if len(q)]))
    result=dict(scene=row['scene'],source=str(f),events=row['events'],contact=contacts,
        peak_wrist_error_mm=row['tracking']['summary']['peak_mm'],
        command_minus_measured_final_mm=[h['at']['1200']['end_minus_measured_mm']for h in row['tracking']['hands']],
        first_sustained_250mm=[h['first_sustained_250mm']for h in row['tracking']['hands']],
        prelift=row['approach']['nearest'],distal_min_outside_disc_handle_inside_disc_handle_mm=np.round(p['gap'].min((0,1,2))*1000,1).tolist(),
        camera_samples=support,verified_camera_interval=[t0,t1],accepted_peaks=int(good.sum()))
    return result
def main():
    torch.set_num_threads(1)
    rows=[r for r in read(D/'continuation-inventory.json')['rows']if r['job']=='95924'and r['index'].startswith('2/')]
    assert len(rows)==2
    trials=[trial(r)for r in rows]
    write('uniform-95924.json',dict(method='Separately scored stable openings on two repeated development starts. Distal pad-to-static nominal boxes and visual projections only. Assessing nonzero moving-rim angles jointly with side edges after lift and before edge leaves view avoids the stationary rim alias in raw hinge estimates. One degree maps to approximately 12mm at rim. Never infer forces or lasting support from these estimates.',trials=trials))
    for r in trials:
        print(r['scene'],r['first_sustained_250mm'],r['command_minus_measured_final_mm'])
        for v in r['camera_samples']:print(v['t'],v['angle'],v['frame_gap_mm'],v['bar_gap_mm'])
if __name__=='__main__':main()
