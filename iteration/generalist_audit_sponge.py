"""Sponge carry diagnostics for assisted starts only. No control or credit path."""
import sys,itertools
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_audit import D,BASE,read,write
from generalist_audit_reach import pose,distances,GEO,HINGE
from generalist_audit_v2 import npz

HALF=np.array([.0500025,.0250025,.0150025])
CORNERS=np.array(list(itertools.product([-1.,1.],repeat=3)))*HALF
FACES=['x-','x+','y-','y+','floor']
def runs(active):
    return np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
def mm(x):return (np.asarray(x,dtype=float)*1.e3).round(2).tolist()
def angle(x):return np.rad2deg(x).round(2).tolist()
def by_face(x,y,z):
    return np.stack((x+.344,.344-x,y+.347,.347-y,z+.183),1)

def audit(name,idx):
    root=BASE/('night-generalist-'+name)
    job=(root/'job.id').read_text().strip()
    rec=next(r for r in read(D/('handoff-'+job+'.json'))['rows']if int(r['index'])==idx)
    assert rec['assisted'] and rec['decode_exact'] and rec['prefix_exact'] and rec['probe']=='carry'
    folder=root/job/str(idx)
    d=npz(folder,'physical')
    target=npz(root/'input'/f"{rec['episode']:03}-{rec['start']}",'audit')['part']
    obj=d['rigid_object/spongebody/root_pose']
    w=d['eef_pos'][:,1]
    R=Rotation.from_quat(d['eef_quat'][:,1])
    O=Rotation.from_quat(obj[:,3:])
    o=obj[:,:3]
    n=len(o)
    from_grip=R.inv().apply(o-w)
    delta=from_grip-from_grip[0]
    slip=np.linalg.norm(delta,axis=1)
    spin=R.inv()*O
    turn=(spin[0].inv()*spin).magnitude()
    c,U,h=pose(d['joint_pos'],d['eef_pos'],Rotation.from_quat(d['eef_quat'].reshape(-1,4)).as_matrix().reshape(n,2,3,3))
    inv=O.inv().as_matrix()
    tool=np.einsum('tij,thfj->thfi',inv,c+HINGE-o[:,None,None])
    sep=distances(tool,inv[:,None,None]@U,h,[[-HALF,HALF]])[:,1,:,0]
    boxes=GEO['fixed']
    rigid=distances((o-HINGE)[:,None,None],O.as_matrix()[:,None,None],HALF[None,None],list(boxes.values()))[:,0,0]
    jaw=d['gripper_pos'][:,1]
    cmd=np.r_[True,d['issued'][:,15]<0]
    support=cmd&(jaw>.5)&(jaw<1.67)&(sep.max(1)<=.006)
    face_dist=by_face(*(o-target).T)
    contact=(d['pair_contact']>0)&(face_dist.min(1)>=-.01)&(face_dist.min(1)<=.08)&(face_dist[:,4]<=.30)
    contact[0]=False
    rows=[]
    vertices=o[:,None]+CORNERS@O.as_matrix().transpose(0,2,1)
    def describe(a,b,f):
        ix=slice(a,b)
        axis=f//2
        T=np.delete(o[ix],axis,axis=1)
        path=np.linalg.norm(np.diff(T,axis=0),axis=1).sum()
        disp=T[-1]-T[0]
        net=np.linalg.norm(disp)
        # Conservative displacement bound in the net stroke direction. Motion
        # of any material point in the sponge box is a convex combination of
        # its eight corner motions. Bound per-tick signed displacement from
        # below by the least corner projection, summing only positive bounds.
        projected=np.diff(np.delete(vertices[ix],axis,axis=2),axis=0)@(disp/max(net,1.e-10))
        minimum=projected.min(1).clip(min=0).sum() if len(projected)else 0
        k=rigid[ix].argmin(1)
        shapes={str(list(boxes)[j]):int((k==j).sum())for j in np.unique(k)}
        return dict(start=int(a),end=int(b-1),n=int(b-a),elapsed=float((b-a)*.02),
            path_mm=mm(path),net_mm=mm(net),planar_motion_mm=mm(disp),
            projected_lower_bound_mm=mm(minimum),normal_change_mm=mm(o[b-1,axis]-o[a,axis]),
            local_max_mm=mm(slip[ix].max()),local_end_mm=mm(slip[b-1]),
            rotation_max_deg=angle(turn[ix].max()),rotation_end_deg=angle(turn[b-1]),
            gap_upper_mm=mm(sep[ix].max(0)),nearest_fixed_shapes=shapes,
            maximum_nearest_gap_mm=mm(rigid[ix].min(1).max()),min_other_face_mm=mm(np.sort(face_dist[ix],axis=1)[:,1].min()),
            supported_ticks=int(support[ix].sum()))
    for f,label in enumerate(FACES):
        selected=contact&(face_dist.argmin(1)==f)
        for a,b in runs(selected):
            r=describe(a,b,f)
            r['face']=label
            for title,ok in [('paired_pads',support),('initial_slip_15mm',support&(slip<=.015))]:
                it=runs(ok[a:b])
                r[title]=None if not len(it) else describe(*(it[np.argmax(it[:,1]-it[:,0])]+a),f)
            rows.append(r)
    out=dict(job=job,index=idx,assisted=True,episode=rec['episode'],variant=rec['variant'],
      contact_segments=rows,steps=n-1,both_pads_end_mm=mm(sep[-1]),final_local_shift_mm=mm(delta[-1]),
      final_angle_deg=angle(turn[-1]),final_jaw_rad=float(jaw[-1]),end_supported=bool(support[-1]),
      first_pad_failure=next((int(i)for i in np.flatnonzero(~support)),None),
      first_drift_15mm=next((int(i)for i in np.flatnonzero(slip>.015)),None),
      limitations='Restored isolated physical probe only. Contact channel is sponge against chamber. Face via nearest centre distance. Additional check via nearest authored fixed box. No force sensor. Support is commanded closure, loaded-looking jaw, and both distal pad boxes within 6 mm SAT of sponge. Displacement is between successive measured states, not a friction measurement. Tangential travel overestimates cleaning when the pad rotates, rolls or sticks. Lower bound uses minimum projection over all eight material corners at each time step. No credit claimed.')
    out['supported_runs']=[[int(i),int(j-1)]for i,j in runs(support)]
    out['open_commands']=int((~cmd).sum())
    out['end_separation_mm']=mm(np.linalg.norm(from_grip[-1]))
    out['max_sep_mm']=mm(np.linalg.norm(from_grip,axis=1).max())
    out['first_departure_50mm']=next((int(i)for i in np.flatnonzero(slip>.05)),None)
    out['first_unsupported_25']=next((int(i)for i,j in runs(~support) if j-i>=25),None)
    out['uninterrupted_faces_25']=sorted({r['face']for r in rows if r['n']>=25})
    out['supported_faces_25']=sorted({r['face']for r in rows if r['paired_pads'] and r['paired_pads']['n']>=25})
    if name=='handoff-v6-2000':
        ref=read(D/'handoff-95744.json')['rows'][0]
        for key in ('episode','start','checkpoint','first_prior_sha','initial_context_sha'):assert ref[key]==rec[key]
        other=BASE/'night-generalist-handoff-v6-forecast/95744/0'
        refphys=npz(other,'physical')
        same=(refphys['issued']==d['issued'][:360]).all(1)
        ov=np.linalg.norm(o[:361]-refphys['rigid_object/spongebody/root_pose'][:,:3],axis=1)
        out['compared_to_short']=dict(identical_first_rgb={k:v['first']==ref['images'][k]['first']for k,v in rec['images'].items()},
              first_command_difference=next((int(i)for i in np.flatnonzero(~same)),None),
              sponge_deviation_at_ticks_0_60_120_180_240_300_360_mm=mm(ov[::60]),
              first_sponge_divergence_10mm=next((int(i)for i in np.flatnonzero(ov>.01)),None))
        print(out['compared_to_short'])
    print('Faces',out['uninterrupted_faces_25'],out['supported_faces_25'],'first drift 50mm',out['first_departure_50mm'],'first loss',out['first_unsupported_25'],'open',out['open_commands'])
    print(job,idx,'last pads',out['both_pads_end_mm'],'end supported',out['end_supported'],'first failure',out['first_pad_failure'])
    for r in rows:
        if r['n']>=15:print({k:v for k,v in r.items()if k!='paired_pads' and k!='initial_slip_15mm'})
    write('sponge-contact-'+job+'-'+str(idx)+'.json',out)
if __name__=='__main__':
    for val in sys.argv[1:]or ['handoff-v6-forecast/0']:
        name,i=val.rsplit('/',1);audit(name,int(i))

