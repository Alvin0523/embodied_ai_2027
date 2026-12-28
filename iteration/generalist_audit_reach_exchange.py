"""Counterfactual reach decomposition for two existing paired initial-state-only probes.
Uses recorded poses and q only, no corrections, simulator calls or reaction-force claims.
"""
from generalist_audit_reach_source import *
BARS=[GEO['lid'][k]for k in ('22','17')]
OTHER=[GEO['lid'][str(i)]for i in (21,23,24,25,16,18,19,20,9,1,13,14)]
OTHER+=[GEO['fixed'][str(i)]for i in (11,19,20,36)]
X=np.arange(N)
def vals(v):return np.round(v,1).tolist()
def signed_heading(r):return np.rad2deg(np.arctan2(r[...,1,0],r[...,0,0]))
def yawdelta(x,y):return (signed_heading(x)-signed_heading(y)+180)%360-180
def measurements(base,arm,br,ar,k,reference):
    c,u,h,w=compose(base,arm,br,ar)
    a,f,b=k['hand'],k['pad'],k['bar']
    t=k['contact'];bar=HANDLE[b]
    pad=c[:,a,f];rot=u[:,a,f];wrist=w[:,a]
    p=(pad-bar)*1e3
    gap=distances(c,u,h,BARS)*1e3
    active=gap[:,a,f,b]
    walls=distances(c,u,h,OTHER).min(-1)*1e3
    direction=rot[:,:,0]
    center=pad-bar
    # Axial pad centerline, signed axial distance to the center plane of the bar.
    axis=np.where(abs(direction[:,1])>.01,direction[:,1],1.)
    axial=-center[:,1]/axis
    line=center+direction*axial[:,None]
    sz=rot[:,2,1:]-direction[:,2:3]/axis[:,None]*rot[:,1,1:]
    top=line[:,2]+np.sum(abs(sz)*h[a,f,1:],1)
    end=np.inf*np.ones(N)
    facing=direction[:,1]>.01
    end[facing]=(abs(axial[facing])-h[a,f,0])*1e3
    vertical=(-.005-top)*1e3
    refc,refu,refw=reference
    orient=Rotation.from_matrix(rot@refu.T).magnitude()
    tip=pad+direction*h[a,f,0]
    wrist_error=(wrist-refw)*1e3
    # Corroborate angular and translation disagreement by corner displacement,
    # referenced to the actual demonstrated support pose at last closed tick.
    corners=np.array(np.meshgrid(*[[-s,s]for s in h[a,f]])).reshape(3,-1)
    rel=(rot-refu)@corners+(pad-refc)[...,None]
    corner_error=(np.linalg.norm(rel,axis=1)**2).mean(1)**.5*1000
    def snap(i):
        if i is None:return None
        i=int(i)
        return dict(t=i,body_t=int(br[i]),limb_t=int(ar[i]),
           pad_from_bar=vals(p[i]),pad_from_expert=vals(1000*(pad[i]-refc)),
           wrist_from_bar=vals(1000*(wrist[i]-bar)),wrist_from_expert=vals(wrist_error[i]),
           tip_from_bar=vals(1000*(tip[i]-bar)),sat=round(float(active[i]),2),
           other_hardware_pad_sat=round(float(walls[i,a,f]),2),other_hardware_all_fingers_sat=round(float(walls[i].min()),2),
           pad_rotation_from_reference_deg=round(float(np.rad2deg(orient[i])),1),corner_rms=round(float(corner_error[i]),2),
           pad_y_direction=round(float(direction[i,1]),3),heading_deg=round(float(signed_heading(base['rb'][br[i]])),2),
           upward_recent_mm_s=round(float((pad[i,2]-pad[max(0,i-4),2])*50000/max(1,min(i,4))),1),
           bar_centerline_overhang=round(float(end[i]),2) if facing[i]else None,
           top_gap_at_center_plane=round(float(vertical[i]),2)if end[i]<=0 else None)
    def best(metric,mask):
        ix=np.flatnonzero(mask)
        return snap(ix[np.argmin(metric[ix])])if len(ix)else None
    # Conservative separation checks. SAT overlap by itself does not show support.
    near=(active<=3)&(active>=-4)
    beneath=(p[:,2]<0)&(direction[:,1]>.5)&(walls.min((1,2))>=-4)
    crossing=(end<=0)&(abs(line[:,0])<=.065)&(abs(vertical)<=5)
    sustained=np.convolve((near&beneath&crossing).astype(int),np.ones(3,int),mode='valid')
    lenient=near&beneath
    anyix=np.unravel_index(np.argmin(gap),(N,2,2,2))
    window=abs(X-t)<=100
    return dict(first=snap(k['first']),contact=snap(t),best_pre=best(active,X<=t),
            nearest_time_shifted=best(active,window),nearest_any=best(active,X>=0),
            closest_pad_pose_near=best(corner_error,window),closest_pad_pose_any=best(corner_error,X>=0),
            best_below=best(abs(active),beneath),near_below=int(lenient.sum()),near_below_in_window=int((lenient&window).sum()),
            underneath_axial=int((lenient&crossing).sum()),axial_runs3=int((sustained>=3).sum()),
            witness=best(corner_error,lenient),axial_witness=best(corner_error,lenient&crossing),
            any_bar_any_finger=dict(t_h_pad_bar=list(map(int,anyix)),gap=round(float(gap[anyix]),2)))
def split(ref,real,r,tick):
    a=r['hand'];f=r['pad'];t=r['contact']
    c0,u0,h0,w0=compose(ref,ref)
    p0=c0[t,a,f]
    p1,u1,h1,w1=compose(real,real)
    d=real['b'][tick]-ref['b'][t]
    rotation=(real['rb'][tick]-ref['rb'][t])@ref['c'][t,a,f]
    local=real['rb'][tick]@(real['c'][tick,a,f]-ref['c'][t,a,f])
    total=p1[tick,a,f]-p0
    assert np.max(abs(total-local-rotation-d))<1e-6
    return dict(t=int(tick),translation=vals(d*1000),rotation=vals(rotation*1000),local_limb=vals(local*1000),total=vals(total*1000),
       heading_error=round(float(yawdelta(real['rb'][tick],ref['rb'][t])),2),root_xyz=vals(real['b'][tick]*1000),
       reference_xyz=vals(ref['b'][t]*1000),pad_local_delta=vals(1000*(real['c'][tick,a,f]-ref['c'][t,a,f])),
       wrist_local_delta=vals(1000*(real['w'][tick,a]-ref['w'][t,a])))
def reference(d,r):
    c,u,h,w=compose(d,d);t=r['contact'];a=r['hand'];f=r['pad']
    return c[t,a,f],u[t,a,f],w[t,a]
def main():
    torch.set_num_threads(1)
    demos={e:trace(e)for e in [67,541]}
    keys={e:ref(d) for e,d in demos.items()}
    records={};restrictions=[]
    for e,d in demos.items():
        r=keys[e];t=r['contact']
        assert (r['hand'],r['pad'],r['bar'])==(1,0,1)
        assert (abs(d['lid'][:t+1])<.0001).all()
        r['fk_mm']=d['fk_mm']
        br=np.minimum(X,t)
        r['control']=measurements(d,d,br,br,r,reference(d,r))
        print('expert',e,r['first'],r['contact'],r['control']['contact'])
    for job,path in [('96110',INITIAL),('96140',ROOT)]:
        proof=read(D/f'fromzero-{job}.json')['rows']
        for ix,e in enumerate((67,541)):
            assert proof[ix]['verified'] and proof[ix]['episode']==e
            live=trace(e,path/job/str(ix))
            assert abs(live['lid']).max()<1e-4
            for expert,refd in demos.items():
                r=keys[expert];t=r['contact'];first=r['first']
                key=f'{job}-{e}-vs-{expert}'
                m=reference(refd,r)
                frozen=np.full(N,t)
                stop=np.minimum(X,t)
                variants={}
                for name,body,arms,br,ar in [('live',live,live,X,X),('expert_root',refd,live,stop,X),('expert_limbs',live,refd,X,stop),
                        ('contact_root_timing_free',refd,live,frozen,X),('contact_limbs_timing_free',live,refd,X,frozen)]:
                    variants[name]=measurements(body,arms,br,ar,r,m)
                v=variants['live']
                best=v['closest_pad_pose_any']['t']
                records[key]=dict(expert=expert,episode=e,matched=e==expert,job=job,live_fk_mm=live['fk_mm'],
                    contact_decomposition=split(refd,live,r,t),best_decomposition=split(refd,live,r,best),tests=variants)
                if e!=expert:continue
                print('paired',key,records[key]['contact_decomposition'])
                for name,x in variants.items():
                    p=x['contact'];near=x['nearest_time_shifted'];anywhere=x['nearest_any'];u=x['witness']
                    print(name,p['pad_from_bar'],p['sat'],(near['t'],near['sat']),(anywhere['t'],anywhere['sat']),
                      'support',x['near_below'],x['underneath_axial'],(u['t'],u['sat'])if u else None)
    info=dict(coordinates='Millimetres world XYZ = right, forward into chamber, up, relative to closed bar center unless indicated. Robot-local XYZ = forward, left, up. Heading degrees CCW from world +X. SAT positive means gap on a separating axis and is not Euclidean distance. Negative means proxy overlap.',
       method='At 50 Hz, first is the first <=3 mm separation. Contact is the last expert tick before sustained 0.0001 rad rise, onset first 0.0143 rad. All observed joints; both arms and trunk move together with measured configuration. Full SE3 root and local limbs exchanged. Expert roots or limbs stop at last closed tick. Free-time variants use fixed last closed root or limb. Compare +/-100 ticks and full 1200 ticks. Cross-reference other demo to check changed route, excluded from primary matched pairs.',
       assumptions='A hypothetical static closed lid throughout. Exterior authored collision boxes and one distal pad per finger only. A lenient near-below witness needs SAT -4..3mm, pad centroid below handle, finger axis forward projection >0.5, no other plate, support or rail proxy deeper than 4mm across all distal pads. Axial witness also requires pad centerline intersects bar midplane within projected length and width with top within 5 mm of underside. Geometric screens are descriptive and unvalidated. No solver restart, torque, force, trajectory or credit. Recombined postures may be unreachable or violate dynamics and contact. Counterfactual roots cannot predict a policy response.',
       official=False,expert={str(k):v for k,v in keys.items()},trials=records)
    write('reach-counterfactual.json',info)
if __name__=='__main__':main()
