"""Offline distal pad and handle geometry. Never an action path."""
import sys
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
from generalist_audit import D,read,write
from generalist_audit_v2 import npz
from generalist_codec_open import OUT,GEO,HINGE,HANDLE,fingers
from generalist_codec_open_clear import distances
from generalist_audit_camera import model_rows
SIGN=np.array([1.,-1.,-1.])
def pose(q,w,R):
    c,U,size=fingers(q,w,R*SIGN)
    return c-HINGE,U,size
def proximity(c,U,size):
    bars=distances(c,U,size,[GEO['lid'][i]for i in ('22','17')])
    fixed=distances(c,U,size,[GEO['fixed'][str(i)]for i in (11,19,20,36)])
    frame=distances(c,U,size,[GEO['lid'][str(i)]for i in (9,1,13,14)])
    supports=distances(c,U,size,[GEO['lid'][str(i)]for i in (21,23,24,25,16,18,19,20)])
    return bars,fixed.min(-1),frame.min(-1),supports.min(-1)
def values(c,U,size,bar,side):
    # Left uses local right pad, right uses local left pad. These are independent
    # measured frequencies in the 216 opening labels, not runtime instructions.
    hand=int(side);pad=1-hand
    p=c[:,hand,pad];R=U[:,hand,pad];dx=p-HANDLE[hand]
    long=R[:,:,0]
    d=np.divide(-dx[:,1],long[:,1],out=np.full(len(dx),np.nan),where=abs(long[:,1])>.01)
    cy=dx+long*d[:,None]
    halfz=(np.abs(R[:,2,1:]-long[:,2,None]*R[:,1,1:]/np.maximum(abs(long[:,1,None]),.001)*np.sign(long[:,1,None]))*size[hand,pad,1:]).sum(1)
    gap=-.005-cy[:,2]-halfz
    metric=bar[:,hand,pad,hand]
    return metric,dx,cy,gap,d
def trial(row):
    z=npz(Path(row['folder']),'robot')
    t=z['tick'];e=row['events'].get('1a_lid_lifted_1cm')
    stop=min(800,int(round(50*e))) if e is not None else 500
    use=t<=stop
    t=t[use]
    r=Rotation.from_quat(z['r'][use].reshape(-1,4)).as_matrix().reshape(len(t),2,3,3)
    q=z['q'][use]
    c,U,size=pose(q,z['p'][use],r)
    bar,fixed,frame,support=proximity(c,U,size)
    def snap(a):return (np.asarray(a,dtype=float)*1000).round(1).tolist()
    results=[]
    for hand in (0,1):
        dist,delta,line,gap,d=values(c,U,size,bar,hand)
        idx=int(np.argmin(dist))
        mark=np.flatnonzero(dist<.005)
        def describe(i):
            return dict(t=int(t[i]),dist=snap(dist[i]),delta=snap(delta[i]),
                    centre_line=snap(line[i])if np.isfinite(d[i])else None,gap=snap(gap[i])if np.isfinite(d[i])else None,
                    along=snap(d[i])if np.isfinite(d[i])else None,half=snap(size[hand,1-hand,0]),
                    finger=float(q[i,65+4*hand]),forward=round(float(U[i,hand,1-hand,1,0]),3))
        j=np.where(dist<.005)[0]
        below=(dist<.005)&(line[:,2]<0)&(abs(d)<size[hand,1-hand,0]+.005)
        step=int(t[0])
        results.append(dict(closest=describe(idx),end=describe(-1),near=len(j),near_below=int(below.sum()),
            first_near=describe(j[0]) if len(j)else None,
            first_below=describe(np.flatnonzero(below)[0])if below.any()else None))
    def other(dist):
        v=dist.reshape(len(t),-1).min(1)
        i=np.flatnonzero(v<.003)
        return dict(first=int(t[i[0]])if len(i)else None,min=snap(v.min()))
    return dict(variant=row['variant'],scene=row['scene'],path=row['folder'],lift_s=e,
       hands=results,rail=other(frame),fixed=other(fixed),support=other(support))
def training():
    clear=read(OUT/'clearance.json')['rows']
    assert len(clear)==216
    out={}
    for h in range(2):
        selected=[x for x in clear if x['h']==h]
        assert all(x['f']==1-h and x['b']==h for x in selected)
        def perc(a):return np.percentile(np.array(a)*1000,[10,50,90],axis=0).round(2).tolist()
        out[str(h)]=dict(n=len(selected),gap=perc([x['gap'][7]for x in selected]),
          bar=perc([x['bar'][7]for x in selected]),
          delta=perc([x['delta']for x in selected]),depth=perc([x['bar_downfinger'][7]for x in selected]),
          open_at_event=sum(not any(x['closed_at_onset'])for x in selected),fixed_close=sum(x['frame_early']<.003 for x in selected))
    return out
def main():
    torch.set_num_threads(1)
    ref=training()
    rows=[]
    print('Expert geometry at 1 cm lift',ref,flush=True)
    for row in model_rows():
        if not ('-v5-' in row['folder'] or '-v6-' in row['folder'] or '-v7-' in row['folder']):continue
        v=trial(row)
        print(v['variant'],v['scene'],'minimum',[(x['closest']['t'],x['closest']['dist'],x['closest']['delta'],x['near_below'])for x in v['hands']],
              'end',[(x['end']['dist'],x['end']['delta'])for x in v['hands']],'fixed',v['fixed'],flush=True)
        rows.append(v)
    write('approach-contact.json',dict(reference=ref,rows=rows,note='Distance in mm to static authored handle boxes until first 1 cm lift or tick 500 for misses. Moving lid geometry in measured demonstrations. A small distance can indicate top or side contact. A plausible underside engagement additionally needs pad overlap in depth and below the bar. No force sensor is available.'))
if __name__=='__main__':main()
