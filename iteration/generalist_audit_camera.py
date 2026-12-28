"""Offline head-camera pose agreement. No simulator object state or policy hooks."""
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
from geometry import fk
from scipy.spatial.transform import Rotation
from generalist_render_alignment import camera,predicted
from generalist_audit import BASE,D,read,write,require,digest
from generalist_audit_draws import CACHE,unpack
from generalist_audit_v2 import npz
from ground_data import load
from generalist_audit_resetcases import PLAN_FILE

FIXED=np.array([0,80,120,160,200,240,280,320,360,400,440,480,520,560,600,652,700,748,820])
RELATIVE=np.array([-80,-40,-20,0,20,40,80])
PIX=np.array([320.,240.])
def geom(q):
    pose=fk(torch.from_numpy(q))[:,0].numpy().astype(float)
    head=np.stack([camera(x)for x in q])
    w=(pose[...,:3,3]-head[:,None,:3,3])@head[:,:3,:3]
    R=head[:,None,:3,:3].transpose(0,1,3,2)@pose[...,:3,:3]
    vis=w[...,2]>.05
    uv=w[...,:2]/np.where(vis,w[...,2],np.nan)[...,None]*198.967169+PIX
    if vis[0,0]:
        expected=predicted(q[0],np.array([0.,0.,0.,0.,0.,0.,1.]),pose[0,0,:3,3])
        assert np.linalg.norm(expected-uv[0,0])<1.e-5
    return w,uv,R

def sample(q,tick,close):
    targets=np.r_[FIXED,close+RELATIVE]
    j=np.abs(tick[:,None]-targets[None]).argmin(0)
    dt=tick[j]-targets
    pos,uv,rot=geom(q[j])
    use=(abs(dt)<=2)
    if close<0:use[len(FIXED):]=False
    pos[~use]=np.nan;uv[~use]=np.nan;rot[~use]=np.nan
    return pos,uv,rot

def references():
    path=D/'camera-reference.npz'
    if not path.is_file():
        labels=[];samples=[]
        manifest=read(CACHE/'manifest.json')
        for r in manifest:
            if r['split'] not in ('train','dev'):continue
            i=int(r['episode'])
            original=unpack(CACHE/f'{i:03}.pt')
            if original['context'][0,18:95].any():continue
            root,a,q=load(i)
            assert not q[0].any() and digest(a)==r['action_hash']
            close=int(np.flatnonzero(a[:,15]<0)[0])
            labels.append([i,int(r['split']=='dev'),close])
            samples.append(sample(q,np.arange(len(q)),close))
        w,u,R=[np.stack(a) for a in zip(*samples)]
        np.savez(path,labels=np.array(labels),w=w,u=u,R=R)
    with np.load(path)as z:
        labels,w,u,R=[z[k] for k in ('labels','w','u','R')]
    assert (len(labels),labels[:,1].sum())==(135,4)
    train=labels[:,1]==0
    assert np.isfinite(w[train]).all()
    wp=np.median(w[train],axis=0)
    up=np.nanmedian(u[train],axis=0)
    basis=np.empty_like(R[0])
    for i,j in np.ndindex(*basis.shape[:2]):
        basis[i,j]=Rotation.from_matrix(R[train,i,j]).mean().as_matrix()
    return labels,(w,u,R),(wp,up,basis)

def rounded(x):
    return [None if not np.isfinite(v) else round(float(v),2) for v in np.ravel(x)]
def metrics(data,ref):
    p,u,R=data
    p0,u0,R0=ref
    d=(p-p0)*1000
    z=(u-u0)
    gap=(p[:,1]-p[:,0]-p0[:,1]+p0[:,0])*1000
    e=np.linalg.norm(d,axis=-1)
    px=np.linalg.norm(z,axis=-1)
    angle=np.rad2deg(np.arccos(np.clip(((R*R0).sum((-2,-1))-1)/2,-1,1)))
    inside=(u[...,0]>=0)&(u[...,0]<640)&(u[...,1]>=0)&(u[...,1]<480)
    slices=dict(approach=np.flatnonzero((FIXED>=120)&(FIXED<=240)),
         opening=np.flatnonzero((FIXED>=280)&(FIXED<=480)),
         pickup=np.flatnonzero((FIXED>=560)&(FIXED<=748)),
         grip=len(FIXED)+np.flatnonzero(abs(RELATIVE)<=20))
    result={}
    for k,ii in slices.items():
        if not np.isfinite(e[ii]).all():continue
        result[k]=dict(mm=rounded(np.median(e[ii],axis=0)),pix=rounded(np.median(px[ii],axis=0)),
            deg=rounded(np.median(angle[ii],axis=0)),bias_mm=rounded(np.median(d[ii],axis=0)),
            bias_px=rounded(np.median(z[ii],axis=0)),
            bimanual_mm=round(float(np.median(np.linalg.norm(gap[ii],axis=1))),2),
            inside=inside[ii].sum(0).tolist(),samples=len(ii))
    return result

def reference_summary(samples,idx):
    out={}
    for phase in ('approach','opening','pickup','grip'):
        selected=[samples[i][phase] for i in np.flatnonzero(idx)if phase in samples[i]]
        out[phase]={k:np.nanpercentile(np.array([r[k]for r in selected],float),[50,90],axis=0).round(2).tolist()
                   for k in ('mm','pix','deg','bimanual_mm')}
    return out

def model_rows():
    confirmation=set(read(PLAN_FILE)['confirmation'])
    for p in sorted(D.glob('night-generalist-*.json')):
        if p.name.startswith('night-generalist-ref-'):continue
        for row in read(p)['rows']:
            if row['scene'] in confirmation:continue
            assert row['source_reviewed'] and row['rate']==50
            yield row

def main():
    torch.set_num_threads(1)
    labels,human,ref=references()
    all_data=[metrics(values,ref) for values in zip(*human)]
    info=dict(train=reference_summary(all_data,labels[:,1]==0),dev=reference_summary(all_data,labels[:,1]==1))
    print('Matched samples',len(labels),'close p10 p50 p90',np.percentile(labels[labels[:,1]==0,2],[10,50,90]))
    print('train',info['train']['pickup'],'dev',info['dev']['pickup'])
    tasks=[]
    for row in model_rows():
        f=Path(row['folder']);z=npz(f,'robot')
        c=row['outcome']['first_close']
        observed=sample(z['q'],z['tick'],-1 if c is None else c)
        data=metrics(observed,ref)
        tasks.append(dict(scene=row['scene'],variant=row['variant'],folder=str(f),close=c,metrics=data))
        if row['scene'] in (7458,5213):print(row['variant'],row['scene'],[x['mm'] for x in data.values()])
    write('camera-wrists.json',dict(reference=info,rows=tasks,ticks=FIXED.tolist(),offsets=RELATIVE.tolist(),
        notes='Base-frame measured wrists transformed into head camera coordinates. An image projection can fall outside the field of view. Camera-frame error excludes object displacement and never supplies an actor input. Fixed-time windows are always scored. The grip-relative comparison requires an observed right close.'))
    def fmt(v):return '/'.join(str(round(k)) if k is not None else '—' for k in v)
    lines=['# Wrist positions in the head camera frame','',
      'All 131 train demonstrations and four development demonstrations here begin with the measured all-zero joint reset. The reference is median measured wrist position in the moving head camera frame for each matched time. The fixed windows use ticks 120–240, 280–480 and 560–748. The first-close window uses the actual first right command at ±20 ticks. A dash indicates no recorded close or insufficient surrounding data. A close alone does not demonstrate contact.','',
      'Numbers are median 3D distances to the reference in millimetres, left then right. The final column gives median wrist orientation error in degrees in the fixed pickup window. A difference from human timing also affects these comparisons.','',
      '| Source | Scene | Approach | Lid | Pickup | First close | Pickup orientation |',
      '| --- | --- | --- | --- | --- | --- | --- |']
    for key in ('train','dev'):
        d=info[key]
        for q,level in enumerate(('median','p90')):
            lines.append(' | '.join(['| '+key+' '+level,'—']+[fmt(d[k]['mm'][q])for k in ('approach','opening','pickup','grip')]+[fmt(d['pickup']['deg'][q])+' |']))
    for r in sorted(tasks,key=lambda r:(r['scene'],r['variant'])):
        d=r['metrics']
        lines.append(' | '.join(['| '+r['variant'],str(r['scene'])]+[fmt(d[k]['mm'])if k in d else '—' for k in ('approach','opening','pickup','grip')]+[fmt(d['pickup']['deg'])+' |']))
    lines+=['','[Detailed comparison](camera-wrists.json) includes signed camera-axis errors, inter-wrist geometry, projection distance, visibility and orientation. A moving camera can match a wrist pose even if the whole robot is displaced relative to the chamber.']
    (D/'camera-wrists.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
