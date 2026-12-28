"""Quantify the projected wrist target uncertainty for a training-only auxiliary loss.

This is a geometric proxy, not object truth, a visibility or contact label.
Neither targets nor calibration are required by the action policy at serving.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from geometry import mat,defaults,fk
from generalist_codec_tracks import odometry, transform, quant
from generalist_codec_audit import train_rows, load, save

def head(q):
    de,chain=json.loads(Path('out/finish/head.json').read_text())
    assert defaults==de
    x=q.double()+q.double().new_tensor(de)
    T=torch.eye(4,dtype=x.dtype).repeat(len(x),1,1)
    for idx,a,(i,j,k),b in chain:
        K=x.new_tensor([[0,-k,j],[k,0,-i],[-j,i,0]])
        angle=x[:,idx,None,None]
        R=torch.eye(4,dtype=x.dtype).repeat(len(x),1,1)
        R[:,:3,:3]+=angle.sin()*K+(1-angle.cos())*(K@K)
        T=T@x.new_tensor(a)@R@x.new_tensor(b)
    optical=torch.eye(4,dtype=x.dtype)
    optical[:3,3]=x.new_tensor([.082781626,-.053015078,.031427263])
    optical[:3,:3]=mat(x.new_tensor([-.094725615,.702703943,.094480690,.698790116]))
    return T@optical

def project(camera,points):
    local=(camera[:,None,None,:3,:3].transpose(-1,-2)@
           (points-camera[:,None,None,:3,3])[...,None]).squeeze(-1)
    center=local.new_tensor([320.,240.])
    calibrated=local.new_tensor([343.12156681644376,226.75427303925488])
    focal=198.96716907989332
    xy=local[...,:2]/local[...,2:].clamp_min(.1)*focal
    a=xy+center
    b=xy+calibrated
    size=a.new_tensor([640.,480.])
    valid=(local[...,2]>.1)&((a>=0)&(a<size)&(b>=0)&(b<size)).all(-1)
    # Halfway between principal-point models. Raw 640x480 is scaled to 224
    # wide and letterboxed with 28 pixels on top and bottom before the VLM.
    tokens=(a+b)*.5/80.+a.new_tensor([0.,1.])
    return tokens,valid

def tracks(q,a,t,horizons=(4,8,16)):
    """Return [B, L, 2, 2] subtoken centers and [B,L,2] masks for supervision only."""
    future=t[:,None]+t.new_tensor(horizons)
    valid=future<len(q)
    idx=future.clamp_max(len(q)-1)
    u,j=idx.unique(return_inverse=True)
    wrist=fk(q[u])[:,0,:,:3,3].double()[j]
    target=transform(wrist,t[:,None],idx,*odometry(a))
    xy,in_frame=project(head(q[t]),target)
    return xy.float(),in_frame&valid[...,None]
def main():
    torch.set_num_threads(1)
    r=next(r for r in train_rows() if int(r['episode'])==1)
    _,ac,raw,_=load(r)
    q=torch.from_numpy(raw);a=torch.from_numpy(ac)
    c=head(q)
    from tray_geometry import camera
    expected=np.stack([camera(np.asarray(x)) for x in q[::100]])
    assert np.abs(expected-c[::100].numpy()).max()<1.e-6
    t=torch.arange(len(a)-16)
    xy,ok=tracks(q,a,t)
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File('pilot/original1/galbot_success.hdf5','r') as f:
        root=torch.tensor(f['data/demo_0/states/articulation/robot/root_pose'][7:7+len(a)],dtype=torch.float64)
    future=t[:,None]+torch.tensor([4,8,16])
    wrist=fk(q)[:,0,:,:3,3].double()[future]
    truth=transform(wrist,t[:,None],future,mat(root[:,3:]),root[:,:3])
    gold,valid=project(c[t],truth)
    valid=valid&ok
    error=(gold-xy).norm(dim=-1)
    stats={}
    for j,k in enumerate((4,8,16)):
        stats[k]=dict(samples=len(t)*2,in_frame_both_hypotheses=float(valid[:,j].float().mean()),
                      conditional_token_error=quant(error[:,j][valid[:,j]]),
                      conditional_pixel_error=quant(80*error[:,j][valid[:,j]]))
    save('view.json',dict(episode=1,rows=len(a),tokens=8,stats=stats,
         hypothesis_distance_tokens=float(np.hypot(23.1215668,-13.245727)/80),
         note='Visibility proxy only. Projection of the same FK point using the measured versus command-estimated base. No raw image landmark or object labels.'))
    print(stats)
if __name__=='__main__':main()
