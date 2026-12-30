"""Retrospective development-only metrics on 16-row GalBot command chunks."""
from collections import defaultdict
import csv
import json
import numpy as np

SIDES=("left","right")


def save(dest,name,rows):
    with (dest/(name+".csv")).open("x",newline="") as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def mean(a):
    return float(np.mean(a)) if len(a) else None


def norm(a):
    return np.linalg.norm(a,axis=-1)


def geo(u,v):
    u=u/norm(u)[...,None]
    v=v/norm(v)[...,None]
    chord=np.minimum(norm(u-v),norm(u+v))
    return np.degrees(4*np.arcsin(np.clip(chord*.5,0,1)))


def wrist(a):
    arms=a[...,:14].reshape(*a.shape[:-1],2,7)
    return arms[...,:3],arms[...,3:]


def body(a):
    w,x,y,z=np.moveaxis(a[...,16:],-1,0)
    return np.stack((w+x+y+z,-w+x+y-z,-w+x-y+z),axis=-1)*.25


def groups(rows, key):
    result=defaultdict(list)
    for i,r in enumerate(rows):
        result[r[key]].append(i)
    return result


def series(a,p,prior,valid):
    """Return [window] or [window, lead] metrics, never policy inputs."""
    a,p,prior=[x.astype(np.float64) for x in (a,p,prior)]
    assert p.shape==a.shape and p.shape[1:]==(16,20) and np.isfinite(p).all()
    xyz,q=wrist(a); out,rot=wrist(p); previous,_=wrist(prior)
    assert min(norm(q).min(),norm(rot).min())>1e-8
    pos=1000*norm(out-xyz)
    angle=geo(rot,q)
    tv,pv=body(a),body(p)
    velocity=norm(pv[...,:2]-tv[...,:2])*1000
    yaw=np.rad2deg(abs(pv[...,2]-tv[...,2]))
    speed=norm(tv[...,:2])
    metrics={}
    for h,side in enumerate(SIDES):
        moving=(np.abs(xyz[:,:,h]-previous[:,None,h])>.005)&valid[:,None,None]
        gt_dir=np.sign(xyz[:,:,h]-previous[:,None,h])
        pred_dir=np.sign(out[:,:,h]-previous[:,None,h])
        metrics.update({
            side+"_xyz_mm":pos[:,:,h],side+"_geodesic_deg":angle[:,:,h],
            side+"_wrong_displacement_sign":np.where(moving,gt_dir!=pred_dir,np.nan),
            side+"_grip_sign_error":(a[:,:,14+h]<0)!=(p[:,:,14+h]<0),
            side+"_target_closed":a[:,:,14+h]<0,side+"_pred_closed":p[:,:,14+h]<0,
            side+"_xyz_jitter_mm":1000*norm(np.diff(out[:,:,h],n=2,axis=1)),
            side+"_expert_xyz_jitter_mm":1000*norm(np.diff(xyz[:,:,h],n=2,axis=1)),
            side+"_turn_deg":geo(rot[:,1:,h],rot[:,:-1,h]),
            side+"_expert_turn_deg":geo(q[:,1:,h],q[:,:-1,h]),
            side+"_hold_mm":np.where(valid[:,None],1000*norm(xyz[:,:,h]-previous[:,None,h]),np.nan),
        })
    for j,key in enumerate(("vx","vy","wz")):
        metrics[key+"_sign_error"]=np.where(abs(tv[:,:,j])>.02,
            np.sign(pv[:,:,j])!=np.sign(tv[:,:,j]),np.nan)
    metrics.update(xy_mm_s=velocity,yaw_deg_s=yaw,
        motion_xy_mm_s=np.where(speed>.02,velocity,np.nan),
        stopped_xy_mm_s=np.where(speed<.005,norm(pv[...,:2])*1000,np.nan),
        xy_jitter_mm_s=1000*norm(np.diff(pv[...,:2],axis=1)),
        expert_xy_jitter_mm_s=1000*norm(np.diff(tv[...,:2],axis=1)),
        xy_opposed=np.where(speed>.02,np.sum(pv[...,:2]*tv[...,:2],axis=2)<=0,np.nan),
        yaw_jitter_deg_s=np.rad2deg(abs(np.diff(pv[...,2],axis=1))),
        expert_yaw_jitter_deg_s=np.rad2deg(abs(np.diff(tv[...,2],axis=1))))
    return metrics


def aggregate(metrics,idx):
    out={"windows":len(idx)}
    for key,v in metrics.items():
        x=v[idx]
        available=np.isfinite(x)
        selected=x[available]
        out[key]=mean(selected)
        if not np.isfinite(v).all():
            out[key+"_n"]=int(available.sum())
        if key.endswith(("_xyz_mm","_geodesic_deg","_grip_sign_error")) or key in ("xy_mm_s","yaw_deg_s"):
            for lead in (0,3,15):
                out[key+"_t"+str(lead)]=mean(x[:,lead])
            out[key+"_first4"]=float(x[:,:4].mean())
            if not key.endswith("sign_error"):
                out[key+"_p90"]=float(np.percentile(x,90))
    return out


def edge_rows(events,index,truth,pred,prior):
    scored=[]
    for e in events:
        k=(e["episode"],e["query"])
        if k not in index:continue
        i=index[k]
        j=e["hand"]+14
        lead=e["lead"]
        close=e["close"]
        gt=truth[i,:,j]<0
        before=bool(prior[i,j]<0)
        assert gt[lead]==close and (gt[lead-1]if lead else before)!=close
        state=pred[i,:,j]<0
        # First transition into the new sign. A prediction already in that sign at
        # row zero is left-censored at -lead when prior belongs to the old sign.
        entered=np.flatnonzero((state==close)&(np.r_[before,state[:-1]]!=close))
        drift=int(entered[0]-lead) if len(entered)else None
        scored.append(dict(**e,side=SIDES[e["hand"]],direction="close"if close else "release",
            signed_error_ticks=drift,missed=drift is None,sign_correct=bool(state[lead]==close),
            exact=drift==0,within2=drift is not None and abs(drift)<=2,
            within_first4=drift is not None and drift+lead<4,
            early_censored=drift==-lead and lead>0))
    return scored


def edge_report(rows):
    result=[]
    for lead in (8,4,2,0):
        sample=[e for e in rows if e["lead"]==lead]
        categories=[("all",sample),("primary",[e for e in sample if e["primary"]]),
                    ("isolated",[e for e in sample if e["isolated"]])]
        categories.extend((side+"_"+direction,[e for e in sample
                          if e["side"]==side and e["direction"]==direction])
                          for side in SIDES for direction in ("close","release"))
        categories.extend((label,[e for e in sample if e["marker"]==label])
                          for label in sorted({e["marker"]for e in sample if e["primary"]}))
        for group,subset in categories:
            if not subset:continue
            offsets=[e["signed_error_ticks"]for e in subset if not e["missed"]]
            result.append(dict(lead=lead,group=group,events=len(subset),detected=len(offsets),
                detected_bias_ticks=mean(offsets),detected_mae_ticks=mean(np.abs(offsets)),
                **{key:mean([e[key]for e in subset])for key in
                   ("missed","sign_correct","exact","within2","within_first4","early_censored")}))
    return result


def consistency(index,truth,pred):
    # Same target ticks from two observations separated by four demonstration rows.
    pairs=[]
    for (e,t),i in index.items():
        j=index.get((e,t+4))
        if j is not None:pairs.append((i,j))
    if not pairs:return {}
    i,j=np.array(pairs).T
    assert np.array_equal(truth[i,4:],truth[j,:12])
    a,b=pred[i,4:].astype("d"),pred[j,:12].astype("d")
    ax,aq=wrist(a);bx,bq=wrist(b)
    return dict(pairs=len(i),xyz_mm=mean(norm(ax-bx)*1000),angle_deg=mean(geo(aq,bq)),
                grip_disagree=mean((a[...,14:16]<0)!=(b[...,14:16]<0)),
                xy_mm_s=mean(norm(body(a)[...,:2]-body(b)[...,:2])*1000))


def report(root,selected,predictions,dest):
    labels=root/"diagnostic"
    rows=json.loads((labels/"windows.json").read_text())
    meta={v["episode"]:v for v in json.loads((labels/"scenes.json").read_text())}
    sample=[rows[i]for i in selected]
    a=np.load(labels/"action.npy")[selected]
    prior=np.load(labels/"prior.npy")[selected]
    p=np.asarray(predictions)
    index={(r["episode"],r["tick"]):i for i,r in enumerate(sample)}
    assert len(index)==len(sample)==len(p)
    metrics=series(a,p,prior,np.array([r["tick"]>0 for r in sample]))
    phases=[]
    for phase,idx in sorted(groups(sample,"phase").items()):
        phases.append(dict(phase=phase,episodes=len({sample[i]["episode"]for i in idx}),
                           weak=sum(sample[i]["weak"]for i in idx),**aggregate(metrics,idx)))
    edges=edge_rows(json.loads((labels/"events.json").read_text()),index,a,p,prior)
    summary=edge_report(edges)
    scenes=[]
    for e,idx in groups(sample,"episode").items():
        key=[x for x in edges if x["episode"]==e and x["lead"]==8]
        scenes.append(dict(episode=e,offset=meta[e]["offset"],grip_edges=len(key),
                           grip_within2=mean([x["within2"]for x in key]),
                           primary_within2=mean([x["within2"]for x in key if x["primary"]]),
                           **aggregate(metrics,idx)))
    scene_metrics={k:mean([x[k]for x in scenes if x[k]is not None])for k in scenes[0]
                   if k not in ("episode","offset","windows","grip_edges")and not k.endswith("_n")}
    save(dest,"phases",phases);save(dest,"episodes",scenes);save(dest,"events",edges)
    save(dest,"onsets",summary)
    return dict(episodes=len(scenes),windows=len(sample),window_mean=aggregate(metrics,list(range(len(p)))),
                equal_episode_mean=scene_metrics,replan_overlap=consistency(index,a,p),
                grip_onsets=summary,phase_counts={x["phase"]:x["windows"]for x in phases})
