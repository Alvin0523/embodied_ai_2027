"""Offline calibration check. Never import trace data into the controller.

Use only the release through +2 s horizon. Camera displacement is a scale
estimate at the remembered tray center, not an observed part height. The
signed depth is from a separate fixed-action replay. No threshold fitting.
"""
from pathlib import Path
import json
import numpy as np
from tray_geometry import camera, pixels
from seat_sight import wrist, project

ROOT = Path("out/recheck/phase-review")
RIM = .8049  # Nominal fixture plane used only to calculate pixel sensitivity.
F = (113.12, 202.)  # Two wrist calibration assumptions from A13.


def diagnostic(r, audit):
    tick = r['release_tick']
    home = Path(r['summary']).parent
    assert r['cutoff_tick'] == tick + 100
    if not (home/'rim.npy').exists():
        return dict(wrist_supported=False, reason='no carried rim')
    xy = np.load(home/'rim.npy')[-1, 1:3]
    with np.load(home/'robot.npz') as z:
        poses = z['q'][(tick + np.arange(52,101,4))//4]
    center = np.r_[xy, RIM]
    margins=[]
    for q in poses:
        cam = wrist(q)
        projected = [project(cam, center[None], f) for f in F]
        margins.append(min(float(np.minimum(uv,224-uv).min()) if depth[0]>.03 else -999.
                           for uv,depth in projected))
    ans = dict(wrist_supported=bool(max(margins)>=16.),
               best_wrist_margin_px=round(max(margins),2))
    if audit is None:
        return ans
    assert audit['mode']=='audit' and audit['release_tick']==tick
    assert audit['scene']==r['scene']
    samples=[]
    with open(audit['geometry']['trace']) as stream:
        for line in stream:
            step,dt,dx,dy,dz,speed,ready,inside=json.loads(line)
            if step>tick+100:
                break
            if tick+50<step:
                samples.append((dx,dy,dz,speed,ready,inside))
    assert len(samples)==50
    arr=np.asarray(samples)
    dz=float(arr[-1,2])
    c=camera(poses[-1])
    uv=pixels(c,[center,center-[0,0,dz],center+[0,0,.001]])
    magnitude=float(np.linalg.norm(uv[1]-uv[0]))
    ans.update(geometry_audit=audit['batch'],clearance_mm=round(dz*1000,3),
               height_signal_px=round(magnitude,4),
               mm_per_pixel=round(float(1/np.linalg.norm(uv[2]-uv[0])),3),
               in_xy=bool(np.min(arr[:,:2])>=0),
               still=bool(np.max(arr[:,3])<=.05),
               physical_stable=bool(np.all(arr[:,4:]) and np.max(arr[:,3])<=.05))
    assert ans['physical_stable']==audit['geometry']['stable_at_2s']
    return ans


def main():
    manifest=json.loads((ROOT/'seat-manifest.json').read_text())['releases']
    probe=json.loads((ROOT/'seat-probe.json').read_text())['sources']
    selected={r['source']:r for r in manifest if r['eligible']['event_by_2s']}
    audits={r['source']:r for r in manifest if r['mode']=='audit' and not r['repeat']}
    rows=[]
    for p in probe:
        key=p['source']
        row=dict(source=key, enabled=p['enabled'], target=p['target'],
                 learned50=p['learned50'], rf=p['rf'],
                 **diagnostic(selected[key],audits.get(key)))
        rows.append(row)
    matched=[r for r in rows if 'geometry_audit' in r]
    active=[r for r in rows if r['enabled']]
    counts=dict(eligible=len(rows),audit_sources=len(matched),
                subpixel=sum(r['height_signal_px']<1. for r in matched),
                wrist_supported=sum(r['wrist_supported'] for r in rows),
                active_correct_after_wrist_check=sum(r['learned50'] and r['target'] and r['wrist_supported'] for r in active),
                active_false_after_wrist_check=sum(r['learned50'] and not r['target'] and r['wrist_supported'] for r in active))
    result=dict(counts=counts,sources=rows,note='The signed margin comes from a same-command assisted replay only. Pixel estimates hold XY constant at the remembered tray center and project a vertical offset from the nominal rim. A wrist support flag needs the remembered center 16 px inside both focal hypotheses at least once from +1.04 to +2 s. It does not guarantee visibility. Missing support is an abstention.')
    (ROOT/'seat-probe-ambiguity.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(counts)
    for row in active:
        if row['learned50'] or row['source'] in ('C57-0','C65-6','C65-4'):
            print(row)


if __name__=='__main__':
    main()
