"""CPU only. Use controlled signal faults and prior meter traces, never a reset injection."""
from unittest.mock import patch
import json
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from night_close import fixture,plan,Approach,OUT,validate,check_meter,clearance
from night_close_policy import HEAD,SideView,WHEELS,rotate


def positives():
    # Only training images to test the active branch of the kinematic stub.
    data=np.load(OUT/'side-data.npz')
    view=SideView()
    frames=[]
    for gray in data['gray'][~data['dev']][:40,2]:
        image=np.repeat(cv2.resize(gray,(640,480))[:,:,None],3,axis=2)
        if view.probability(image)>.9:
            frames.append(image)
        if len(frames)==4:
            return frames
    raise AssertionError('no positive calibration frames')


def meter(spec):
    folder,r,_=fixture(spec)
    state=SimpleNamespace(cut=spec['cut'],pickup=r['meter_start'],release=r['release'])
    rows=[json.loads(x) for x in (folder/'measurements.jsonl').read_text().splitlines()]
    status=check_meter(state,rows)
    assert status['eligible_physical_start'] and not status['official_stage5_at_cut']
    assert status['undisturbed'] and not status['stable_end']
    def veto(t,key,val,flag):
        replay=[s.copy() for s in rows]
        next(k for k in replay if k[0]==t)[key]=val
        assert not check_meter(state,replay)[flag]
    veto(state.cut-16,7,False,'eligible_physical_start')
    veto(state.cut+12,6,.08,'undisturbed')
    veto(state.cut-4,4,False,'eligible_physical_start')
    v=cv2.VideoCapture(str(next(folder.rglob(HEAD+'.mp4'))))
    view=SideView()
    v.set(1,state.cut-12)
    actual=[]
    for _ in range(4):
        ok,color=v.read()
        assert ok
        actual.append(view.update(color[:,:,::-1]))
        for _ in range(3):v.grab()
    v.release()
    status['archived_front_scores']=actual
    return status


def test(spec,frames,fault=None):
    folder,r,a=fixture(spec)
    model=Approach(a,r['meter_start'],r['release'],spec['mode'])
    controls={x['tick']:x for x in json.loads((folder/'control.json').read_text())}
    x=np.zeros(3)
    with patch('night_close_policy.feedback',lambda sample:sample['mock']):
        for t in range(0,len(a)+spec['steps'],4):
            obs={}
            if t>=r['release']-24:
                cmd=model.cmd[-1][-1]
                v=cmd[16:]@WHEELS/4
                if t>len(a):
                    x[:2]+=rotate(v[:2],x[2])*.08
                    x[2]+=v[2]*.08
                w=cmd[:14].reshape(2,7)
                mat=Rot.from_quat(w[:,3:]).as_matrix()
                tip=w[:,:3]-.21*mat[:,:,0]
                measured=w[:,:3].copy()
                g=np.zeros(2)
                if t<len(a):
                    g[1]=controls[t]['grip']
                    if fault=='load':g[1]=0.
                    if fault=='not_clear':tip[1,2]=1.06
                elif fault=='lag':
                    measured[1,0]+=.13
                elif fault=='closed':
                    g[0]=1.5
                elif fault=='lowered' and model.stage=='drive':
                    tip[1,2]=model.anchor[2]+.05
                obs['mock']=dict(root=x.copy(),wrist=measured,rotation=mat,tip=tip,grip=g)
                if t>=len(a) and fault=='bad_pose':
                    obs['mock']=None
            if model.stage=='view':
                obs[HEAD]=frames[0 if fault=='stale' else (t//4)%len(frames)]
            model.predict(obs)
    sent=np.concatenate(model.cmd)
    validate(model,sent)
    if not fault:
        assert model.stage=='done' and model.cause is None,(model.cause,model.stage,model.log[-1])
        arms=clearance(model,len(sent))
        assert arms['right_clear']
        if model.mode!='clear':
            assert model.arrival and model.accepted and np.linalg.norm(model.route[-1,:2]-x[:2])<.04
        if model.mode=='press':
            assert model.press_at and model.finished and not model.fit_stop
            assert arms['left_clear']
            model.log[-1]['tip'][0][2]-=.2
            assert not clearance(model,len(sent))['left_clear']
    else:
        assert model.cause and not model.press_at,(model.stage,model.cause)
    result=dict(id=spec['source'],mode=model.mode,fault=fault,observed_stop=model.cause,
                arrival=model.arrival,view=model.accepted,press=model.press_at,withdrawn=model.finished,
                endpoint=x.round(4).tolist())
    print(result,flush=True)
    return result


def check():
    fixtures=[meter(p) for p in plan()[:2]]
    frames=positives()
    cases=[test(p,frames) for p in plan()]
    faults=[test(plan()[-1],frames,f) for f in ('load','not_clear','closed','lowered','lag','bad_pose','stale')]
    (OUT/'preflight.json').write_text(json.dumps(dict(fixture_meter=fixtures,ideal=cases,controlled_faults=faults,
        limits='Prior wrist XYZ used as command proxy because the old traces lack joints. New trials log all public states. No physical outcomes predicted.'),
        indent=2,allow_nan=False)+'\n')
    print('Two archived handoffs, six ideal trajectories and seven faults verified.')
