"""Offline CPU tests of intervention bounds, recording, timing and imports."""
import numpy as np
import random,json,torch,tempfile
from types import SimpleNamespace as NS
from pathlib import Path
from night_chain import ROOT,read,save,plan,digest,seed_all,compare,First,audit
from night_chain_policy import Centered,Withdraw,DiscSeat,install
from night_chain_geometry import ring,cv2
from night_chain_probe import calibration

def check():
    from frontier_chain import Chain
    from approach_confirm import build_policy,run
    from heading_trace import Record
    from night_start import allowed
    assert read(ROOT/'plan.json')==plan()
    assert not torch.cuda.is_initialized()
    def rnd():
        seed_all(452)
        return random.random(),np.random.uniform(),float(torch.rand(()))
    assert rnd()==rnd()
    for i in range(0,8,2):
        a,b=plan()[i:i+2]
        assert a['variant']=='control' and b==dict(a,variant='both')
    for variant in ['control','both']:
        p=NS(finish=NS(post=lambda *a:None),pack=lambda *a:None)
        install(p,variant)
        assert p.finish.sponge.confirm_wrist
        assert hasattr(p,'rim')==(variant=='both')
    im=np.full((310,310,3),230,np.uint8)
    cv2.circle(im,(142,145),49,(40,40,40),-1)
    j,r,c=ring(im,[157,150])
    assert np.linalg.norm(j-[142,145])<3 and c>.4
    m=Centered()
    sample=np.array([-22.,-6.,.55,.49,49,1.,0.])
    z=np.zeros(3)
    for i in [20,24,44,48]:
        assert m.proposal(i,sample,z[:2],z) is None
    d=m.proposal(52,sample,z[:2],z)
    assert d[1]<-.055 and np.linalg.norm(d)<=.0600001 and d[2]==0.
    assert m.proposal(56,sample,z[:2],z) is None
    n=Centered()
    for t in range(0,80,4):
        v=sample.copy()
        v[0]=2.
        assert n.proposal(t,v,z[:2],z) is None
    seat=DiscSeat()
    f=NS(allow_tick=None,seat=seat,post=lambda *a:torch.zeros(16,20))
    w=Withdraw(f)
    prev=torch.ones(1,20)
    for i in range(40):
        observation=dict(eef_pos=np.array([[0.,0.,0.],[0.,0.,prev[0,9].item()]]),
                      gripper_pos=np.asarray([0.,1.5 if i<3 else .0]))
        out=w(observation,None,prev,i*4+24,20)
        assert out.shape==(16,20) and (out[:,15]>0).all() and not out[:,16:].any()
        assert torch.allclose(out[0,:9],prev[0,:9]) and torch.equal(out[0,10:15],prev[0,10:15])
        assert -.00001<=float(out[0,9]-prev[0,9])<=.00901
        if i<=3:assert out[0,9]==1.
        prev=out[:1]
    assert w.clear and seat.cleared and abs(float(prev[0,9])-1.145)<1e-5
    f.allow_tick=200
    assert not w({},None,prev,204,20).any()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        a,b=Path(tmp)/'0',Path(tmp)/'1'
        for path in [a,b]:
            path.mkdir()
            x=np.ones((8,20),dtype='f')
            model=First(NS(predict=lambda obs:x),path)
            model.predict({k:im for k in First.keys})
            np.savez(path/'trace.npz',cmd=x)
        assert compare(a,b)['same_first']
        x[4:,7]=2.
        np.savez(b/'trace.npz',cmd=x)
        assert compare(a,b)['first_difference']==4
        # The audit requires true close/open edges. A score alone cannot create a pack.
        for i,real_edge in enumerate([False,True]):
            pth=Path(tmp)/('audit'+str(i))
            (pth/'run').mkdir(parents=True)
            save(pth/'run/local-scene.json',dict(seed=1217))
            x=np.ones((40,20),dtype='f')
            x[8:(24 if real_edge else 40),15]=-1.
            save(pth/'initial.json',dict(command=digest(x[0]),first=x[0]))
            e=[dict(type='action',values=v.tolist()) for v in x]
            e.extend(dict(type='score_point',point=pt,sim_time_s=t) for pt,t in
                     [('1b_lid_stable_open',.04),('2_part_lifted_1cm',.20),('3_part_in_box_stable',.72)])
            (pth/'events.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in e))
            mo=NS(log=[])
            f=NS(allow_tick=36,close_tick=None,seat=NS(lost=False,log=[]),sponge=NS(history=[]),post=None)
            p=NS(guard_log=[(4,1.,1)],grasp_tick=8,carry_tick=16,release_tick=24,finish=f,
                 rim=NS(log=[],tracker=mo),drop_gate=mo,wrist=mo)
            agent=NS(cmd=[x],confirmed=True,start=None,gate=None,anchor=mo,block=None)
            audit(pth,plan()[0],dict(steps=40,complete=True),p,agent,1000,None,[])
            row=read(pth/'summary.json')
            assert row['verified_pack']==real_edge and row['unsupported']!=real_edge
    calibration()
    assert not torch.cuda.is_initialized()
    print('PASS. CPU only. No simulator run.')
