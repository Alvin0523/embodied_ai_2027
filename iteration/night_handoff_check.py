"""Offline tests with public robot samples, immutable command prefixes and vetoes."""
from night_handoff import *
from night_chain_policy import install,Centered
from types import SimpleNamespace as NS, MethodType
from carry_policy import Placement
import torch
import tempfile

def check():
    from frontier_chain import Chain
    from approach_confirm import build_policy
    from heading_trace import Record
    assert not torch.cuda.is_initialized() and plan()==read(ROOT/'plan.json')
    records=[]
    for k in range(len(SOURCES)):
        info,cmd,target=load_source(k)
        folder=Path(info['source'])
        source=read(folder/'summary.json')
        z=dict(np.load(folder/'robot.npz'))
        head=np.load(folder/'trace.npz')['guard']
        source_data=next(folder.rglob('events.jsonl'))
        lines=[]
        for s in source_data.open():
            event=json.loads(s)
            if event['type']=='action':lines.append(event['values'])
            if len(lines)==info['cut']:break
        assert identity(np.array(lines,dtype='f'))==info['prefix_sha256']
        for mode in ['good','mismatch','empty','veto','stale']:
            class Guard:
                def __init__(self):self.i=0
                def update(self,rgb):
                    _,score,permit=head[self.i]
                    self.i+=1
                    return score,bool(permit and mode!='veto')
            p=NS(guard=Guard(),guard_log=[],authorized=False,grip_history=[],trace=[],cmd=[],
                 grasp_tick=None,carry_tick=None,max_closure=1.66,min_rise=.080,
                 finish=NS(post=lambda *a:None),pack=lambda *a:None)
            p.held=MethodType(Placement.held,p)
            install(p,'both')
            a=Chain(p)
            assert not torch.cuda.is_initialized()
            sample_index=[]
            # Replace live placement inference only. Check its input boundary.
            def predict(obs):
                sample_index.append(len(a.cmd)*4)
                return np.zeros((4,20),dtype='f')
            a.predict=predict
            h=Handoff(a,cmd,info['close'],target)
            idx=info['cut']//4
            # The prefix fixture does not attempt an image-quality evaluation.
            # It replays the actual gate decisions while testing timing and state.
            # Fast vector lookup avoids recomputing FK on each sample.
            from carry_data import arm_state
            pose=arm_state(torch.from_numpy(z['q'][:idx+1]).float())
            c=iter(range(idx+1));h.arm_state=lambda raw:pose[next(c)].unsqueeze(0)
            for j in range(idx+1):
                obs={name:z[n][j].copy() for name,n in zip(First.keys[3:],['q','p','r','g','prev'])}
                for name in CAMS:obs[name]=np.full((16,16,3),j%173,np.uint8)
                if j==idx:
                    if mode=='mismatch':obs['eef_pos'][1,0]+=.05
                    if mode=='empty':obs['gripper_pos'][1]=1.7
                    if mode=='stale':obs[CAMS[0]][:]=(j-1)%173
                out=h.predict(obs)
                if j<idx and a.block is None:assert np.array_equal(out,cmd[j*4:j*4+4])
            passed=(mode=='good')
            assert h.valid==passed and h.started==passed
            assert (a.block is None)==passed
            assert sample_index==([info['cut']] if passed else [])
            if passed:
                assert h.prefix is None and h.target is None
                assert p.grasp_tick==info['close'] and p.carry_tick==info['cut']
                assert len(a.history)==len(a.cmd)==len(p.cmd)==idx
                assert np.array_equal(np.concatenate(a.cmd),cmd)
                assert a.anchor.first is not None and p.rim.grasp is not None
                with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                    path=Path(tmp)
                    (path/'events.jsonl').symlink_to(source_data.resolve())
                    d=verify_after(path,info,h)
                    assert d['matched_commands'] and d['valid_prefix']
            records.append(dict(source=str(folder),test=mode,valid=h.valid,assessment=h.assessment))
        print('Prefix and four veto tests passed',folder,info['cut'],flush=True)
    save(ROOT/'check.json',records)
    assert not torch.cuda.is_initialized()
    print('PASS. Four assisted boundaries, 16 rejection tests, CPU only.')
