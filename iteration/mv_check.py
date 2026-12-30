"""CPU-only audit of all selected prefixes and the live inference path."""
from mv_eval import *
from mv_pick import MultiPickup,command
from mv_fit import MultiView,photos
from contact_frames import R
import tempfile
def tests():
    torch.set_num_threads(3);cv2.setNumThreads(1);torch.manual_seed(342)
    data=torch.load(D/'data.pt',weights_only=True,mmap=True,map_location='cpu')
    net=MultiView().eval()
    net.sx.fill_(1.);net.sd.fill_(.12);net.high.fill_(3.);net.low.fill_(-3.)
    # Verify full parity between saved training features and live prediction.
    for i in data['j'][::5100]:
        ep=int(data['ep'][i])
        rows=torch.where(data['ep']==ep)[0]
        j=int(i-rows[0])
        with np.load(R/'samples'/f'{ep:03d}.npz') as v:
            learner=MultiPickup(False,[net],'cpu')
            for dt in (-2,-1,0):
                obs=dict(joint_pos=v['raw'][j+dt],actions=v['prev'][j+dt,:19])
                obs.update({c:data['im'][i+dt,k].numpy() for k,c in enumerate(CAMS)})
                if dt<0:learner.observe(obs)
                else:pred=learner.predict(obs)
        x=data['x'][i:i+1]
        with torch.no_grad():
            y=net.targets(net(photos(data['im'],i.reshape(1)),x)[0],x)
            assert np.allclose(command(y)[0].numpy(),pred,atol=1e-5)
    print('prediction parity passed')
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)
        def case(close=True,loaded=True,early=False,drift=False):
            a=np.ones((160,20),dtype='f')
            if close:a[32:,15]=-1.
            mask=np.zeros((40,3));mask[6:,2]=1.
            pos=np.zeros((40,2,3));pos[11:,1,2]=.10
            g=np.zeros((40,2));g[10:,1]=1.3 if loaded else 1.7
            np.savez(p/'trace.npz',cmd=a,guard=mask)
            np.savez(p/'robot.npz',g=g,p=pos)
            src=p/'ref';src.mkdir(exist_ok=True)
            np.savez(src/'robot.npz',p=pos+(.05 if drift else 0))
            return assess(dict(source=str(src/'trace.npz'),scores={'1b_lid_stable_open':.6 if early else .24,'2_part_lifted_1cm':1.},cut=24),p)
        assert case()['hold_candidate']
        for bad in [case(False),case(loaded=False),case(early=True),case(drift=True)]:assert not bad['hold_candidate']
        print('5 hold cases passed')
    from concurrent.futures import ThreadPoolExecutor
    def verify(spec):
        p=Path(spec['source']).parent
        prefix=np.load(p/'trace.npz')['cmd'][:spec['cut']]
        assert hashlib.sha256(prefix.tobytes()).hexdigest()==spec['prefix_sha256']
        assert (prefix[:,15]>0).all()
        camera=cv2.VideoCapture(str(next(p.rglob('first_person_camera_rgb.mp4'))))
        evidence=MoreViews();evidence.min_mean=.76;evidence.min_quiet=10
        start=max(0,spec['cut']-252)
        camera.set(1,start)
        for t in range(start,spec['cut']+4):
            assert camera.grab()
            if t%4==0:
                ok,bgr=camera.retrieve();assert ok
                score,ready=evidence.update(bgr[:,:,::-1].copy())
                if t==spec['cut']:break
        camera.release()
        return dict(scene=spec['seed'],cut=spec['cut'],score=round(score,4),ready=bool(ready),settled=bool(evidence.settled_now()))
    records=read(D/'conditions.json')[::3]
    with ThreadPoolExecutor(3) as ex:
        logs=list(ex.map(verify,records))
    print('archived recheck',logs)
    assert len(logs)==7
    atomic(D/'preflight.json',json.dumps(logs,indent=2))
if __name__=='__main__':tests()
