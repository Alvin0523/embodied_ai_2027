"""Separate diagnostics for closing the chamber. Never linked to autonomous policy."""
from recheck_dagger import *
from torch import nn
from torch.nn import functional as F
import av,cv2
class Closed(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU(),nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),nn.Flatten(),nn.Linear(32*6*8,48),nn.SiLU(),nn.Dropout(.15),nn.Linear(48,1))
    def forward(self,x):return self.net((x.float()[:,None]-128)/80)[:,0]
def diagnostic():
    # Frames from a completed evaluation only. Never train or pick a threshold on these examples.
    examples=[]
    for batch in [38,39,40,41]:
        for p in sorted(Path(f'out/approach-study/confirm/guardedC{batch}').glob('*/summary.json')):
            v=json.load(open(p));t=v.get('permit')
            if t is None or v['premature'] or '1b_lid_stable_open' not in v['scores']:continue
            path=next(p.parent.rglob('first_person_camera_rgb.mp4'))
            with av.open(str(path)) as movie:
                stream=movie.streams.video[0];stream.thread_count=1;frames=[]
                for j in [0,t]:
                    movie.seek(int(j/(50*stream.time_base)),stream=stream,backward=True)
                    for f in movie.decode(video=0):
                        if int(round(float(f.pts*stream.time_base)*50))==j:
                            crop=cv2.resize(f.to_ndarray(format='rgb24'),(96,96),interpolation=cv2.INTER_AREA)
                            frames.append(cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),(64,48),interpolation=cv2.INTER_AREA))
                            break
            assert len(frames)==2
            examples.append(frames)
    assert len(examples)==12
    return torch.from_numpy(np.array(examples))
def fit(k):
    cv2.setNumThreads(1)
    d=[np.load(R/'lid'/f'{i:02}.npz') for i in range(12)]
    ep,dev,im=[np.concatenate([q[t] for q in d]) for t in ['episode','dev','im']]
    assert sum(dev)==44 and len(ep)==len(set(ep))==730
    seed=4227+k;torch.manual_seed(seed)
    x=torch.from_numpy(im[~dev][:,[0,1,5,6]].reshape(-1,48,64))
    y=torch.tensor([0.,0.,1.,1.]).repeat(len(x)//4)
    net=Closed();opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.01)
    for n in range(440):
        idx=torch.randint(len(x),(64,))
        tx=x[idx].float()*torch.empty(64,1,1).uniform_(.86,1.12)+torch.randn(64,1,1)*6
        tx=torch.roll(tx,(int(torch.randint(-2,3,())),int(torch.randint(-4,5,()))),(1,2))
        loss=F.binary_cross_entropy_with_logits(net(tx),y[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if n==310:opt.param_groups[0]['lr']*=.2
    net.eval()
    with torch.inference_mode():
        z=net(torch.from_numpy(im[dev]).reshape(-1,48,64)).sigmoid().view(-1,7)
        test=net(diagnostic().reshape(-1,48,64)).sigmoid().view(-1,2)
        assert torch.isfinite(test).all()
        info=dict(seed=seed,train=686,dev=44,threshold=.90,demo_closed_counts=(z>=.90).sum(0).tolist(),offsets=[-390,-330,-270,-190,-110,-45,-4],live_reset=int((test[:,0]>=.9).sum()),live_open_called_closed=int((test[:,1]>=.9).sum()),live_pairs=len(test),live=test.tolist(),dev_predictions=z.tolist(),ids=ep[dev].tolist())
    torch.save(dict(net=net.state_dict(),seed=seed),R/'models'/f'closure-{k}.pt')
    atomic(R/'results'/f'closure-{k}.json',json.dumps(info,indent=2))
    print({r:q for r,q in info.items() if r not in ['ids','live','dev_predictions']})
if __name__=='__main__':fit(int(sys.argv[1]))
