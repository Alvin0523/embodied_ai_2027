from joint_eval import Joint
from joint_model import torch,torchload,Path,entries,J,np,fk,CAMS
from history_cue import Memory,Cue,history,LAGS
from ground_data import load
class HistoryPolicy(Joint):
    def __init__(self,i,step,checkpoint_dir):
        super().__init__(i,step,checkpoint_dir=checkpoint_dir)
        z=torchload(Path(checkpoint_dir)/f'{i}-{step}.pt')
        assert tuple(z['info']['lags'])==LAGS
        self.ad=Cue(self.ad)
        with torch.no_grad():self.ad.W.copy_(z['history'])
        self.ad.eval()
        self.mem=Memory()
    @torch.inference_mode()
    def predict(self,obs):
        raw=torch.tensor(obs['joint_pos']).float()[None]
        prev=torch.tensor(obs['actions']).float()[None]
        h=self.mem.push(raw,prev).cuda()
        self.ctx_history=h
        return super().predict(obs)
    @torch.inference_mode()
    def action(self,d):
        d=dict(d,ctx=torch.cat((d['ctx'][:,:18],torch.zeros_like(d['ctx'][:,18:24]),self.ctx_history),1))
        return super().action(d)
    def check(self):
        ep=int(next(r for r in entries() if r['pool']=='dev')['episode'])
        _,a,q=load(ep)
        d=torchload(J/'features'/f'{ep:03d}.pt')
        j=int(torch.where(d['ix']==48)[0][0])
        from geometry import base
        for t in range(0,49,4):
            v=torch.tensor(a[t-1:t]) if t else torch.zeros(1,20)
            prev=torch.cat((v[:,:16],base(v)),1)
            if t<48:self.mem.push(torch.tensor(q[t:t+1]),prev)
        with np.load(J/'frames'/f'{ep:03d}.npz') as f:
            obs={c:f[c][j] for c in CAMS}
        obs.update(joint_pos=q[48],actions=prev[0].numpy())
        a1=self.predict(obs)
        b=history(torch.tensor(q),torch.tensor(a),torch.tensor([48]))
        torch.testing.assert_close(self.ctx_history.cpu(),b)
        self.ctx_history=b.cuda()
        from joint_model import feedback
        o=fk(d['raw'][j:j+1])
        ctx=feedback(o,d['prev'][j:j+1],torch.tensor([False]))
        a2=self.action(dict(**{k:d[k][j:j+1].cuda() for k in ['vl','att','image','state']},ctx=ctx.cuda(),origin=o.cuda()))
        diff=float(np.max(np.abs(a1-a2)))
        print('Causal history parity',diff,flush=True)
        assert diff<.005
        self.trace=[];self.mem=Memory()
