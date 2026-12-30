"""Diagnostic only. Compare the same policy following its own commands and observing replay."""
from joint_eval import Joint,run
from joint_model import Path,os,np,sys,load,record,json,atomic,torch,torchload,fk,feedback,predict,CAMS
R=Path('out/approach-study/shadow')
T=Path('out/transfer/models/0')
H=300
class Shadow:
    def __init__(self,m,a,replay):
        self.m=m
        self.a=a
        self.replay=replay
        self.inputs=[]
        self.cmd=[]
        self.errors=[]
    @torch.inference_mode()
    def predict(self,obs):
        t=4*len(self.cmd)
        a=torch.tensor(obs['actions']).float()[None]
        q=torch.tensor(obs['joint_pos']).float()[None]
        o=fk(q)
        live=self.m.m.build({c:obs[c][None] for c in CAMS},q)
        live['ctx']=feedback(o,a,torch.tensor([not bool(a.any())])).cuda()
        live['origin']=o.cuda()
        act=self.m.action(live).copy()
        if t:
            axis=[0,1,2,7,8,9,14,15]
            self.errors.append(float(np.max(np.abs(self.cmd[-1][-1,axis]-obs['actions'][axis]))))
        if t%12==0:self.inputs.append(live)
        if self.replay:act[:4]=self.a[t:t+4]
        self.cmd.append(act[:4].copy())
        return act
    @torch.inference_mode()
    def compare(self,episode,dest):
        ts=torch.arange(0,H,12)
        d=torchload(Path('out/joint-pilot/features')/f'{episode:03d}.pt')
        ix=torch.searchsorted(d['ix'],ts)
        assert torch.equal(d['ix'][ix],ts)
        origin=fk(d['raw'][ix])
        ctx=feedback(origin,d['prev'][ix],ts==0)
        ref={key:d[key][ix].cuda() for key in ['state','vl','att','image']}
        ref.update(origin=origin.cuda(),ctx=ctx.cuda())
        live={key:torch.cat([x[key] for x in self.inputs]) for key in ref}
        qs={}
        for label,vision,body in [('record',ref,ref),('sim',live,live),('sim_vision',live,ref),('sim_body',ref,live)]:
            data=dict(body,**{key:vision[key] for key in ('vl','att','image')})
            preds=[]
            for j in torch.arange(len(ts),device='cuda').split(8):
                p,_=predict(self.m.h,self.m.ad,{key:x[j] for key,x in data.items()},self.m.stats)
                preds.append(p[:,:4].cpu().numpy())
            qs[label]=np.concatenate(preds)
        prop=np.concatenate([v[0] for v in self.m.trace])
        assert len(prop)==H
        cmd=np.concatenate(self.cmd)
        assert np.array_equal(cmd,self.a[:H] if self.replay else prop)
        np.savez(dest/'trace.npz',cmd=cmd,proposals=prop,t=ts.numpy(),live_ctx=live['ctx'].cpu().numpy(),ref_ctx=ctx.numpy(),**qs)
        closed=prop[:,15]<0
        return dict(first_close=int(np.flatnonzero(closed)[0]) if closed.any() else None,closed=int(closed.sum()),
                    feedback_max=max(self.errors),batch_sign_mismatch=int(np.sum((qs['sim'][:,:,15]<0)!=closed.reshape(-1,4)[::3])),
                    closed_by_input={k:int((v[:,:,15]<0).sum()) for k,v in qs.items()})
def main(k):
    assert k in range(8)
    ep=[1,68,377,18][k//2]
    if any((Path(r)/'STOP').exists() for r in ['out/approach-study','out/joint-pilot','out/transfer']):return
    assert record(ep)['split']=='train'
    _,a,_=load(ep)
    m=Joint(0,json.loads((T/'ready.json').read_text())['step'],checkpoint_dir=T)
    m.check()
    replay=k%2==0
    probe=Shadow(m,a,replay)
    dest=R/f"{k}-{os.environ['SLURM_JOB_ID']}"
    dest.mkdir()
    res=run(probe,dest/'run',4,H,rate=50)
    assert res['steps']==H
    summary=dict(k=k,reference=ep,driver='replay' if replay else 'autonomous',**probe.compare(ep,dest))
    atomic(dest/'summary.json',summary)
    print(summary,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
