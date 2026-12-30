"""Offline test of predicting a window around contact. Never consumes score signals for inference."""
from contact_frames import R,index,np,sys
from live_model import torch,nn,F,atomic
from pathlib import Path
def read(pool):
 x=[];labels=[]
 for r in index():
    if r['split']!=pool:continue
    with np.load(R/'alignment'/f"{int(r['episode']):03}.npz") as z:
        x.append(z['x']);labels.append(z['offset'])
 assert len(x)==(802 if pool=='train' else 49)
 return torch.tensor(np.concatenate(x),device='cuda'),torch.tensor(np.concatenate(labels),device='cuda')
class Gate(nn.Module):
 def __init__(self):
    super().__init__()
    self.net=nn.Sequential(nn.Conv2d(4,24,5,2,2),nn.GroupNorm(6,24),nn.SiLU(),nn.Conv2d(24,48,3,2,1),nn.GroupNorm(8,48),nn.SiLU(),nn.Conv2d(48,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),nn.Flatten(),nn.Linear(1600,96),nn.SiLU(),nn.Linear(96,4))
 def forward(self,x):
    z=x.float()/127.5-1
    if self.training:z=z*(1+torch.randn(len(z),1,1,1,device=z.device)*.12)+torch.randn_like(z)*.04
    return self.net(z)
def run(i):
 mode=['head','both'][i%2];seed=[27,42][i//2]
 torch.manual_seed(seed);torch.set_float32_matmul_precision('high')
 x,y=read('train');d,v=read('dev')
 def view(x):
    if mode=='head':x[:,2:]=0
    return x
 view(x);view(d)
 def label(y):return (y>=-80).long()+(y>=-24).long()+(y>=8).long()
 net=Gate().cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.0005,fused=True)
 schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0005,total_steps=2200)
 for step,ids in enumerate(torch.randint(len(y),(2200,80),generator=torch.Generator().manual_seed(seed)).cuda(),1):
    loss=F.cross_entropy(net(x[ids]),label(y[ids]))
    opt.zero_grad(set_to_none=True);loss.backward();opt.step();schedule.step()
    if step%550==0:print(step,loss.item())
 net.eval()
 def detect(x):
    return torch.cat([net(z) for z in x.split(256)]).softmax(1)
 summaries=[]
 with torch.no_grad():
    pred=detect(d)
    metrics=dict(accuracy=float((pred.argmax(1)==label(v)).float().mean()),early_rate=float((pred[v<-80,2]>.65).float().mean()),ready_rate=float((pred[(v>=-24)&(v<8),2]>.65).float().mean()))
    for path in sorted((R/'alignment').glob('sim-*.npz')):
        with np.load(path) as z:
            prob=detect(view(torch.tensor(z['x'],device='cuda')))[:,2].cpu().numpy()
            hits=np.flatnonzero(np.convolve((prob>.65).astype(int),np.ones(2),mode='valid')==2)
            fire=float(z['t'][hits[0]+1]/50) if len(hits) else None
            summaries.append(dict(video=path.stem,trigger=fire,stable=float(z['stable']),assisted=bool(z['assisted']),peak=float(prob.max())))
 assert len(summaries)==28
 torch.save(net.state_dict(),R/'models'/f'gate-{i}.pt')
 atomic(R/'models'/f'gate-{i}.json',dict(mode=mode,seed=seed,dev=metrics,sim=summaries))
 print('PASS',metrics)
if __name__=='__main__':run(int(sys.argv[1]))
