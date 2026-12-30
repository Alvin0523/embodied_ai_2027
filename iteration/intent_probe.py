"""Offline GalBot probe inspired by InSpatio-R2S2R sec. 3.4 / C.1. No simulator access.
Same deterministic wrist encoder, causal state, decoder and data order in both arms.
Only the auxiliary supervision changes. No future inputs at inference.
"""
from aim_model import D, Aim, images, torch, nn, fn
import json, os, time
torch.set_num_threads(min(6,int(os.environ.get("SLURM_CPUS_PER_TASK","2"))))
out=D/"intent-check"
out.mkdir(exist_ok=True)
data=torch.load(D/"data.pt",weights_only=True,map_location="cpu",mmap=True)
ep,t,dev=(data[k].flatten() for k in ("ep","offset","dev"))
# +16 raw frames = four rows. Never span a close from a different episode.
j=torch.where((t[:-4]>=-80)&(t[:-4]<=28)&(ep[:-4]==ep[4:])&(t[4:]-t[:-4]==16))[0]
train=j[~dev[j]]
valid=j[dev[j]]
assert not torch.isin(ep[valid],ep[train]).any()
assert [ep[x].unique().numel() for x in (train,valid)]==[802,49]
assert torch.equal(data["prev"][j+4,7:10],data["a"][j,15,3:6])
print("windows",len(train),len(valid),"extract frozen wrist vectors",flush=True)
ck=torch.load(D/"6.pt",weights_only=True,map_location="cpu")
net=Aim().eval()
net.load_state_dict(ck["net"])
z=torch.zeros((len(ep),192))
with torch.no_grad():
    # Development inputs only need their current observation.
    for idx in torch.unique(torch.cat([j,train+4])).split(192):
        z[idx]=net.eyes(images(data["im"][idx]))
def norm(x,ids):
    return ((x-x[ids].mean(0))/x[ids].std(0).clamp_min(.01)).clamp(-6,6)
z=norm(z,train)
x=data["x"]
inputs=torch.cat([z,norm(x,train)],dim=1)
actions=data["a"].reshape(len(ep),4,4,23)
xyz=(actions[:,:,:,3:6].mean(2)-x[:,None,21:24])*1000
close=(actions[:,:,0,22]<0).float()
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict=nn.Sequential(nn.Linear(241,192),nn.SiLU(),nn.Linear(192,192))
        self.act=nn.Sequential(nn.Linear(433,192),nn.SiLU(),nn.Linear(192,16))
    def forward(self,obs):
        dz=self.predict(obs)
        return self.decode(obs,dz),dz
    def decode(self,obs,dz):
        return self.act(torch.cat([obs,dz],1)).view(-1,4,4)
def objective(y,i):
    return fn.smooth_l1_loss(y[:,:,:3],xyz[i]/20)+.45*fn.binary_cross_entropy_with_logits(y[:,:,3],close[i])
def run(aux,seed):
    torch.manual_seed(seed)
    model=Head()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(16):
        for i in train[torch.randperm(len(train))].split(512):
            y,dz=model(inputs[i])
            loss=objective(y,i)
            if aux:
                observed=z[i+4]-z[i]
                paired=objective(model.decode(inputs[i],observed),i)
                loss=.7*loss+.3*paired+.15*fn.smooth_l1_loss(dz,observed)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        y,_=model.eval()(inputs[valid])
        err=(20*y[:,:,:3]-xyz[valid]).norm(dim=2)
        d=t[valid]
        on=y[:,0,3]>0
        ids=ep[valid]
        assert close[valid[d>=0],0].bool().all()  # earlier brief attempts exist before the first sustained close
        # Exact onset in the sampled window, misses charged the next tick.
        pre=(d<0)&~close[valid,0].bool();contact=(d>=-20)&(d<=8)
        def group(v):
            return torch.stack([v[ids==i].float().mean() for i in ids.unique()])
        first=torch.stack([d[(ids==i)&on].min() if ((ids==i)&on).any() else d.new_tensor(32) for i in ids.unique()])
        measures=dict(contact_mm=float(err[contact].mean()),all_mm=float(err.mean()),first4_mm=float(err[:,0].mean()),
                      early_episodes=int((first<0).sum()),on_time_episodes=int(((first>=0)&(first<=8)).sum()),
                      late_or_missed=int((first>8).sum()),missed=int((first==32).sum()),early_window_frac=float(on[pre].float().mean()))
        per=group(err.mean(1))
    print(seed,aux,measures,flush=True)
    torch.save(model.state_dict(),out/f"{seed}-{int(aux)}.pt")
    return dict(seed=seed,aux=aux,**measures),per
rows=[];diffs=[]
for seed in (720,721,722):
    b,u=run(False,seed)
    a,v=run(True,seed)
    rows.extend([b,a]);diffs.append(v-u)
diff=torch.stack(diffs).mean(0)
g=torch.Generator().manual_seed(111)
b=diff[torch.randint(49,(5000,49),generator=g)].mean(1)
result=dict(description="Matched frozen right-wrist feature diagnostic, predictions at development time use current and past only. Negative differences favor future prediction.",train_episodes=802,dev_episodes=49,train_windows=len(train),dev_windows=len(valid),rows=rows,paired_mean_mm=float(diff.mean()),episode_bootstrap95_mm=torch.quantile(b,torch.tensor([.025,.975])).tolist())
(out/"result.tmp").write_text(json.dumps(result,indent=2,allow_nan=False))
(out/"result.tmp").replace(out/"result.json")
print("paired comparison",result["paired_mean_mm"],result["episode_bootstrap95_mm"],flush=True)
