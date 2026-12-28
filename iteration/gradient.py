"""Fine-tune the native decoder's two linear layers on frozen GR00T tokens."""
import torch
from geometry import encode,decode,metrics
from fit_decoder import score

def train_decoder(tr,dev,steps=400,device='cpu',mode='relative6',objective='mse',seed=27):
    torch.manual_seed(seed)
    x=tr['first'].to(device)
    y=encode(tr['y'],tr['origin'],mode).to(device)
    mx=x.mean((0,1))
    sx=x.std((0,1)).clamp_min(.0001)
    my=y.mean((0,1))
    sy=y.std((0,1)).clamp_min(.001)
    nx=(x-mx)/sx
    ny=(y-my)/sy
    # Fit a 256-wide subnetwork in GR00T's 1024-wide category-specific decoder.
    model=torch.nn.Sequential(torch.nn.Linear(1024,256),torch.nn.ReLU(),torch.nn.Linear(256,24)).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=.0005)
    sched=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.0005,total_steps=steps,pct_start=.05,cycle_momentum=False)
    best=float('inf')
    for step in range(1,steps+1):
        ix=torch.randint(len(x),(16,),device=device)
        pred=model(nx[ix])
        target=ny[ix]
        if objective=='huber':
            loss=torch.nn.functional.smooth_l1_loss(pred,target)
        elif objective=='delta':
            loss=(pred-target).square().mean()+0.5*(pred.diff(dim=1)-target.diff(dim=1)).square().mean()
        elif objective=='mse':
            loss=(pred-target).square().mean()
        else:
            raise ValueError(objective)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        sched.step()
        if step%50==0 or step==steps:
            with torch.no_grad():
                w1=model[0].weight.T/sx[:,None]
                b1=model[0].bias-mx@w1
                w2=model[2].weight.T*sy
                b2=model[2].bias*sy+my
                p=torch.relu(dev['first']@w1.cpu()+b1.cpu())@w2.cpu()+b2.cpu()
                val=metrics(decode(p,dev['origin'],mode),dev['y'])
                cost=score(val)
                print('AdamW',step,'train loss',round(loss.item(),4),'dev score (lower is better)',round(cost,4))
                if cost<best:
                    best=cost
                    candidate=dict(mode=mode,layer='mlp',w1=w1.cpu().clone(),b1=b1.cpu().clone(),w=w2.cpu().clone(),b=b2.cpu().clone(),steps=step)
    return candidate
