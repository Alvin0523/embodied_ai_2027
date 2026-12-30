"""Learn a small correction to the existing pickup actions, not a change in closure rules."""
from aim_policy import Aimed,D,torch,np
from contact_model import Contact,R
@torch.no_grad()
def train():
    torch.set_num_threads(3)
    data=torch.load(D/'data.pt',mmap=True,map_location='cpu',weights_only=True)
    orig=Contact('wrist').eval()
    orig.load_state_dict(torch.load(R/'models/alltrain-1.pt',weights_only=True,map_location='cpu'))
    aim=Aimed(3,'cpu')
    ids=torch.where((data['offset']>=-72)&(data['offset']<0))[0]
    pack=[]
    for j in ids.split(96):
        x=data['x'][j];pic=data['im'][j]
        p=x[:,18:24]
        raw=torch.cat([x[:,:18],x[:,36:44]],1)
        a=orig.infer(pic,raw,p,None)[0][:,:4,7:10]
        y,f,aux=aim.eval_batch(x,pic)
        pack.append((a,aux))
    pred,aux=map(torch.cat,zip(*pack))
    target=data['a'][ids,:4,3:6]
    prev=data['x'][ids,21:24]
    dev=data['dev'][ids]
    tr=~dev
    dx=pred[:,-1]-prev
    # Fit horizontal corrections with variable local and visual confidence.
    def predictors():
        return torch.stack([dx,aux[:,:3]*.075,aux[:,4:7]*.075,aux[:,8:11]*.045],axis=2)
    X=predictors()
    err=target[:,-1]-pred[:,-1]
    coef=torch.stack([torch.linalg.lstsq(X[tr,i],err[tr,i]).solution for i in range(3)])
    residual=(X*coef).sum(2)
    bound=torch.quantile(err[tr].abs(),.85,dim=0)
    change=torch.clamp(residual,-bound,bound)
    print('fit',data['ep'][ids[tr]].unique().numel(),data['ep'][ids[dev]].unique().numel(),coef.numpy().round(3),bound.numpy().round(4))
    after=pred+torch.linspace(.25,1.,4)[None,:,None]*change[:,None]
    for b in (-72,-40,-20):
        mask=dev&(data['offset'][ids]>=b)
        for i in (2,3):
            print(b,i,'mean mm',*[round(float((y[mask,:,:i]-target[mask,:,:i]).norm(dim=2).mean()*1000),2) for y in [pred,after]])
    np.savez(D/'feedback.npz',coef=coef.numpy(),bound=bound.numpy())
if __name__=='__main__':train()
