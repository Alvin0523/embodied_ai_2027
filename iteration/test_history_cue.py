import torch
from history_cue import Memory,Cue,history,base,WIDTH
from ground_data import load
def test_history():
    _,a,q=load(68)
    q=torch.tensor(q);a=torch.tensor(a)
    t=torch.arange(0,244,4)
    target=history(q,a,t)
    m=Memory();live=[]
    for i in t:
        v=a[i-1:i] if i else torch.zeros(1,20)
        prev=torch.cat([v[:,:16],base(v)],1)
        live.append(m.push(q[i:i+1],prev))
    torch.testing.assert_close(target,torch.cat(live))
    assert target.shape==(len(t),4*WIDTH) and not target[0].any()
    a[240:]=9;q[241:]=2
    torch.testing.assert_close(history(q,a,t),target)
    layer=torch.nn.Linear(24,12)
    cue=Cue(layer)
    x=torch.randn(len(t),24);x[:,18:]=0
    y=cue(torch.cat((x,target),1))
    torch.testing.assert_close(layer(x),y)
    y.sum().backward()
    assert cue.W.grad.abs().max()>0
    print('PASS 61 matched real windows, reset, causal cutoff, zero initial effect, gradients')
if __name__=='__main__':test_history()
