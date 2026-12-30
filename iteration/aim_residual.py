"""Measure the auxiliary grasp correction on development windows before switching it on."""
from aim_policy import *
def check():
    torch.set_num_threads(3)
    d=torch.load(D/'data.pt',mmap=True,map_location='cpu',weights_only=True)
    sel=d['dev']&(d['offset']>=-80)&(d['offset']<0)
    x=d['x'][sel];delta=d['goal'][sel];idx=d['offset'][sel];im=d['im'][sel]
    net=Aimed(3,'cpu')
    y,f,aux=map(torch.cat,zip(*[net.eval_batch(a,b) for a,b in zip(x.split(64),im.split(64))]))
    print('windows',len(y),'episodes',d['ep'][sel].unique().numel())
    for lower,upper in [(-80,-44),(-44,-20),(-20,0)]:
        ok=(idx>=lower)&(idx<upper)
        print('time',lower,upper,'median xyz/xy errors in mm, no change, current network, eye, fused, blended')
        for p in (delta*0,y[:,0,3:6]-x[:,21:24],aux[:,:3]*.075,aux[:,4:7]*.075,(aux[:,:3]+aux[:,4:7])*.0375):
            e=(delta-p)[ok]*1000
            print(round(float(e.norm(dim=1).median()),1),round(float(e[:,:2].norm(dim=1).median()),1),e.median(dim=0).values.round(decimals=1).tolist())
if __name__=='__main__':check()
