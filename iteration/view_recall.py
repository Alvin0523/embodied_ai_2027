"""Retrospective coverage of the secondary view interlock on development demonstrations."""
from finish_policy import ROOT,Specialist,normalized,torch,np
from progress_watch import atomic,O
import json
@torch.inference_mode()
def main():
    d=torch.load(ROOT/'data.pt',weights_only=True,map_location='cpu',mmap=True)
    sel=d['dev']
    im=d['im'][sel];t=d['after'][sel];u=d['until'][sel];ep=d['episode'][sel]
    results=[]
    for pair in (1,3):
        s=Specialist(pair,'cpu')
        views=[]
        for pic in im.split(192):
            p=normalized(pic)
            scores=[m.visible(m.view[0](m.rgb(p).reshape(len(p),2,-1)[:,0])).sigmoid().flatten() for m,_ in s.models]
            views.append(torch.stack(scores).min(0).values)
        scores=torch.cat(views)
        delta=(im[:,0,26:60,25:62].float().diff(dim=0)).abs().mean((1,2,3))
        delta=torch.cat([torch.tensor([255.]),delta])
        ready=(t>=48)&(delta<6)&(delta>0)&(scores>.92)&(u>0)
        n=early=0;times=[]
        for e in ep.unique():
            j=ep==e
            if ready[j].unfold(0,4,1).all(1).any():
                n+=1;idx=int(torch.where(ready[j].unfold(0,4,1).all(1))[0][0])+3;times.append(int(t[j][idx]))
            if (scores[j&(t<0)]>.92).unfold(0,4,1).all(1).any():early+=1
        out=dict(pair=pair,episodes=len(ep.unique()),view_pass_before_next_close=n,median_ticks_after_release=float(np.median(times)) if n else None,early_view_sequences=early)
        print(out);results.append(out)
    atomic(O/'GalBot-tray-validation.json',json.dumps(results,indent=2))
if __name__=='__main__':main()
