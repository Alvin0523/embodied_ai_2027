"""Coverage of real grip changes by 4 executed steps and by full 16-step training labels."""
from generalist_audit_draws import CACHE,unpack,write,read
import numpy as np, torch
from collections import Counter,defaultdict

def main():
    torch.set_num_threads(1)
    out=defaultdict(Counter)
    for row in read(CACHE/'manifest.json'):
        group=out[row['split']]
        d=unpack(CACHE/f"{int(row['episode']):03}.pt")
        ix=d['ix'].numpy()
        y=d['target'].numpy()[:,:,21:23]>0
        group['episodes']+=1
        group['windows']+=len(ix)
        for i,label in enumerate(('left','right')):
            w,t=np.where(y[:,1:,i]!=y[:,:-1,i])
            edges=np.unique(ix[w]+t+1)
            group[label+'_events']+=len(edges)
            prefix=edges[:,None]-ix
            for k in range(4):
                group[label+f'_prefix_exact_{k}']+=int(np.any(prefix==k,axis=1).sum())
            for k in (4,16):
                seen=np.any((prefix>=0)&(prefix<k),axis=1)
                group[label+f'_represented_{k}']+=int(seen.sum())
                group[label+f'_none_in_episode_{k}']+=int(len(edges)>0 and not seen.any())
            group[label+'_at_minus_four']+=int(np.any(prefix==4,axis=1).sum())
            group[label+'_need_extra_starts_minus_2_and_0']+=len(np.setdiff1d((edges[:,None]-[2,0]).flatten(),ix))
    write('edge-coverage.json',dict(out))
    print(dict(out))

if __name__=='__main__':main()

