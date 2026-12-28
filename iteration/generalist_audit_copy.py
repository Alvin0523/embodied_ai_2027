"""Estimate the burden of copying in the recorded development metrics. Offline calculations only."""
from generalist_audit_draws import CACHE,unpack,write,read
from pathlib import Path
import torch

def stats(y,ix,edge,x,prev):
    out={}
    for name,c in [('all',ix>=0),('start',ix==0),('drive',ix<=160),('transition',edge),('later',ix>=1000)]:
        p=y[c,:4]
        hand=(p[:,:,:6]-x[c,None,:6]).reshape(len(p),4,2,3).norm(dim=-1).mean((0,1))*1000
        delta=(p[:,:,18:21]-x[c,None,95:98]).norm(dim=-1)
        direction=p[:,:,21:23]>0
        grip=direction!=prev[c][:,None,:]
        right_transition=grip[:,:,1].any(dim=1)
        left_transition=grip[:,:,0].any(dim=1)
        out[name]=dict(n=len(p),stationary_left_mm=float(hand[0]),stationary_right_mm=float(hand[1]),
           stationary_body_err=float(p[:,:,18:21].norm(dim=-1).mean()),
           repeat_last_body_err=float(delta.mean()),repeat_last_grip_error=float(grip.float().mean()),
           repeat_right_grip_error=float(grip[:,:,1].float().mean()),repeat_left_grip_error=float(grip[:,:,0].float().mean()),
           right_edge_in_prefix=int(right_transition.sum()),left_edge_in_prefix=int(left_transition.sum()))
    return out


def main():
    torch.set_num_threads(1)
    chunks=[]
    for r in read(CACHE/'manifest.json'):
        if r['split']!='dev':continue
        i=int(r['episode'])
        src=unpack(CACHE/f'{i:03}.pt')
        old=unpack(Path('out/joint-pilot/features')/f'{i:03}.pt')
        assert torch.equal(src['ix'],old['ix'])
        prev=old['prev'][:,14:16]<0
        prev[0,:]=False
        chunks.append([src[k] for k in ('target','ix','edge','context')]+[prev])
    assert len(chunks)==49
    out={}
    for label,stride in [('full',1),('slice',10)]:
        out[label]=stats(*[torch.cat([v[::stride] for v in stack]) for stack in zip(*chunks)])
    assert out['full']['all']['n']==9798 and out['slice']['all']['n']==1003
    write('dev-copy.json',out)
    print(out['slice']['all'],out['slice']['transition'])

if __name__=='__main__':main()

