"""Estimate rounding in local-rotation labels from casting 3x3 products to BF16."""
from generalist_audit import read,write
from generalist_audit_v3 import TRACK,CACHE,unpack
from generalist_pose_codec import rot,refs,rows
import torch

def main():
    torch.set_num_threads(1)
    data=[]
    for r in read(CACHE/'manifest.json'):
        if r['split']!='dev':continue
        name=f"{int(r['episode']):03d}.pt"
        d=unpack(CACHE/name)
        prev=unpack(TRACK/'dev'/name)['feedback'][d['ix']]
        assert d['dev'].all() and not prev[0].any()
        data.append((d['context'],prev,d['target']))
    x,previous,y=map(torch.cat,zip(*data))
    assert len(x)==9798
    _,r,_,v=refs(x,previous)
    stats=unpack(TRACK/'poses.pt')
    target=rot(y[:,:,6:18])
    details=dict(windows=len(x),limits='CPU arithmetic simulation of BF16 rounding with FP32 accumulation. Individual GPU kernels may round differently.')
    for name,left,right,scale in [('previous',v[:,None],target,stats['cmds'][None,:,6:]),
        ('measured',r[:,None],target,stats['meass'][None,:,6:]),
        ('feedback',r,v,stats['ps'][None,8:])]:
        a=left.transpose(-2,-1)
        truth=rows(a@right)
        # Simulate only the matrix product. All other operations remain float32.
        rounded=rows((a.bfloat16().float()@right.bfloat16().float()).bfloat16().float())
        error=(rounded-truth).abs()
        normalized=error/scale
        peak=normalized.amax(-1)
        relative=rot(rounded).transpose(-1,-2)@rot(truth)
        phi=torch.rad2deg(torch.acos(((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)))
        q=lambda x:torch.quantile(x.flatten(),torch.tensor([.5,.9,.99,1.])).tolist()
        details[name]=dict(max_abs=float(error.max()),normalized_abs_peak_q50_90_99_100=q(peak),
              normalized_abs_rms=float(normalized.square().mean().sqrt()),
              fraction_above_one=float((peak>1).float().mean()),angle_deg_q50_90_99_100=q(phi))
        print(name,'q',q(peak),'rms',details[name]['normalized_abs_rms'],'degrees',q(phi))
    write('rotation-precision.json',details)
if __name__=='__main__':main()

