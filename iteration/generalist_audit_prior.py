"""Matched, offline reference error if pose changes are assumed zero. Creates no policy."""
import torch
from pathlib import Path
from generalist_audit_v3 import TRACK,CACHE,read,write,unpack
from geometry import mat

def main():
    torch.set_num_threads(1)
    fields=['ix','target','context','edge']
    chunks=[]
    for row in read(CACHE/'manifest.json'):
        if row['split']!='dev':continue
        f=f"{int(row['episode']):03}.pt"
        z=unpack(CACHE/f)
        raw=unpack(TRACK/'dev'/f)
        assert raw['split']=='dev' and raw['action_hash']==row['action_hash'] and z['dev'].all()
        chunks.append([z[k][::10]for k in fields]+[raw['feedback'][z['ix'][::10]]])
    assert len(chunks)==49
    ix,y,x,edge,prev=[torch.cat(v) for v in zip(*chunks)]
    assert not prev[ix==0].count_nonzero() and len(ix)==1003
    xyz=prev[:,[0,1,2,7,8,9]].clone()
    xyz[ix==0]=x[ix==0,:6]
    rotation=mat(prev[:,:14].reshape(len(prev),2,7)[:,:,3:])[...,:2,:].flatten(1)
    rotation[ix==0]=x[ix==0,6:18]
    xyzerr=((y[:,:4,:6]-xyz[:,None]).reshape(len(ix),4,2,3)).norm(dim=-1)*1000
    rerr=(y[:,:4,6:18]-rotation[:,None]).abs()
    gerr=(y[:,:4,21:23]>0)!=(prev[:,None,14:16]<0)
    berror=(y[:,:4,18:21]-prev[:,None,16:19]).norm(dim=-1)
    results={}
    for name,ok in [('all',ix>=0),('start',ix==0),('drive',ix<=160),('transition',edge),('later',ix>=1000),('past_start',ix>0)]:
        avg=xyzerr[ok].mean((0,1)).tolist()
        results[name]=dict(n=int(ok.sum()),left_mm=avg[0],right_mm=avg[1],rotation_err=float(rerr[ok].mean()),
            grip_error=float(gerr[ok].float().mean()),mean_body_err=float(berror[ok].mean()))
    for name,values in read(Path('out/recheck/generalist-audit/dev-copy.json'))['slice'].items():
        assert abs(values['repeat_last_grip_error']-results[name]['grip_error'])<1.e-7
        assert abs(values['repeat_last_body_err']-results[name]['mean_body_err'])<1.e-7
    err=(y[:,:,:6]-xyz[:,None]).reshape(len(ix),16,2,3).norm(dim=-1)*1000
    results['horizon_mm']={str(h+1):err[:,h].mean(0).tolist() for h in (0,3,15)}
    target=y[:,:4,18:21]
    for name,mask in (('stationary',target.norm(dim=2)<1e-4),('moving',target.norm(dim=2)>.1)):
        e=(target-prev[:,None,16:19])[mask]
        results[name]=dict(n=len(e),planar_mps=float(e[:,:2].norm(dim=1).mean()),yaw_rps=float(e[:,2].abs().mean()))
    write('prior-reference.json',results)
    print(results['all'],results['transition'])
if __name__=='__main__':main()
