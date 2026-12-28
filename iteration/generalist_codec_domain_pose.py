"""Unmodified reset observations and geometric support for the RGB domain audit."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from generalist_codec_audit import ROOT,train_rows,save
from generalist_codec_domain import demo,archive
from generalist_codec_domain_native import packet,cached,norm
from generalist_data import J
from geometry import fk,mat
from ground_data import CAMS

def support():
    src=json.loads((ROOT/'domain.json').read_text())
    summary={}
    for row in src['records']:
        k=row['key']
        if row['group'] in ('train','dev'):
            frames=demo(k)
            pose=None
        else:
            frames=archive(Path(k))
            z=np.load(Path(k)/'robot.npz')
            q,p,r=[torch.tensor(z[name][:1],dtype=torch.float64) for name in ('q','p','r')]
            T=fk(q)[:,0,0].double()
            R=(mat(r[:,0])*q.new_tensor([1.,-1.,-1.]))@T[:,:3,:3].transpose(-1,-2)
            base=p[:,0]-(R@T[:,:3,3:4]).squeeze(-1)
            pose=[float(base[0,0]),float(base[0,1]),float(torch.atan2(R[0,1,0],R[0,0,0]).rad2deg())]
        frame=frames[CAMS[0]][0].astype('f')
        # Broad achromatic table surface near the image center, above the mobile platform.
        white=(frame.min(2)>186)&(frame.max(2)-frame.min(2)<17)
        edge=np.median((white[:470,263:383]*np.arange(470)[:,None]).max(0))
        right=np.median((white[242:270,:520]*np.arange(520)[None,:]).max(1))
        item=summary.setdefault(row['group'],dict(edge=[],right=[],pose=[],ids=[]))
        item['edge'].append(float(edge));item['right'].append(float(right));item['ids'].append(k)
        if pose is not None:item['pose'].append(pose)
    for key,item in summary.items():
        item['ranges']={k:np.percentile(item[k],[0,50,100],axis=0) for k in ('edge','right','pose') if item[k]}
        print('SUPPORT',key,item['ranges'],flush=True)
    return summary

def features():
    native=torch.load(ROOT/'domain-native.pt',weights_only=True,map_location='cpu')
    q=norm(torch.stack([native[k].flatten(1) for k in ['1','2']]))
    group={}
    for r in train_rows():
        i=int(r['episode'])
        z=torch.load(J/f'{i:03}.pt',mmap=True,weights_only=True,map_location='cpu')
        x=norm(packet(z).flatten(1))
        sim=(q*x).sum(-1)
        tag='zero' if not z['raw'][0].any() else 'nonzero-batch-'+r['batch']
        group.setdefault(tag,[]).append([i,sim])
    result={}
    for key,vals in group.items():
        ids=np.asarray([i for i,_ in vals])
        scores=torch.stack([v for _,v in vals])
        high,loc=scores.max(0)
        result[key]=dict(episodes=len(ids),max_cos=high,nearest=ids[loc.numpy()],mean_cos=scores.mean(0))
        print('FEATURE',key,high,ids[loc.numpy()],flush=True)
    return result
def main():
    torch.set_num_threads(1)
    summary=support()
    save('domain-geometry.json',dict(groups=summary,note='Diagnostic achromatic table pixel spans only, not real-world scene coordinates. Position and yaw from public wrist pose in archived observations.'))
    save('domain-all.json',dict(groups=features(),queries=['94740/1','94740/2']))
if __name__=='__main__':main()
