"""Capture first-close windows, fit with development selection and report unseen episodes."""
from pathlib import Path
import json, os, sys
import numpy as np
import torch
from expand import extract, read
from geometry import metrics
from fit_decoder import predict, score, regress
from gradient import train_decoder
from eval_galbot import ck

task='Approach the chamber, grasp the lid handle with the right gripper, and lift the lid until it stays open.'
root=Path(os.environ['LID_ROOT'])
folder=root/'features'
rows=json.loads(Path('pilot/expanded-audit.json').read_text())
assert len(rows)==64 and len(set(x['path'] for x in rows))==64

def samples(actions):
    edges=np.where(np.diff(actions[:,15]<0))[0]+1
    g,r=next((a,b) for a,b in zip(edges[::2],edges[1::2]) if b-a>=30)
    assert actions[0,15]>=0
    inds=set(range(0,r+24,12))
    inds.update(range(max(0,g-36),min(g+36,r),3))
    inds.update(range(max(0,r-30),r+15,4))
    return sorted(t for t in inds if t+16<=len(actions))

def fit():
    tr,dev=[read(folder,[r['episode'] for r in rows if r['split']==split]) for split in ('train','dev')]
    ranking=[]
    def save(name,m):
        val=metrics(predict(m,dev),dev['y'])
        m.update(instruction=task,checkpoint=ck)
        torch.save(m,root/(name+'.pt'))
        ranking.append(dict(name=name,dev=val,loss=score(val)))
        print(name,val,flush=True)
    for layer in ['first','last']:
        for alpha in [.001,.01,.1,1.]:
            save(f'ridge-{layer}-{alpha}',regress(tr,layer,'relative6',alpha))
    save('adamw',train_decoder(tr,dev,2000,'cuda'))
    ranking.sort(key=lambda x:x['loss'])
    test=read(folder,[r['episode'] for r in rows if r['split']=='test'])
    for row in [ranking[0]]:
        m=torch.load(root/(row['name']+'.pt'),weights_only=True)
        row['test']=metrics(predict(m,test),test['y'])
    (root/'ranking.json').write_text(json.dumps(ranking,indent=2))
    print('Winner',ranking[0])

if __name__=='__main__':
    if sys.argv[1]=='extract':
        roots=[Path('pilot/data',r['path']) for r in rows]
        extract(folder,episodes=range(int(sys.argv[2]),len(rows),3),roots=roots,sampler=samples,instruction=task)
    elif sys.argv[1]=='fit':
        fit()
    elif sys.argv[1]=='preview':
        from benchmark import run
        from policy import Policy
        rank=json.loads((root/'ranking.json').read_text())
        name=rank[0]['name']
        prefix=int(sys.argv[2])
        model=Policy(root/(name+'.pt'),'cuda')
        rate=int(os.environ.get('ACTION_RATE','30'))
        suffix='' if rate==30 else f'-{rate}hz'
        result=run(model,root/f'preview-{prefix}{suffix}',prefix,3000,rate=rate)
        if result['points']['1b_lid_stable_open'] and not result['complete']:
            run(model,root/f'full-{prefix}{suffix}',prefix,45000,rate=rate)
