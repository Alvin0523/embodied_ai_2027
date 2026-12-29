"""Does a different text instruction reach the image tokens used for compact controllers?"""
from joint_features import Whole,task,CAMS,J,torch
from front_data import projection,visual
from inside_data import features
from progress_watch import O,atomic
from pathlib import Path
import csv,numpy as np,json
import joint_features
OPEN='Face the chamber. Place the left gripper on the left lid handle and the right gripper on the right handle. Lift the lid and keep it open.'
PICK='Keep the lid open. Reach into the chamber with the right gripper and lift the original part inside.'
@torch.inference_mode()
def compare():
    model=Whole();pr=projection().cuda()
    cases=[]
    eps=[int(r['episode']) for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split']=='dev'][:4]
    for ep in eps:
        with np.load(J/'frames'/f'{ep:03d}.npz') as z:
            t=z['ix'];g=int(z['g'])
            sel=[int(np.argmin(abs(t-x))) for x in [0,180,g-100,g]]
            raw=torch.tensor(z['raw'][sel])
            ims={c:z[c][sel] for c in CAMS}
        outputs=[]
        for prompt in (task,OPEN,PICK,task):
            joint_features.task=prompt
            r=model.build(ims,raw)
            vl,mask=r['vl'],r['image'].bool()
            img=vl[mask].reshape(len(sel),192,2048)
            txt=torch.stack([v[m][-1] for v,m in zip(vl,r['att'].bool() & ~mask)])
            outputs.append([img.float(),visual(vl,mask,pr),features(vl,mask,pr),txt.float()])
        for i,name in enumerate(['open','pick','repeat'],1):
            row={'episode':ep,'instruction':name,'frames':t[sel].tolist()}
            for k,u,v in zip(['image','approach','inside','text'],outputs[0],outputs[i]):
                row[k]=dict(max_abs=float((u-v).abs().max()),mean_abs=float((u-v).abs().mean()))
            cases.append(row);print(row,flush=True)
    atomic(O/'GalBot-prompt-test.json',json.dumps(dict(original=task,opening=OPEN,pickup=PICK,cases=cases),indent=2))
if __name__=='__main__':compare()
