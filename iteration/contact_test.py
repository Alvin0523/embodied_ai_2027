"""Compare two wrist representations with the same GR00T features, data and budget."""
from lid_specialist import root,rows,task,folder,ck,extract,read,samples,train_decoder,predict,metrics,Path,torch,json,sys
from policy import Policy
from benchmark import run
import numpy as np
def dense(actions):
    return list(range(0,max(samples(actions))+1,2))
if __name__=='__main__':
    idx=int(sys.argv[1])
    mode=['relative6','absolute6','absolute6'][idx]
    dest=root/f'contact-{idx}'
    dest.mkdir()
    if idx==0:
        extract(dest/'features',episodes=[1],roots=[Path('pilot/data',r['path']) for r in rows],sampler=dense,instruction=task)
    if idx<2:
        data=read(root/'contact-0/features',[1])
        # Within-demo diagnostic only. Adjacent windows overlap.
        mask=torch.arange(len(data['y']))%5==0
        tr,dev=({k:v[m] for k,v in data.items()} for m in (~mask,mask))
        ids=[1]
    else:
        ids=list(range(48))
        tr,dev=read(folder,ids),read(folder,range(48,56))
    model=train_decoder(tr,dev,4000,'cuda',mode=mode)
    model.update(instruction=task,checkpoint=ck,train_episodes=ids)
    torch.save(model,dest/'decoder.pt')
    report=dict(mode=mode,train=ids,seed=27,checkpoint=ck,steps=model['steps'],dev=metrics(predict(model,dev),dev['y']))
    (dest/'fit.json').write_text(json.dumps(report,indent=2))
    print(report)
    policy=Policy(dest/'decoder.pt','cuda')
    result=run(policy,dest/'preview',8,1500,rate=50)
    if result['points']['1b_lid_stable_open'] and not result['complete']:
        run(policy,dest/'full',8,45000,rate=50)
