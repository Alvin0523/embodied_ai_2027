from act_compare import Agent,root,i,dest,ck,json
from lid_specialist import read,train_decoder,metrics,predict,torch
import gc
source=root/'after-77585/parts'
objective=['mse','huber','delta'][i%3]
seed=[27,42][i//3]
instruction=torch.load(source/'v4/decoder.pt',weights_only=True)['instruction']
print('Training extraction decoder',objective,seed)
tr=read(source/'features',range(48))
dev=read(source/'features',range(48,56))
m=train_decoder(tr,dev,6000,'cuda',mode='absolute6',objective=objective,seed=seed)
m.update(instruction=instruction,checkpoint=ck,train_episodes=list(range(48)),seed=seed,objective=objective)
torch.save(m,dest/'decoder.pt')
report=dict(objective=objective,seed=seed,checkpoint=ck,steps=m['steps'],dev=metrics(predict(m,dev),dev['y']))
(dest/'fit.json').write_text(json.dumps(report,indent=2))
print(report)
del tr,dev,m
gc.collect()
torch.cuda.empty_cache()
agent=Agent(dest/'decoder.pt','cuda')
results=[agent.trial(dest/f'preview-{j}',4,.7,3000) for j in range(8)]
stable=sum(t['points']['1b_lid_stable_open'] for t in results)
if stable>=2 or any(t['points']['2_part_lifted_1cm'] for t in results):
    agent.trial(dest/'full',4,.7,45000)
