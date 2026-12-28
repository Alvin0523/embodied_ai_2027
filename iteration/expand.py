"""GPU stage of the local sweep. Expand training to the whole demonstration."""
from pathlib import Path
from runtime_paths import root as runtime
import time,sys,json
import torch
import cache_views as cv
from decoder_data import forward
from fit_decoder import load_set,regress,predict,score
from geometry import fk,metrics
from gradient import train_decoder
from select_decoder import TRAIN,DEV

def choose_samples(actions,stride=30):
    changes=cv.np.where(cv.np.any(cv.np.diff(actions[:,14:16],axis=0)!=0,axis=1))[0]+1
    # Dense examples at contact and during the approach, with ordinary
    # full-task windows retained so the policy can learn what comes next.
    select=set(range(0,len(actions),stride))
    select.update(range(0,min(len(actions),int(changes[1])+30),10))
    select.update(int(t)+offset for t in changes for offset in [-20,-12,-8,-4,0,8,16])
    return sorted(t for t in select if 0<=t<=len(actions)-16)

@torch.no_grad()
def extract(folder,device='cuda',limit=None,episodes=None,*,roots=None,sampler=choose_samples,instruction=None):
    folder.mkdir(exist_ok=True,parents=True)
    policy,pre,_=cv.load(device)
    policy.config.use_bf16=False
    net=policy._groot_model
    h=net.action_head
    data={}
    def capture(k):
        def hook(_,inputs,out):data[k]=inputs[0][:,-16:].cpu().clone()
        return hook
    h.action_decoder.layer1.register_forward_hook(capture('first'))
    h.action_decoder.layer2.register_forward_hook(capture('last'))
    zero=torch.zeros(1,16,132,device=device)
    files=sorted((cv.data/'data').glob('*/*.parquet'))
    for ep in (TRAIN+DEV if episodes is None else episodes):
        f=files[ep] if roots is None else next((roots[ep]/'data').rglob('*.parquet'))
        video_dir=(cv.data if roots is None else roots[ep])/'videos'
        out=folder/f'{ep:02d}.pt'
        if out.exists():continue
        df=cv.pd.read_parquet(f)
        a=cv.np.stack(df.action)
        indices=sampler(a)[:limit]
        views={c.name:cv.av.open(str(c/f.parent.name/(f.stem+'.mp4'))) for c in sorted(video_dir.iterdir())}
        chunks=[]
        try:
            for j,t in enumerate(indices):
                state=torch.tensor(df.iloc[t]['observation.state']).float()[None]
                b=pre({'task':[instruction or cv.task],'observation.state':state.clone(),**{k:cv.frame(v,t) for k,v in views.items()}})
                bi,ai=net.prepare_input(policy._filter_groot_inputs(b,include_action=False))
                assert ai.embodiment_id.item()==10
                bo=net.backbone(bi)
                features=h._encode_features(bo,ai)
                d=dict(emb=ai.embodiment_id,vl=features.backbone_features,sf=features.state_features,att=bo.backbone_attention_mask,image=bo.image_mask)
                forward(h,d,zero,1)
                chunks.append(dict(**data,raw=state,y=torch.tensor(a[t:t+16])[None]))
                if (j+1)%25==0:print('GR00T feature extraction',ep,j+1,'/',len(indices))
        finally:
            for v in views.values():v.close()
        packed={k:torch.cat([s[k] for s in chunks]) for k in chunks[0]}
        packed['origin']=fk(packed.pop('raw'))
        assert all(torch.isfinite(x).all() for x in packed.values())
        torch.save(packed,out.with_suffix('.tmp'))
        out.with_suffix('.tmp').replace(out)
        print('Saved',out,len(indices))
def read(folder,eps):
    parts=[torch.load(folder/f'{ep:02d}.pt',weights_only=True) for ep in eps]
    return {k:torch.cat([s[k] for s in parts]) for k in parts[0]}
def fit(folder,dest,device='cuda',steps=1500):
    tr,dev=read(folder,TRAIN),read(folder,DEV)
    opening=load_set(DEV,range(12))
    rank=[]
    def submit(m,label):
        m.update(train_episodes=TRAIN,dev_episodes=DEV)
        row=dict(name=label)
        for key,s in [('opening',opening),('all',dev)]:
            row[key]=metrics(predict(m,s),s['y'])
        row['cost']=(score(row['opening'])+score(row['all']))/2
        torch.save(m,dest/(label+'.pt'))
        rank.append(row)
        print(label,row['cost'])
    for layer in ['first','last']:
        for alpha in [.001,.01,.1,1.]:
            submit(regress(tr,layer,'relative6',alpha),f'ridge-{layer}-{alpha}')
    submit(train_decoder(tr,dev,steps,device),'adamw')
    rank.sort(key=lambda x:x['cost'])
    (dest/'training.json').write_text(json.dumps(rank,indent=2))
    print('Best expanded decoder',rank[0]['name'])
if __name__=='__main__':
    dest=Path(sys.argv[1])
    folder=(runtime/'dense-v1')
    extract(folder)
    torch.cuda.empty_cache()
    fit(folder,dest)
