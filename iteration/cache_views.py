"""Cache frozen GR00T N1.7 representations at reset, approach, grasp and release."""
from pathlib import Path
import time,sys,os
import torch, av, pandas as pd,numpy as np
from eval_galbot import load,task,data
from runtime_paths import root as runtime
cache=runtime/"cache"
def frame(v,t):
    st=v.streams.video[0]
    v.seek(int(t/(30*st.time_base)),stream=st,backward=True)
    for x in v.decode(video=0):
        idx=round(float(x.pts*st.time_base)*30)
        if idx==t:return torch.from_numpy(x.to_ndarray(format='rgb24')).permute(2,0,1)[None]/255.
        if idx>t:break
    raise ValueError((t,idx))
def anchors(a):
    g,r=(np.where(np.diff(a[:,15]))[0]+1)[:2]
    return [0,int(g*.45),int(g-50),int(g-8),int(g+12),int((g+r)//2),int(r-8),int(r+12)]
@torch.no_grad()
def run():
    device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
    print('Loading GR00T N1.7',device)
    policy,pre,post=load(device)
    policy.config.use_bf16=False
    net=policy._groot_model
    print('Loaded',net.dtype,net.config.action_horizon)
    files=sorted((data/'data').glob('*/*.parquet'))
    for ep in [0,12,1,13,2,3,4,5,6,7,8,9,10,11,14,15]:
        f=files[ep]
        df=pd.read_parquet(f)
        a=np.stack(df.action)
        assert len(df.episode_index.unique())==1
        views={c.name:av.open(str(c/f.parent.name/(f.stem+'.mp4'))) for c in sorted((data/'videos').iterdir())}
        for i,t in enumerate(anchors(a)):
            dest=cache/f'{ep:02d}-{i}.pt'
            if dest.exists():continue
            start=time.time()
            state=torch.tensor(df.iloc[t]['observation.state']).float()[None]
            batch={'task':[task],'observation.state':state.clone(),**{k:frame(v,t) for k,v in views.items()}}
            b=pre(batch)
            bi,ai=net.prepare_input(policy._filter_groot_inputs(b,include_action=False))
            bo=net.backbone(bi)
            features=net.action_head._encode_features(bo,ai)
            payload=dict(ep=ep,t=int(t),raw=state,action=torch.tensor(a[t:t+16]),emb=ai.embodiment_id.cpu(),vl=features.backbone_features.cpu(),sf=features.state_features.cpu(),att=bo.backbone_attention_mask.cpu(),image=bo.image_mask.cpu())
            assert payload['emb'].item()==10 and torch.isfinite(payload['vl']).all()
            torch.save(payload,dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
            print(dest,t,payload['vl'].shape,round(time.time()-start,2),'seconds')
        for v in views.values():v.close()
if __name__=='__main__':run()
