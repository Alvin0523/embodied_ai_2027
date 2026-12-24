"""Extra approach training examples to avoid selecting only near-static frames."""
import cache_views as cv
import torch, time,sys
from decoder_data import forward,base
dev=sys.argv[1] if len(sys.argv)>1 else 'cpu'
@torch.no_grad()
def run():
    policy,pre,post=cv.load(dev)
    policy.config.use_bf16=False
    net=policy._groot_model
    h=net.action_head
    pool=base/'features'
    pool.mkdir(exist_ok=True)
    saved={}
    def capture(k):
        def hook(_,inp,out):saved[k]=inp[0][:,-16:].cpu().clone()
        return hook
    h.action_decoder.layer1.register_forward_hook(capture('first'))
    h.action_decoder.layer2.register_forward_hook(capture('last'))
    files=sorted((cv.data/'data').glob('*/*.parquet'))
    for ep in [0,1,2,3,4,12,13,5,6,7,8,9,10,11,14,15]:
        f=files[ep]
        df=cv.pd.read_parquet(f)
        a=cv.np.stack(df.action)
        views={c.name:cv.av.open(str(c/f.parent.name/(f.stem+'.mp4'))) for c in sorted((cv.data/'videos').iterdir())}
        for i,t in enumerate([40,80,120,180],8):
            dest=pool/f'{ep:02d}-{i}.pt'
            if dest.exists():continue
            start=time.time()
            state=torch.tensor(df.iloc[t]['observation.state']).float()[None]
            b=pre({'task':[cv.task],'observation.state':state.clone(),**{k:cv.frame(v,t) for k,v in views.items()}})
            bi,ai=net.prepare_input(policy._filter_groot_inputs(b,include_action=False))
            bo=net.backbone(bi)
            features=h._encode_features(bo,ai)
            d=dict(emb=ai.embodiment_id,vl=features.backbone_features,sf=features.state_features,att=bo.backbone_attention_mask,image=bo.image_mask)
            z=forward(h,d,torch.zeros(1,16,132,device=dev),1)
            item={**saved,'zero':z.cpu()}
            assert all(torch.isfinite(x).all() for x in item.values())
            torch.save(dict(ep=ep,t=t,raw=state,action=torch.tensor(a[t:t+16])),cv.cache/dest.name)
            torch.save(item,dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
            print(dest,t,round(time.time()-start,2))
        for v in views.values():v.close()
if __name__=='__main__':run()
