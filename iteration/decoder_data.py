"""Capture inputs of the native GR00T decoder from frozen multimodal features."""
from pathlib import Path
from types import SimpleNamespace
import time,sys
import torch
from eval_galbot import load
from runtime_paths import root as base
def forward(h,d,noise,steps):
    h.num_inference_timesteps=steps
    h.action_horizon=noise.shape[1]
    return h.get_action_with_features(d['vl'],d['sf'],d['emb'],SimpleNamespace(
        backbone_attention_mask=d['att'],image_mask=d['image']),{},noise=noise).action_pred[:,:16,:20]
@torch.no_grad()
def run(device):
    net,_,post=load(device)
    net.config.use_bf16=False
    h=net._groot_model.action_head
    pool=base/'features'
    pool.mkdir(exist_ok=True)
    def hook(_,inp,out):
        saved['last']=inp[0][:,-16:].detach().cpu().clone()
    def first(_,inp,out):
        saved['first']=inp[0][:,-16:].detach().cpu().clone()
    saved={}
    hook1=h.action_decoder.layer2.register_forward_hook(hook)
    hook2=h.action_decoder.layer1.register_forward_hook(first)
    for ep in [0,12,1,13,2,3,4,5,6,7,8,9,10,11,14,15]:
        for i in range(8):
            name=f'{ep:02d}-{i}.pt'
            dest=pool/name
            if dest.exists():continue
            f=base/'cache'/name
            for _ in range(180):
                if f.exists():break
                time.sleep(1)
            d=torch.load(f,map_location=device,weights_only=True)
            start=time.time()
            noise=torch.zeros(1,16,132,device=device)
            z=forward(h,d,noise,1)
            item={**saved,'zero':z.cpu()}
            if ep in (12,10,11,14,15):
                # Paired seeds for native and matched 16-step inference.
                n=torch.randn((1,40,132),generator=torch.Generator().manual_seed(100*ep+i)).to(device)
                for key,x in [('original',n),('matched',n[:,:16]),('zero4',noise)]:
                    y=forward(h,d,x,4)
                    item[key]=torch.stack([post(a[None]).reshape(-1).cpu() for a in y[0]])
            assert all(torch.isfinite(x).all() for x in item.values())
            torch.save(item,dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
            print(name,round(time.time()-start,2),'seconds')
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'cpu')
