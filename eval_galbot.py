import sys,os
from pathlib import Path
import numpy as np, torch, pandas as pd, av
import train_galbot
from lerobot.policies.groot.modeling_groot import GrootPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
data=Path("pilot/batch1_16")
pointer=Path("pilot/latest-checkpoint")
ck=os.environ.get("ECM_CHECKPOINT") or (
    pointer.read_text().strip() if pointer.exists()
    else "pilot/batch-1798019723/checkpoints/001000/pretrained_model"
)
task=pd.read_parquet(data/"meta/tasks.parquet").index[0]
def load(device):
    torch.manual_seed(42)
    cfg=PreTrainedConfig.from_pretrained(ck)
    cfg.device=device
    policy=GrootPolicy.from_pretrained(ck,config=cfg).eval()
    pre,post=make_pre_post_processors(cfg,pretrained_path=ck,preprocessor_overrides={
        "device_processor":{"device":device},"groot_n1_7_vlm_encode_v1":{"device":device}})
    return policy,pre,post

@torch.inference_mode()
def predict(model,obs):
    policy,pre,post=model
    batch={"task":[task],"observation.state":torch.tensor(obs["joint_pos"]).float()[None]}
    for k,x in obs.items():
        if k.endswith("_rgb"):
            batch["observation.images."+k]=torch.tensor(x).permute(2,0,1)[None]/255.
    a=policy.predict_action_chunk(pre(batch))
    result=torch.stack([post(x[None]).reshape(-1) for x in a[0]]).cpu().float().numpy()
    if result.shape!=(16,20) or not np.isfinite(result).all():
        raise ValueError("Invalid predictions")
    return result

def offline():
    model=load("cpu")
    errors=[]
    for f in sorted((data/"data").glob("*/*.parquet"))[:4]:
        df=pd.read_parquet(f)
        obs={"joint_pos":df.iloc[0]["observation.state"]}
        for cam in (data/"videos").iterdir():
            with av.open(str(cam/f.parent.name/f.name.replace(".parquet",".mp4"))) as v:
                obs[cam.name.split(".")[-1]]=next(v.decode(video=0)).to_ndarray(format="rgb24")
        a=predict(model,obs)
        y=np.stack(df.action[:16])
        e=np.linalg.norm((a-y)[:,[0,1,2,7,8,9]].reshape(-1,3),axis=1)
        errors.extend(e)
        print(f.name,"mean hand target error cm",100*e.mean(),"cumulative",100*np.mean(errors),flush=True)

if __name__=="__main__":
    offline()
