"""Episode-held-out goal-conditioned contact prediction from public wrist images.

Phase names are weak labels inferred from the ordering of sustained grasps.
Absolute tick, steps-to-close, object state and command history are excluded.
A one-hot task request selects the target pose head. The identity answer
comes from the wrist image alone; it cannot read the requested phase.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from intent_replace_cache import S,O,TIMES
from frontier_replace import FORM,Z

ROLES=('old','sponge','replacement')
SEEDS=(123,197)
torch.set_num_threads(2)

def state(w):
    tip=w[...,:3,3]-.21*w[...,:3,0]
    return np.concatenate([tip,w[...,:3,:2].reshape(*tip.shape[:-1],6)],axis=-1)


def tensor(images):
    im=torch.from_numpy(np.ascontiguousarray(images)).reshape(-1,1,96,128).float()
    return F.avg_pool2d((im-158.)/80.,4)


def data():
    rows=[]
    for path in sorted(S.glob('[0-9][0-9][0-9].npz')):
        for k,key in enumerate(('old','sponge','')):
            with np.load(S/(key+path.name)) as z:
                rows.append((z['im'],state(z['wrist']),z['delta'],int(z['ep']),bool(z['dev']),k))
    im,x,y,ep,dev,role=map(np.stack,zip(*rows))
    assert len(rows)==3*730
    train_ids=np.unique(ep[~dev])
    dev_ids=np.unique(ep[dev])
    assert len(train_ids)==686 and len(dev_ids)==44 and not np.intersect1d(train_ids,dev_ids).size
    # 8 time points for each view, newest is the observation before close.
    return tensor(im),torch.tensor(x.reshape(-1,9)).float(),torch.tensor(y.reshape(-1,3)).float(), *[
        torch.tensor(np.repeat(v,len(TIMES))) for v in (ep,dev,role)]


class Model(nn.Module):
    def __init__(self,camera):
        super().__init__()
        self.camera=camera
        if camera:
            self.image=nn.Sequential(nn.Conv2d(1,12,5,2,2),nn.SiLU(),
                 nn.Conv2d(12,20,3,2,1),nn.SiLU(),nn.Conv2d(20,20,3,2,1),nn.SiLU(),
                 nn.Flatten(),nn.Linear(20*3*4,64),nn.LayerNorm(64),nn.SiLU())
            self.identify=nn.Linear(64,3)
        self.offset=nn.Sequential(nn.Linear(9+3+64*camera,96),nn.LayerNorm(96),nn.SiLU(),
                                   nn.Linear(96,64),nn.SiLU(),nn.Linear(64,3))

    def forward(self,im,x,request):
        features=[x,F.one_hot(request,3).float()]
        logits=None
        if self.camera:
            view=self.image(im)
            logits=self.identify(view)
            features.append(view)
        return self.offset(torch.cat(features,1))*.03,logits


def fit(camera,seed,im,x,y,role):
    torch.manual_seed(seed)
    net=Model(camera)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003)
    for n in range(1050):
        if n in (700,950):
            optimizer.param_groups[0]['lr']*=.33
        i=torch.randint(len(y),(128,))
        pred,logits=net(im[i],x[i],role[i])
        loss=F.smooth_l1_loss(pred/.01,y[i]/.01)
        if camera:
            loss=loss+.25*F.cross_entropy(logits,role[i])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net.eval()


def stats(err):
    v=np.linalg.norm(err,axis=-1)*1000
    xy=np.linalg.norm(err[:,:2],axis=-1)*1000
    return dict(n=len(v),med_mm=round(float(np.median(v)),2),
                mean_mm=round(float(np.mean(v)),2),p90_mm=round(float(np.percentile(v,90)),2),
                xy_med_mm=round(float(np.median(xy)),2),
                z_med_mm=round(float(np.median(abs(err[:,2]))*1000),2))


def run():
    im,x,y,ep,dev,role=data()
    tr=~dev
    center=x[tr].mean(0)
    scale=x[tr].std(0).clamp_min(.01)
    norm=((x-center)/scale).clamp(-6,6)
    tim=torch.tensor(np.tile(TIMES,len(x)//len(TIMES)))
    mask=dev & (role==2)
    within=tim[mask].numpy()
    target=y[mask].numpy()
    hold=np.zeros_like(target)
    fixed=hold.copy()
    # Baseline assumes XY is already centered over the part. It reproduces
    # the nominal tip height, not the original camera-based base controller.
    fixed[:,2]=Z-.21*FORM[2,0]-x[mask,2].numpy()
    values={'hold':hold,'fixed_z':fixed}
    states=[]
    probs=[]
    for camera,name in ((False,'pose'),(True,'pose_camera')):
        outputs=[]
        training=[arr[tr] for arr in (im,norm,y,role)]
        for seed in SEEDS:
            net=fit(camera,seed,*training)
            with torch.inference_mode():
                pred,logits=net(im[dev],norm[dev],role[dev])
                outputs.append(pred[role[dev]==2].numpy())
                if camera:
                    probs.append(logits.softmax(1))
                    states.append(net.state_dict())
            print(name,seed,stats((outputs[-1]-target)[within<0]),flush=True)
        values[name]=np.mean(outputs,axis=0)
    # Independently ask what item the hand is approaching from the wrist view.
    predicted=torch.stack(probs).mean(0).argmax(1)
    cm=torch.bincount(role[dev]*3+predicted,minlength=9).reshape(3,3)
    result=dict(train_episodes=686,dev_episodes=44,times=TIMES.tolist(),roles=ROLES,
                camera_confusion_by_frame=cm.tolist(),
                dev_contact_confusion=torch.bincount((role[dev]*3+predicted)[tim[dev]==0],
                                                     minlength=9).reshape(3,3).tolist())
    for key,pred in values.items():
        err=pred-target
        result[key]=dict(approach=stats(err[within<0]),near=stats(err[(within>=-15)&(within<0)]),
                         contact=stats(err[within==0]),by_lead=[stats(err[within==t]) for t in TIMES])
    a,b=[np.linalg.norm(values[n]-target,axis=1).reshape(44,-1)[:,:-1].mean(1)
         for n in ('pose','pose_camera')]
    delta=1000*(b-a)
    boot=np.random.default_rng(278).choice(delta,(5000,len(delta))).mean(1)
    result['paired']=dict(camera_better_episodes=int((delta<0).sum()),mean_change_mm=float(delta.mean()),
                          bootstrap95_mean_change_mm=np.quantile(boot,[.025,.975]).tolist())
    result['dev_ids']=ep[dev].unique().tolist()
    result['label']='Late right closes inferred from demonstration order and lift. No physical success labels.'
    (O/'validation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    torch.save(dict(models=states,center=center,scale=scale,train_ids=ep[tr].unique()),O/'goals.pt')
    print('View confusion',cm.tolist(),result['paired'],flush=True)


if __name__=='__main__':
    run()

