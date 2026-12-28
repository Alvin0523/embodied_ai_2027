"""Fit a GR00T continuation with matched opening cohorts and training-only metric labels.
No other inference code is needed. The checkpoint uses generalist_spatial.Model unchanged.
"""
from generalist_fit import (Path,ROOT,torch,time,os,json,math,hashlib,read,atomic,allowed,
    checksum,step,check_grad,save,select,manifest,unpack)
import numpy as np
from generalist_opening_starts import BANK,OPEN,LEADS,sha
from generalist_trajectory_data import pack,load
from generalist_spatial_train import Expert as Warm,attach,observers
from night_generalist_spatial_fit import optimizer,checks
from torch import nn
from torch.nn import functional as F

def cache():
    index=read(BANK/'index.json')
    assert index['split']=='train' and index['episodes']==802 and index['measured']==216
    assert tuple(index['leads'])==LEADS and index['source_queries']==366173
    for f,h in index['files'].items():assert sha(Path(f))==h
    ds={};off=0
    for rec in index['parts']:
        path=Path(rec['path'])
        assert path.parent==BANK and sha(path)==rec['sha256']
        v=load(path);n=len(v['ix'])
        assert n==rec['n'] and sorted(v['episode'].unique().tolist())==sorted(rec['episodes'])
        for key,t in v.items():
            if key not in ds:ds[key]=torch.empty((index['n'],*t.shape[1:]),dtype=t.dtype,device='cuda')
            assert len(t)==n and t.dtype==ds[key].dtype
            ds[key][off:off+n].copy_(t)
        off+=n
        del v
    assert off==index['n'] and int(ds['keep'].sum())==12832
    return ds

def matched(ds,spec,device='cuda'):
    rng=np.random.default_rng(spec['seed']+751)
    n=spec['steps']
    meta={k:ds[k].cpu().numpy() for k in ('episode','ix','keep','early','near','exact','style')}
    ep=meta['episode'];all_ids=np.unique(ep)
    assert len(all_ids)==802 and len(np.unique(ep[meta['early']]))==637
    # Each complete retention pass visits all 16 samples per episode once.
    def balanced(rows,n):
        return np.concatenate([rng.permutation(rows) for _ in range((n-1)//len(rows)+1)])[:n]
    keep=np.flatnonzero(meta['keep'])
    a=balanced(keep,12*n).reshape(n,12)
    mode=spec['cohort']
    pools={}
    if mode=='uniform':
        b=balanced(keep,12*n).reshape(n,12)
    else:
        # Equal demonstration counts and the same 1:2 measured/estimated
        # proportions for all groups, with different identities per repeat.
        base=meta['near'].copy()
        if mode!='mixed':base &= meta['style']=={'left':0,'far':1,'near':2}[mode]
        exact=np.unique(ep[base & meta['exact']])
        inferred=np.unique(ep[base & ~meta['exact']])
        assert len(exact)>=26 and len(inferred)>=52,(len(exact),len(inferred))
        chosen=np.concatenate([rng.choice(exact,26,replace=False),rng.choice(inferred,52,replace=False)])
        pools['episodes']=chosen.tolist()
        def draw(mask):
            ids=balanced(chosen,n*6)
            out=np.empty(n*6,dtype=np.int64)
            for i in chosen:
                pos=np.flatnonzero(ids==i)
                src=np.flatnonzero(mask & (ep==i))
                assert len(src)
                out[pos]=balanced(src,len(pos))
            return out.reshape(n,6)
        b=np.concatenate([draw(meta['early']),draw(meta['near'])],axis=1)
        assert len(np.unique(ep[b]))==78
    # Each half has exactly six zero-noise anchored calls and six ordinary flow calls.
    plan=np.concatenate((a,b),axis=1)
    order=np.random.default_rng(spec['seed']+860).random((n,2,12)).argsort(-1)
    plan=np.take_along_axis(plan.reshape(n,2,12),order,-1).reshape(n,24)
    assert len(np.unique(ep[plan]))==802
    def signature(x):
        return hashlib.sha256(np.stack([ep[x],meta['ix'][x]],-1).astype('<i8').tobytes()).hexdigest()
    return torch.as_tensor(plan,device=device),dict(draw=signature(plan),keep_draw=signature(plan[:,:12]),
        focus=pools,opening_examples=int(meta['early'][plan].sum()),near_examples=int(meta['near'][plan].sum()),
        measured_examples=int(meta['exact'][plan].sum()))

class Learner(Warm):
    def auxiliary(self):
        s=load(OPEN/'stats.pt')
        self.center=s['pad_mean'].float().cuda()
        self.scale=s['pad_std'].float().cuda().clamp_min(.025)
        self.metric=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,192),nn.SiLU(),nn.Linear(192,6)).cuda()
        assert self.center.shape==self.scale.shape==(2,3)
    def loss(self,d):
        # The head reads the same GR00T hidden sequence that predicts actions.
        # No actual future pose, scene geometry or mode is an input. No hooks
        # survive this call. This fitting-only head is not serialized.
        features=[]
        def retain(module,inputs):
            features.append(inputs[0][:,-16:])
        h=self.h.action_decoder.register_forward_pre_hook(retain)
        try:loss,geo=super().loss(d)
        finally:h.remove()
        assert len(features)==1 and features[0].shape==(len(d['ix']),16,1024)
        x=features[0]
        assert LEADS==(0,4,8,12,15,48)
        v=torch.cat([x[:,::4],x[:,-1:],x.mean(1,keepdim=True)],1)
        raw=self.metric(v).float().reshape(len(x),6,2,3)
        gap=raw*self.scale+self.center
        # Validity denotes measured approach examples only. Give each valid
        # hand and future time one vote regardless of the initiating style.
        mask=d['gap_mask'].float()
        err=F.smooth_l1_loss(gap/.08,d['gap']/.08,reduction='none').mean(-1)
        metric=(err*mask).sum()/mask.sum().clamp_min(1)
        self.diagnostic=torch.stack([metric.detach(),mask.sum()])
        return loss+self.spec['relative_loss']*metric,geo

def main():
    root=Path('out/recheck')/os.environ['ECM_EXPERIMENT']
    assert allowed(root) and allowed(ROOT)
    spec=read(root/'plan.json')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    dest=root/os.environ['SLURM_ARRAY_JOB_ID']/os.environ['SLURM_ARRAY_TASK_ID']
    dest.mkdir(parents=True)
    torch.set_num_threads(3)
    for f,h in spec['files'].items():assert sha(Path(f))==h,f
    print('GPU',torch.cuda.get_device_name(),spec['name'],flush=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(spec['seed'])
    old=unpack(Path(spec['warm']))
    assert old['info']['episodes']==802 and old['info']['windows']==366173
    for k,v in old['spec'].items():
        if k not in ['seed','files','name','agreement','examples','expected_draw','switches','measured_windows']:
            assert spec[k]==v,k
    m=Learner(old['spec'])
    m.load(old)
    m.spec=spec
    del old
    torch.manual_seed(spec['seed'])
    m.auxiliary()
    opt,params,rates=optimizer(m)
    metric_params=list(m.metric.parameters())
    opt.add_param_group(dict(params=metric_params,lr=4.e-4,weight_decay=.01))
    params+=metric_params
    rates=[r*spec['multiplier'] for r in rates]+[4.e-4]
    rows=manifest()
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='dev']
    assert len(tr)==802 and len(va)==49
    start=time.time()
    ds=cache()
    obs=attach(ds,tr,spec['files'])
    assert obs==spec['subset_measured'] and len(ds['ix'])==spec['subset_windows']
    batches,receipt=matched(ds,spec)
    assert receipt['draw']==spec['expected_draw'] and receipt['keep_draw']==spec['expected_keep']
    print('loaded',len(ds['ix']),receipt['draw'],round(time.time()-start,1),flush=True)
    observer=observers()
    steps=spec['steps']
    gr=torch.Generator().manual_seed(spec['seed']+29803)
    extra=torch.randint(2048,(steps,2),generator=gr).cuda()
    dscheck=pack(va,[],dev=True,thin=10)
    torch.manual_seed(spec['seed'])
    m.cue.train();runs=[];diag=[]
    for k,idx in enumerate(batches):
        frac=k/steps
        mult=min(1.,.12+frac/.07)*(.12+.88*(1+math.cos(math.pi*frac))*.5)
        for pg,r in zip(opt.param_groups,rates):pg['lr']=r*mult
        d=select(ds,idx)
        d['adjacent']=torch.tensor(False,device='cuda')
        d['aug']=select(observer,extra[k])
        if k==0:
            m.cue.eval()
            with torch.inference_mode():
                public={j:d[j] for j in ('vl','image','att','state','context','feedback')}
                first=m.predict_raw(public)
                assert torch.equal(first,m.predict_raw(d)) and torch.isfinite(first).all()
            m.cue.train()
        r=step(m,d,opt,params)
        if k==0:check_grad(m)
        if k<8 and spec['relative_loss'] and m.diagnostic[1]>0:
            assert m.metric[-1].weight.grad.abs().max()>0
        runs.append(r);diag.append(m.diagnostic)
        if k==0 or (k+1)%200==0:
            assert allowed(root) and allowed(ROOT)
            print('update',k+1,'loss aux norm',torch.stack(runs[-100:]).mean(0).tolist(),
                  'gap',torch.stack(diag[-100:]).mean(0).tolist(),'elapsed',round(time.time()-start,1),
                  'peak GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
    assert torch.stack(diag)[:,1].sum()>0
    info=dict(study='fit',name=spec['name'],source=spec['source'],epochs_completed=1,shards=1,shards_done=1,
        step=steps,episodes=802,windows=len(ds['ix']),examples=steps*24,observer_windows=obs,pairs=0,
        switches=int(ds['edge'][batches.flatten()].bool().sum()),warm=spec['warm'],source_windows=366173,
        seconds=round(time.time()-start,1),avg_loss_aux_norm=torch.stack(runs).mean(0).tolist(),
        gap_first_last=[torch.stack(v).mean(0).tolist() for v in (diag[:100],diag[-100:])],**receipt)
    m.cue.eval()
    info['dev']=checks(m,dscheck)
    name='epoch-1-shard-12'
    info['checkpoints']=[name]
    save(m,dest,name,info)
    checkpoint=unpack(dest/(name+'.pt'))
    last=select(dscheck,torch.arange(16,device='cuda'))
    before=m.predict_raw(last)
    m.load(checkpoint)
    assert torch.equal(before,m.predict_raw(last)) and torch.isfinite(before).all()
    assert 'metric' not in checkpoint and not any('metric' in k for k in checkpoint['context'])
    for file in ('progress.json','summary.json'):atomic(dest/file,json.dumps(info,indent=2,allow_nan=False))
    print('PASS',spec['name'],steps,flush=True)
if __name__=='__main__':main()
