"""GR00T 2 Appendix A.3 sampling test on N1.7. Offline only, training examples only."""
from joint_model import *
from joint_eval import Joint
from contact_frames import index
from progress_watch import O
from pathlib import Path
from time import time
S=Path('out/paper-check')
@torch.inference_mode()
def evaluate():
    src=Path('out/transfer/models/1')
    step=json.loads((src/'ready.json').read_text())['step']
    m=Joint(0,step,checkpoint_dir=src)
    m.check()
    h,ad,stats=m.h,m.ad,m.stats
    rows=[r for r in index() if r['pool']=='pilot96']
    assert len(rows)==96 and all(r['split']=='train' for r in rows)
    summary=[];details=[]
    for start in range(0,len(rows),12):
        if (S/'STOP').exists() or (Path('out/approach-study')/'STOP').exists():return
        ds=data('transfer',rows[start:start+12])
        ds['ctx'][:,-6:]=0
        # Use the existing cached times. Map the 100 temporal bin centers to their nearest cached observation.
        indices=[];current=[]
        for r in rows[start:start+12]:
            ep=int(r['episode']);k=(ds['episode']==ep).nonzero().flatten()
            x=ds['ix'][k].cpu()
            assert torch.all(x[1:]>x[:-1]) and int(x[0])==0
            centers=(torch.arange(100)+.5)*(int(r['frames'])-16)/100
            j=(centers[:,None]-x[None]).abs().argmin(1)
            indices.append(k[j.cuda()])
            current.append((ep,int(r['batch']),int(len(k)),int((ds['offset'][k].abs()<=32).sum()),int(((ds['offset'][k]>=-180)&(ds['offset'][k]<=60)).sum()),float((centers-x[j]).abs().mean())))
        ii=torch.cat(indices)
        batch=[]
        for n,j in enumerate(ii.split(12)):
            d=select(ds,j)
            z=((target(d['y'],d['origin'])-stats['mu'])/stats['sd']).clamp(-7,7)
            noise=torch.zeros_like(z);t=torch.zeros(len(j),1,1,device='cuda');emb=torch.full((len(j),),10,device='cuda',dtype=torch.long)
            # Measure the action-only velocity loss at the deployed sampler's zero initialization.
            with torch.autocast('cuda',dtype=torch.bfloat16):
                x=h.action_encoder(F.pad(noise,(0,108)),t[:,0,0].long(),emb)
                if h.config.add_pos_embed:x=x+h.position_embedding(torch.arange(16,device='cuda'))[None]
                args=dict(hidden_states=torch.cat([state(h,d,ad,emb),x],1),encoder_hidden_states=d['vl'].float(),timestep=t[:,0,0].long())
                if h.config.use_alternate_vl_dit:args.update(image_mask=d['image'],backbone_attention_mask=d['att'])
                v=h.action_decoder(h.model(**args),emb)[:,-16:,:24].float()
                diff=(v-z).square()
                w=sum(diff[:,:,a:b].mean((1,2)) for a,b in [(0,6),(6,18),(18,21),(21,24)])
                if n==0:torch.testing.assert_close(w.mean(),loss(h,ad,d,z,noise,t,emb),rtol=.002,atol=.001)
                batch.append(w.cpu())
        weights=torch.cat(batch).view(-1,100)
        assert torch.isfinite(weights).all() and (weights>0).all()
        weights/=weights.sum(1,keepdim=True)
        offset=ds['offset'][ii].view(-1,100).cpu()
        ix=ds['ix'][ii].view(-1,100).cpu()
        for i,(ep,b,size,n,wide,err) in enumerate(current):
            w=weights[i];a=offset[i]
            row=dict(episode=ep,batch=b,cached=size,avg_shift_ticks=err,unique=len(ix[i].unique()),ess=float(1/w.square().sum()))
            for name,mask,count in [('close',a.abs()<=32,n),('transition',(a>=-180)&(a<=60),wide)]:
                row[name]=dict(current=count/size,uniform=float(mask.float().mean()),weighted=float(w[mask].sum()))
            summary.append(row)
            details.append(dict(episode=ep,ix=ix[i].tolist(),probability=w.tolist()))
        del ds
        print('scored',len(summary),flush=True)
    result=dict(reference='GR00T 2 Appendix A.3, adapted sampling only',episodes=len(summary),checkpoint=str(src/f'0-{step}.pt'),scope='100 evenly spaced bins per episode, nearest cached frames. N1.7 action-only loss at t=0, with wrist error masked. No future frames enter model inputs. Proxy uses first sustained right close, not true lid state.',avg_shift_ticks=float(np.mean([r['avg_shift_ticks'] for r in summary])),mean_unique=float(np.mean([r['unique'] for r in summary])),mean_effective_bins=float(np.mean([r['ess'] for r in summary])))
    for name in ['close','transition']:
        values=dict(current=sum(r[name]['current']*r['cached'] for r in summary)/sum(r['cached'] for r in summary))
        for k in ['uniform','weighted']:values[k]=float(np.mean([r[name][k] for r in summary]))
        values['increased_vs_uniform']=sum(r[name]['weighted']>r[name]['uniform'] for r in summary)
        result[name]=values
    print(result,flush=True)
    atomic(S/'window_weights.json',details)
    result['rows']=summary
    atomic(O/'GalBot-paper-sampling.json',result)
if __name__=='__main__':evaluate()
