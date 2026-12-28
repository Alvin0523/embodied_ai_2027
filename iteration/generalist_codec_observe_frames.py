"""Cross-validated frame choices and camera-specific geometry, without selecting an active hand at inference."""
from generalist_codec_observe import *
from tray_geometry import camera
def world(R,xyz):
    return (R@xyz[...,None]).squeeze(-1)
def frames(a):
    d=a['residual'].double();b=a['bar'].double();q=a['q']
    h=fk(q)[:,0,:,:3].double();R=h[:,:,:3,:3]
    T=torch.tensor(np.stack([camera(row.numpy())for row in q]),dtype=torch.double)[:,None]
    Rc=T[:,:,:3,:3];c=T[:,:,:3,3]
    cam=world(Rc.transpose(-2,-1),b-c)
    assert torch.max(abs(world(Rc,cam)+c-b))<1.e-8
    relative=world(R.transpose(-2,-1),d)
    print('head targets depth',np.percentile(cam[:,:,2].numpy(),[0,10,50,90,100]),flush=True)
    # Inverse depth may be unstable when camera points far from the bar. Only
    # test projected coordinates when all sampled 3D locations are in front.
    image=torch.cat((cam[:,:,:2]/cam[:,:,2:3],cam[:,:,2:3].log()),2) if cam[:,:,2].min()>.05 else cam
    now=torch.cat((b.flatten(1),cam.flatten(1),image.flatten(1),relative.flatten(1),d.flatten(1)),1)
    return now,R,Rc,c
def predict_frames(a,grams):
    target,R,Rc,c=frames(a);results={}
    for f,(tr,te) in enumerate(folds(a,20261229)):
        mean=target[tr].mean(0)
        prop=inputs(a,tr)
        for n,g in grams.items():
            d={k:center(v,tr)for k,v in g.items()}
            nh=d['head']
            variants={'head':nh,'head+fk':(nh+prop['fk'])/2,
               'head+history':(nh+prop['history'])/2,'head+prior':(4*nh+prop['history'])/5,
               'left':d['left'],'right':d['right'],'all':sum(d.values())/3,
               'head+left':(nh+d['left'])/2,'head+right':(nh+d['right'])/2}
            for name,K in variants.items():
                reglist=(.1,.01,1.)if name=='head' else (.1,)
                for lam in reglist:
                    coeff=lam*torch.eye(len(tr),dtype=torch.double)
                    pred=results.setdefault(f'{name}{n}_{lam}',torch.zeros_like(target))
                    pred[te]=K[te]@torch.cholesky_solve(target[tr]-mean,torch.linalg.cholesky(K[tr]+coeff))+mean
    errors={}
    for k,z in results.items():
        b,cam,image,local,direct=z.reshape(-1,5,2,3).unbind(1)
        mag=image[:,:,2:3].exp()
        camera_xyz=torch.cat((image[:,:,:2]*mag,mag),2)
        pad=a['pad'].double();true=a['residual'].double()
        errors[k]=dict(root=pad-b-true,head=pad-world(Rc,cam)-c-true,
          rays=pad-world(Rc,camera_xyz)-c-true,wrist=world(R,local)-true,direct=direct-true)
    for n in grams:
        for tag in ('','head+'):
            l=errors[f'{tag}left{n}_0.1'];r=errors[f'{tag}right{n}_0.1']
            errors[f'{tag}own{n}_0.1']={k:torch.stack((l[k][:,0],r[k][:,1]),1)for k in l}
            errors[f'{tag}other{n}_0.1']={k:torch.stack((r[k][:,0],l[k][:,1]),1)for k in l}
    return errors
def main():
    torch.set_num_threads(1)
    a=load(ROOT/'meta.pt')
    v={n:load(ROOT/f'gram-{n}.pt')for n in (4,8)}
    err=predict_frames(a,v)
    metrics={};active={}
    for k,out in err.items():
        for tag,e in out.items():
            dis=e.norm(dim=-1)*1000
            chosen=dis[torch.arange(len(dis)),a['role']]
            summary={}
            for name,f in [('near',(a['lag']>=-32)&(a['lag']<=0)),('travel',a['lag']<=-48),('rise',a['lag']>0)]:
                sample=chosen[f].numpy()
                if name=='near':active[k+'/'+tag]=sample.reshape(-1,3)
                summary[name]=dict(n=len(sample),q=np.percentile(sample,[50,90]),mm=sample.mean(),within20=(sample<20).mean(),both=np.percentile(dis[f].numpy(),[50,90]))
            metrics[k+'/'+tag]=summary
        if ('own'in k or 'other'in k or k.startswith('head4')or 'all'in k or 'prior'in k):
            print(k,' '.join(f"{tag}={metrics[k+'/'+tag]['near']['q'][0]:.1f}"for tag in out),flush=True)
    out={}
    for name in ('travel','near','rise'):
        order=sorted(metrics,key=lambda k:metrics[k][name]['q'][0])[:5]
        print('best',name,[(k,round(metrics[k][name]['q'][0],1))for k in order])
        out[name]=order
    samples=np.random.default_rng(20261229).integers(0,216,(1500,216))
    ci={}
    for k,v in active.items():
        diff=(v-active['head4_0.1/root']).mean(1)
        ci[k]=dict(mean=diff.mean(),ci=np.percentile(diff[samples].mean(1),[2.5,97.5]))
    emit(ROOT/'frames.json',dict(metrics=metrics,best=out,diff_vs_head4=ci,note='Role only used in error calculation. Own pairs each wrist target with its corresponding visual tokens. Wrist targets are pose-rotated pad-to-handle vectors in the true wrist link frame. Head camera transform uses public q and fixed authored extrinsics. Kernel ridge hyperparameters are exploratory across training folds.'))
    torch.save(err,ROOT/'frames.pt')
if __name__=='__main__':main()
