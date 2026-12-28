"""Training-only grouped predictability probe. Zero-shot starts and post-action evidence are separate."""
from generalist_audit import D,BASE,write
from generalist_audit_modes import OUT,digest_file,INDEX
import numpy as np, torch
def mode_views(x,y,group,shuffle=False):
    """Group-held-out centered linear kernel ridge. Fixed ridge at 0.3 times mean centered squared norm."""
    use=y>=0
    x,y,group=x[use].astype(float),y[use],group[use]
    n,k=len(y),int(y.max())+1
    counts=np.bincount(y)
    z=np.zeros((n,n))
    gram=x@x.T
    for g in np.unique(group):
        h,t=np.where(group==g)[0],np.where(group!=g)[0]
        a=gram[np.ix_(t,t)]
        b=gram[np.ix_(h,t)]
        pri=a.mean(0)[None,:];mean=pri.mean()
        a=a-pri-pri.T+mean
        b=b-pri-b.mean(1,keepdims=True)+mean
        ridge=max(1e-8,.3*np.diag(a).mean())
        w=np.linalg.solve(a+ridge*np.eye(len(t)),b.T).T
        z[np.ix_(h,t)]=w-w.mean(1,keepdims=True)+1/len(t)
    target=np.eye(k)[y]
    answer=(z@target).argmax(1)
    def score(lab,pred):
        return ((lab==pred)/counts[lab]).sum(axis=-1)/k
    bal=float(score(y,answer))
    confusion=np.zeros((k,k),int)
    np.add.at(confusion,(y,answer),1)
    result=dict(n=n,counts=counts.tolist(),groups=len(np.unique(group)),majority=float(max(counts)/n),acc=float((answer==y).mean()),bal=bal,confusion=confusion.tolist())
    if shuffle:
        rng=np.random.default_rng(2519)
        yp=np.stack([rng.permutation(y)for _ in range(500)])
        guesses=np.einsum('ij,mjk->mik',z,np.eye(k)[yp],optimize=True).argmax(-1)
        perm=score(yp,guesses)
        result.update(null95=float(np.quantile(perm,.95)),permutation_fraction=float((1+(perm>=bal).sum())/501))
    return result
def oracle(labels,batch,arm,route,use):
    """Hypothetical action trajectory means when the demonstrator's future label is known."""
    m=np.full_like(arm,np.nan);b=np.full_like(route,np.nan)
    for g in np.unique(batch):
        for l in np.unique(labels[use]):
            train=(batch!=g)&(labels==l)&use;test=(batch==g)&(labels==l)&use
            assert train.any()
            m[test]=arm[train].mean(0);b[test]=route[train].mean(0)
    mm=(m-arm)[use].reshape(use.sum(),-1,2,3)
    aa=np.linalg.norm(mm,axis=-1)*1000
    bb=np.linalg.norm((b-route)[use,:,:2],axis=-1)*1000
    yy=np.rad2deg(abs(b-route)[use,:,2])
    def through(t):return np.r_[aa[:,:t//4+1].mean((0,1)),bb[:,:t//4+1].mean(),yy[:,:t//4+1].mean()].round(2).tolist()
    return {'t120':through(120),'t300':through(300)}
def main():
    torch.set_num_threads(1)
    d=np.load(OUT);assert str(d['index'])==digest_file(INDEX)
    p=torch.load(BASE/'generalist-render/intent/opening/native.pt',weights_only=True,mmap=True,map_location='cpu')
    q=p['zero'].bool()
    mapping={int(i):j for j,i in enumerate(d['episode'])}
    ids=np.array([mapping[i]for i in p['episode'][q].tolist()])
    assert np.array_equal(np.sort(ids),np.where(d['offset']==0)[0])
    assert not d['q_initial'].any() and not d['q_kept'][ids].any()
    assert (p['actual'][q,:2]==torch.tensor([0,24])).all()
    g=p['layout'][q].numpy()
    right,reverse,lateral,left=d['timing'].T
    mode=np.where(right-reverse>25,2,np.where(right-reverse< -25,0,1))
    hand=d['active'];style=d['style']
    joint=np.where(hand<=0,hand,3-mode)
    labels=dict(timing=mode,hand=hand,style=style,combined=joint)
    names=['left','right_reverse','right_together','right_arm']
    report=dict(limits='All train only. True pre-action native RGB only for 131 untrimmed batch 2 episodes. Fixed kernel ridge with each layout held out, permutation reference shuffles episode labels before refitting, does not assume exchangeability of whole layouts. Other batches available after motion, hold each acquisition batch out. Oracle readings use hindsight labels only as a dispersion diagnostic. No action proposals.',
        layouts={},label_order=dict(timing=['arm_first','concurrent','reverse_first'],hand=['left','right'],style=['left','right_far','right_near'],combined=names))
    for k,a in labels.items():
        groups=[np.bincount(a[ids][(g==l)&(a[ids]>=0)],minlength=int(a.max())+1)for l in np.unique(g)]
        report['layouts'][k]=dict(mixed=sum(1 for z in groups if (z>0).sum()>1),within_group_oracle=float(sum(z.max() for z in groups)/sum(z.sum()for z in groups)),group_count=len(groups))
    zero={};cohort={}
    for view,v in [('preaction',p['vl'][q,0].flatten(1).float().numpy()),('post24',p['vl'][q,1].flatten(1).float().numpy()),('joints24',d['q_post'][ids,4])]:
        zero[view]={k:mode_views(v,a[ids],g,view=='preaction')for k,a in labels.items()}
    batch=d['batch']
    for j,view in enumerate(['joints4','joints8','joints12','joints16','joints24','joints32']):
        cohort[view]={k:mode_views(d['q_post'][:,j],a,batch)for k,a in labels.items()}
    route=d['route'];arm=d['arm']
    use=(style>=0)&(hand>=0)
    oracle_data={k:oracle(a,batch,arm,route,use)for k,a in dict(pooled=np.zeros_like(hand),**labels).items()}
    medians={}
    for j,k in enumerate(names):
        mask=joint==j
        medians[k]=dict(n=int(mask.sum()),timing=np.median(d['timing'][mask],0).tolist(),
            approach_mm=np.round(1000*np.median(route[mask,30,:2],0)).tolist(),
            at_onset_mm=np.round(1000*np.median(d['near_contact'][mask,:2],0)).tolist(),
            wrists_mm=np.round(1000*np.median(arm[mask,30]-arm[mask,0],0)).tolist(),onset=float(np.median(d['onset'][mask])))
    report.update(reset_only=zero,post_action_all=cohort,oracle_n=int(use.sum()),oracle_L_R_base_mm_yaw_deg=oracle_data,medians=medians,timing_columns=['right_100mm_rise','reverse_above_0.1','lateral_above_0.1','left_100mm_rise'])
    write('mode-probe-v18.json',report)
    print('labels',list(labels))
    print('true reset',(report['layouts']))
    print('preaction',[(k,r['counts'],round(r['acc'],3),round(r['bal'],3),round(r['permutation_fraction'],3))for k,r in zero['preaction'].items()])
    for k,results in list(zero.items())[1:]+list(cohort.items()):
        print(k,[round(r['bal'],3)for r in results.values()])
    print(oracle_data,medians)
if __name__=='__main__':main()
