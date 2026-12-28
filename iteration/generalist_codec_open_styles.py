"""Describe spatially coherent training solutions and the ambiguity of averaging them."""
from generalist_codec_open_clear import *
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
def gm(v,k):
    v=np.array(v)[:,None]
    m=np.percentile(v,np.linspace(10,90,k))
    sd=np.ones(k)*max(v.std(),.01)
    mix=np.ones(k)/k
    for _ in range(200):
        log=np.log(mix/sd)-.5*((v-m)/sd)**2-.5*np.log(2*np.pi)
        ll=logsumexp(log,axis=-1)
        resp=np.exp(log-ll[:,None])
        mix=resp.mean(0)
        w=resp/resp.sum(0)
        m=(w*v).sum(0);sd=np.maximum(np.sqrt((w*(v-m)**2).sum(0)),.02)
    order=m.argsort()
    return dict(centers=m[order],std=sd[order],mass=mix[order],bic=(3*k-1)*np.log(len(v))-2*ll.sum(),pred=resp[:,order].argmax(1))
def loadrows():
    records=read(OUT/'clearance.json')['rows']
    a={k:np.array([r[k] for r in records])for k in records[0]}
    models=[gm(a['body'][a['h']==1,7,1],k)for k in (1,2,3)]
    labels=a['h'].copy()
    labels[labels==1]+=models[1]['pred']
    for v in models:v.pop('pred')
    return a,labels,models
def frac(v):return float(np.mean(v))
def summary(a,sel):
    subset={k:v[sel]for k,v in a.items()}
    allf=['episode','h','f','b','pad','direction','body','delta','dt','rise','onset','vel','plate_early','frame_early','rail','frame','support','role_bar','other_start','grip','prior_joint','max_joint','bar','gap','bar_downfinger','pad_above_plate','cross_side','cross_frac','other_frac','active_early_frac','active_frac','lift_height','clearance_all','pre_rise']
    report={k:q(subset[k])for k in allf}
    d=subset
    for key,ok in dict(fold_prior=(d['prior_joint']>.2).any(1),fold_early=(d['early_joint']>.2).any(1),
                    fold_during=(d['max_joint']>.2).any(1),peer_close=d['cross_side']<.004,plate_touch=d['plate_early']<.003,
                    frame_touch=d['frame_early']<.003,bar_near=d['bar'][:,7]<.004,bar_near_first25=d['active_early_frac']>.2,
                    closed=d['closed_during'].any(1),any_retry=d['pre_rise']>0,
                    fold_prior_high=(d['prior_joint']>.5).any(1),fold_during_high=(d['max_joint']>.5).any(1)).items():
        report[key]=int(np.sum(ok))
    report['n']=int(sel.sum())
    return report
def contrast(a,labels):
    # Distances to held-out median displacement from the measured body at lift.
    # The values are descriptive teacher dispersion, never recommended actions.
    pad=a['pad_both'][:,7,[0,1],[1,0],:]
    out={}
    for tag,l in [('unconditioned',np.zeros(len(labels),int)),('which_hand',a['h']),('three_modes',labels)]:
        x={}
        for k,v in [('body',a['body'][:,7,:2]),('both_pads',pad),('active_pad',a['pad'][:,7]),('orientation',a['direction'][:,7])]:
            pred=np.stack([np.median(v[(l==l[j])&(np.arange(len(l))!=j)],axis=0) for j in range(len(l))])
            error=np.linalg.norm(v-pred,axis=-1)
            if k=='both_pads':error=error[np.arange(len(l)),a['h']]
            if k=='orientation':
                error=np.rad2deg(np.arccos(np.clip((v*pred).sum(-1)/np.linalg.norm(pred,axis=-1),-1,1)))
            x[k]=dict(p10_median_p90=q(error),mean=float(np.mean(error)))
        out[tag]=x
    return out
def main():
    a,labels,models=loadrows()
    print('GMM for right depth',models)
    groups={'all':labels>=0,'left':labels==0,'right':labels>0,'right_far':labels==1,'right_near':labels==2}
    report=dict(modes=models,groups={},cases=[dict(episode=int(e),style=int(k))for e,k in zip(a['episode'],labels)])
    for name,sel in groups.items():
        d=summary(a,sel)
        report['groups'][name]=d
        print(name,d['n'],'body xyz',d['body'][1,7],'height',d['body'][1,7,1]+HINGE[1],'axis',d['direction'][1,7],'pad',d['pad'][1,7])
        print({k:v for k,v in d.items()if isinstance(v,int)})
        print('onset bar',d['bar'][:,7],'motion precmd',d['vel'][1],'time',d['rise'])
    report['style_dispersion']=contrast(a,labels)
    print(report['style_dispersion'])
    emit(OUT/'styles.json',report)
if __name__=='__main__':main()
