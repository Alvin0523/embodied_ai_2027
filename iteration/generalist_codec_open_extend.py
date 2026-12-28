"""Offline style attribution from public FK in training episodes. Never a serving dependency."""
from generalist_codec_open_styles import *
from scipy.spatial.distance import cdist
import csv
def allrows():
    rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split']=='train']
    assert len(rows)==len(set(r['episode']for r in rows))==802
    return rows
def public(r):
    p=OUT/'tracks'/f"{int(r['episode']):03}.npz"
    d=dict(np.load(p))
    assert str(d['split'])=='train' and str(d['action_hash'])==r['action_hash']
    return d
def candidates(d):
    # Inner support at each handle is left r_finger / right l_finger in USD wrist coordinates.
    c=d['outer'];n=len(c)
    t,h=np.mgrid[28:n-80,0:2].reshape(2,-1)
    q=c[t,h];axis=d['rot'][t,h,:,0]
    openmax=np.maximum.reduce([d['grip'][t+k,h]for k in [-16,-4,0,4,16]])
    assert n>120
    z=np.stack([c[t+k,h,2]for k in (-24,-12,0,12,24,48,72)],1)
    opp=c[t,1-h,2]
    closing=d['current'][t,h]<0
    same=np.sign(1-2*h)
    desc=np.c_[z, q[:,1]*same,axis[:,0],axis[:,2],openmax,opp]
    keep=(abs(q[:,2]-1.174)<.04)&~closing&(openmax<.25)&(axis[:,0]>.48)&(q[:,1]*same>.04)&(q[:,0]>.2)&(z[:,4]>z[:,2]+.016)
    return dict(t=t,h=h,desc=desc,keep=keep,depth=q[:,0]+.64466,xyz=q,axis=axis)
def fit(rows):
    x=np.stack([r['desc']for r in rows])
    med=np.median(x,axis=0);sd=np.median(abs(x-med),axis=0)*1.4826
    sd=np.maximum(sd,[.022,.012,.008,.019,.034,.05,.07,.05,.10,.14,.06,.19])
    depth=np.array([r['depth']for r in rows])
    y=np.array([r['style']for r in rows])
    reach=depth[y>0]
    boundary=np.mean([np.percentile(depth[y==1],5),np.percentile(depth[y==2],95)])
    mid=[np.median([r['rise']for r in rows if r['style']==l])for l in (0,1,2)]
    return med,sd,depth,y,boundary,np.array(mid,dtype='i')
def infer(d,model):
    med,sd,depth,y,boundary,length=model
    i=np.where(d['keep'])[0]
    bad=dict(style=-1,active=-1,onset=-1,mid=-1,confidence=0.,stop=-1)
    if not len(i):return bad
    x=d['desc'][i]
    cost=np.mean(((x-med)/sd)**2,axis=1)
    # Favor the earliest of several credible transitions, never selecting a later
    # lift when two motions are equally plausible.
    winner=i[cost.argmin()]
    h=int(d['h'][winner]);t=int(d['t'][winner])
    ambiguity=(abs(d['t'][i]-t)>24)|(d['h'][i]!=h)
    alt=float(cost[ambiguity].min(initial=999))
    best=float(cost.min())
    margin=alt-best
    z=float(d['depth'][winner])
    style=0 if not h else 1 if z>=boundary else 2
    depth_margin=abs(z-boundary) if h else .1
    proximity=np.partition(abs(depth[y==style]-z),3)[3]
    conf=float(min(1.,1.5/max(.001,best),margin/.5,depth_margin/.045,.07/max(.001,proximity)))
    report=dict(proposed=style,chosen=t,margin=margin,residual=best,depth=z,depth_margin=depth_margin,proximity=proximity)
    if conf<.8:return dict(bad,**report)
    return dict(style=style,active=h,onset=t,mid=t+int(length[style]),confidence=conf,stop=t+60,**report)
def main():
    a,sty,_=loadrows()
    lookup={int(e):i for i,e in enumerate(a['episode'])}
    rows=allrows();train=[];pts={}
    for r in rows:
        e=int(r['episode'])
        d=candidates(public(r));f=d['keep']
        if e in lookup:
            i=lookup[e];t=a['onset'][i];h=a['h'][i]
            j=np.where((d['t']==t)&(d['h']==h))[0][0]
            train.append(dict(episode=e,desc=d['desc'][j],depth=d['depth'][j],style=sty[i],rise=a['rise'][i]))
        pts[e]={k:v[f]for k,v in d.items()}
    assert len(train)==216
    # Prespecified style labels are defined on both hands and measured body
    # depth. No measured labels from the query episode enter its own readout.
    oof={};model=fit(train)
    for r in train:
        e=r['episode'];oof[e]=infer(pts[e],fit([s for s in train if s['episode']!=e]))
    vals=[]
    for r in rows:
        e=int(r['episode']);ans=oof[e] if e in oof else infer(pts[e],model)
        vals.append(dict(episode=e,batch=int(r['batch']),estimated=e not in oof,**ans))
    use=np.array([oof[int(e)]['style']>=0 for e in a['episode']])
    n=int(use.sum())
    predictions=np.array([oof[int(e)]['style']for e in a['episode']])
    hand=np.array([oof[int(e)]['active']for e in a['episode']])
    tick=np.array([oof[int(e)]['onset']for e in a['episode']])
    stop=np.array([oof[int(e)]['stop']for e in a['episode']])
    mid=np.array([oof[int(e)]['mid']for e in a['episode']])
    gap=abs(tick[use]-a['onset'][use])
    conf=np.bincount(sty[use]*3+predictions[use],minlength=9).reshape(3,3)
    stats=dict(n=n,hand=int((hand[use]==a['h'][use]).sum()),correct=int((predictions[use]==sty[use]).sum()),
        boundary_depth=model[4],style_confusion=conf,onset_err=np.percentile(gap,[50,90,95,100]),mid_err=np.percentile(abs(mid[use]-a['mid'][use]),[50,90,95,100]),
        after_mid=int((stop[use]>a['mid'][use]).sum()),stopped_before_mid=np.percentile(a['mid'][use]-stop[use],[0,50,100]))
    print('LOEO',stats)
    for batch in sorted(set(v['batch']for v in vals)):
        subset=[v for v in vals if v['batch']==batch and v['estimated']]
        print('batch',batch,len(subset),Counter(v['style']for v in subset))
    print('estimated accepted',Counter(v['style']for v in vals if v['estimated']))
    emit(OUT/'extension.json',dict(records=vals,validation=stats))
if __name__=='__main__':main()
