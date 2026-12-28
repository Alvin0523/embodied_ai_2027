"""Optimistic timing sensitivity of the recorded hand/body decomposition. No simulator or policy."""
from generalist_audit_reach_exchange import *
def lag_check(b,a,r,mode):
    t=r['contact']
    # Each sample is a pair of measured body-root posture and robot-local configuration.
    # Preserve original temporal order and rate. Test only constant relative time shifts.
    br,ar=np.meshgrid(np.arange(8,t+1 if mode in ('body','reference')else t+101),
                      np.arange(8,t+1 if mode in ('arm','reference')else t+101))
    mask=(abs(ar-br)<=100)&(np.maximum(ar,br)>=t-100)
    if mode=='reference':mask&=ar==br
    br,ar=br[mask],ar[mask]
    assert r['bar']==r['hand']==1 and r['pad']==0
    pts=(b['rb'][br]@a['c'][ar,1,0,:,None])[...,0]+b['b'][br]-HINGE-HANDLE[1]
    # Axis culling only. The 65mm half-span plus any orientation of a <34mm half-diagonal
    # pad cannot enter the 3mm window if x >105mm, y or z >45mm.
    assert np.linalg.norm(a['h'][1,0])<.034
    eligible=(np.abs(pts)<np.array([.105,.045,.045])).all(1)
    br=br[eligible];ar=ar[eligible]
    if not len(br):return dict(inside_envelope=0)
    c,u,h,_=compose(b,a,br,ar);p=c[:,1,0]-HANDLE[1];m=u[:,1,0]
    sat=distances(c,u,h,BARS)[:,1,0,1]*1e3
    walls=distances(c,u,h,OTHER).min((1,2,3))*1e3
    direction=m[:,:,0]
    axis=np.where(abs(direction[:,1])>.01,direction[:,1],1.)
    axial=-p[:,1]/axis
    line=p+direction*axial[:,None]
    sz=m[:,2,1:]-direction[:,2:3]/axis[:,None]*m[:,1,1:]
    top=line[:,2]+np.sum(abs(sz)*h[1,0,1:],1)
    vertical=(-.005-top)*1e3
    screen=(direction[:,1]>.5)&(p[:,2]<0)&(sat<=3)&(sat>=-4)&(walls>=-4)
    aligned=screen&(np.abs(axial)<=h[1,0,0])&(abs(line[:,0])<=.065)&(abs(vertical)<=5)
    idx=np.flatnonzero(aligned)
    out=dict(inside_envelope=len(br),lenient=int(screen.sum()),axial=len(idx),min_sat=round(float(sat.min()),2))
    if not len(idx):return out
    k=idx
    s=br[k];z=ar[k]
    prior=np.arange(8,-1,-1)
    B=(s[:,None]-prior).ravel();A=(z[:,None]-prior).ravel()
    c,u,h,_=compose(b,a,B,A)
    rise=(c[:,1,0,2].reshape(-1,9)[:,-1]-c[:,1,0,2].reshape(-1,9)[:,-5])*1e3
    blocked=distances(c,u,h,OTHER).min((1,2,3)).reshape(-1,9).min(1)*1e3
    collision=distances(c,u,h,BARS).min((1,2,3)).reshape(-1,9).min(1)*1e3
    ok=(rise>0)&(blocked>=-4)&(collision>=-4)
    out['approaching_clear']=int(ok.sum());out['offsets']=len(np.unique((s-z)[ok]))
    if ok.any():
        j=np.flatnonzero(ok)[np.argmin(abs(s[ok]-z[ok]))];l=k[j]
        out['least_shift']=dict(body=int(s[j]),arm=int(z[j]),arm_minus_body=int(z[j]-s[j]),
              pad_mm=vals(1000*p[l]),sat_mm=round(float(sat[l]),2),rise_last4=round(float(rise[j]),2),
              top_gap=round(float(vertical[l]),2),nearest_blocker_history_mm=round(float(blocked[j]),2))
    return out
def main():
    torch.set_num_threads(1)
    out={}
    for i,e in enumerate([67,541]):
        d=trace(e);r=ref(d)
        ctrl=lag_check(d,d,r,'reference')
        assert ctrl['approaching_clear']>0
        out[str(e)]=dict(control=ctrl)
        for path,job in [(INITIAL,'96110'),(ROOT,'96140')]:
            assert read(D/f'fromzero-{job}.json')['rows'][i]['verified']
            live=trace(e,path/job/str(i))
            for mode,b,a in [('body',d,live),('arm',live,d),('observed',live,live)]:
                result=lag_check(b,a,r,mode)
                out[str(e)][job+'-'+mode]=result
                print(e,job,mode,result)
    write('reach-timing-check.json',dict(rows=out,method='Descriptive geometric sensitivity only. Body is demonstrated root plus live measured arms, arm is demonstrated arms plus measured root, observed is independently time-shifted live components. All shifts up to 100 ticks in either direction, later component no earlier than 100 ticks before expert last closed pose, no later than 100 ticks after. Clip any human data at the last closed pose. Each previous trajectory follows the same shift at 50Hz. First apply the same axial and obstruction screens as reach-counterfactual.json then check upward pad motion over four ticks and no deep overlap with other tracked hardware or bar during prior eight. The human controls are never shifted. No physics, no force inference, posthoc best-case sensitivity only.'))
if __name__=='__main__':main()
