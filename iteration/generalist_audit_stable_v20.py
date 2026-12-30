"""Compare command tracking around verified scored stable lid events in repeated V7-V19 starts."""
from generalist_audit_v20_review import D,BASE,read,write,npz,torch,np
from generalist_audit_tracking_support import values
from generalist_audit_continuations import denied_case
from generalist_audit_signed import onset
from generalist_audit import LID
def report():
    trials=[]
    for p in sorted(BASE.glob('night-generalist-v*/dispatch.json')):
        f=p.parent
        v=int(f.name.split('-')[2][1:])
        if not 7<=v<=19 or 'pair' not in read(p)['script']:continue
        j=(f/'job.id').read_text().strip()
        for i,g in enumerate(read(f/'plan.json')):
            for k,s in enumerate(g['cases']):
                assert s['scene']in(6361,5523)and s['prefix']==4
                path=f/j/str(i)/str(k)
                x=dict(job=j,index=i,side=k,scene=s['scene'],name=s['variant'])
                if not (path/'summary.json').exists():
                    fail=denied_case(path,s)
                    assert fail and LID not in fail['events']
                    x.update(valid=False,reason='simulation command rejection')
                    trials.append(x);continue
                summary=read(path/'summary.json')
                assert summary['controller']=='model-only' and not summary['assisted']
                x.update(valid=True,events=summary['events'],stable=summary['stable'],first_close=summary['first_close'])
                trials.append(x)
                if x['stable'] is None:continue
                assert summary['events'][LID]==x['stable']
                z=npz(path,'robot')
                tick=z['tick'];cmd=npz(path,'trace')['cmd']
                a=values(z['q'],z['prev'],cmd)
                stable=int(round(x['stable']*50));lift=int(round(x['events']['1a_lid_lifted_1cm']*50))
                gap=a['pos'].max(1)
                rot=a['angle'].max(1)
                def at(t):
                    i=np.flatnonzero(tick<=t)[-1]
                    return dict(t=int(tick[i]),mm=np.round(a['pos'][i],1).tolist(),degrees=np.round(a['angle'][i],1).tolist(),
                      jaw=np.round(z['q'][i,[65,69]].astype(float),3).tolist())
                def peak(u):return round(float(gap[u].max()),1)
                x.update(lift_state=at(lift),stable_state=at(stable),end_state=at(tick[-1]),first_sustained_250mm=onset(tick,gap,250,11),
                    first_sustained_60deg=onset(tick,rot,60,11),peak_to_lift=peak(tick<=lift),peak_to_stable=peak(tick<=stable),
                    peak_one_second=peak((tick>=stable)&(tick<=stable+50)),peak_entire=peak(tick>=0),tail_median=round(float(np.median(gap[-25:])),1))
                print(j,s['scene'],stable,x['first_close'],x['first_sustained_250mm'],x['peak_to_stable'],x['peak_one_second'],x['peak_entire'],x['tail_median'],x['stable_state'])
    print('Attempts',len(trials),'Completed',sum(r['valid']for r in trials),'Stable',sum(r.get('stable')is not None for r in trials))
    write('stable-opening-v7-v19.json',dict(trials=trials,limits='Only paired from-reset V7–V19 panels on repeated development starts 6361 and 5523. State gap is previous accepted target minus measured public FK. A gap above 250 mm for eleven queries is a diagnostic flag. It neither changes the official event nor estimates support forces.'))
if __name__=='__main__':
    torch.set_num_threads(1)
    report()
