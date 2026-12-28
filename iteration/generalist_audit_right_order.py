"""Sequence of right wrist errors across model-only development rollouts.
Descriptive timing diagnostics only, never used for choosing commands."""
from generalist_audit_tracking_support import (values,reference,BASE,D,read,write,T,npz,Path,np,torch,onset)
import sys
def inspect():
    ref=reference()
    thresholds={k:float(np.quantile(ref[k][:,:,1],.99))for k in ('pos','angle')}
    def times(v):
        times={k:onset(T,v[k][:,1],t,11)for k,t in thresholds.items()}
        samples=[onset(T,v[k][:,1],t,3)for k,t in (('pos',250),('angle',60))]
        return dict(p99_by_query_11=times,first_250mm_3=samples[0],first_60deg_3=samples[1],
                    rotation_minus_position=None if None in samples else samples[1]-samples[0],
                    peak_angle_deg=float(v['angle'][:,1].max()),peak_error_mm=float(v['pos'][:,1].max()))
    demonstrations=[times({k:v[i]for k,v in ref.items()})for i in range(131)]
    trials={r['folder']:r for r in read(D/'tracking-support.json')['rows']if r['scene']in (5523,6361)}
    for job in sys.argv[1:]:
        assert job.isdigit()
        for r in read(D/('new-pair-'+job+'.json'))['rows']:
            if r['scene']not in (5523,6361)or r['status']!='Verified':continue
            path=r['approach']['path']
            trials[path]=dict(job=job,model=r['variant'],scene=r['scene'],anchor=r['ledger']['checkpoint']['prior_pos'])
    report=[]
    for filename,r in trials.items():
        folder=Path(filename)
        z=npz(folder,'robot')
        assert np.array_equal(z['tick'][:300],T)
        tr=npz(folder,'trace')
        val=values(z['q'][:300],z['prev'][:300],tr['cmd'])
        row={k:r[k]for k in ('job','scene','model','anchor')}
        row.update(times(val))
        row['source']=filename
        report.append(row)
    def summarize(items):
        dt=[x['rotation_minus_position']for x in items if x['rotation_minus_position']is not None]
        return dict(n=len(items),both=len(dt),pos_only=sum(x['first_250mm_3']is not None and x['first_60deg_3']is None for x in items),
               rot_only=sum(x['first_60deg_3']is not None and x['first_250mm_3']is None for x in items),
               pos_before_rot=int(sum(x>0 for x in dt)),median_delay=None if not dt else float(np.median(dt)))
    summary=dict(train=summarize(demonstrations),prior=summarize([r for r in report if r['anchor']]),measured=summarize([r for r in report if not r['anchor']]))
    print(summary)
    write('right-error-order.json',dict(criterion='3 consecutive queries with absolute previous-target gap right hand >250 mm and angle >60 degrees. Also report 11 consecutive queries exceeding reference 99th percentile, separately by modality. No causation or independent scene count implied. First 1200 ticks only, two reused development scenes. Failed partial streams excluded.',per_query_p99=thresholds,summaries=summary,rows=report))
if __name__=='__main__':torch.set_num_threads(1);inspect()
