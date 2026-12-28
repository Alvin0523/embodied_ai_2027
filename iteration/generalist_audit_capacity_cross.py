"""Closed-loop cross-reference transfer check at two matched assisted initializations only."""
import numpy as np
from generalist_audit_capacity_live import D,ROOT,INITIAL,read,write
from generalist_audit_prefix import summary,compare,load
from generalist_audit import digest
def main():
    experts=[load(e)[1][:1200]for e in (67,541)]
    out=dict(experts=[summary(e)for e in experts],limits='Two assisted initializations each. Relative wrist-target error in mm and command error mixed norm. No competition score or population inference. Missing event coded as 1200.')
    for root,job in [(INITIAL,'96110'),(ROOT,'96140')]:
        receipt=read(D/f'fromzero-{job}.json')['rows']
        assert all(r.get('verified',False) for r in receipt)and len(receipt)==2
        live=[np.load(root/job/str(i)/'physical.npz')['issued']for i in range(2)]
        out[job]=dict(rows=[],cross={k:np.round(v[0],2).tolist()for k,v in compare(*live).items()})
        for a,r in zip(live,receipt,strict=True):
            e=r['episode'];c=r['comparison']
            x=summary(a)
            x.update(episode=e,error_to_067_and_541={k:np.round(v,2).tolist()for k,v in compare(np.stack(experts),a).items()},contacts=c['contact_ticks'],first_target_10mm=c['first_target_10mm'],peak_deg=c['hinge_live']['peak_deg'])
            print(job,e,x['right_rise'],x['reverse'],x['drive_mm'],x['error_to_067_and_541']['120'],x['error_to_067_and_541']['300'])
            out[job]['rows'].append(x)
        print('cross',out[job]['cross']['120'],out[job]['cross']['300'])
    print('references',out['experts'])
    write('capacity-cross-diagnostic.json',out)
if __name__=='__main__':main()
