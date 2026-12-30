"""Sensor fault tests on head-camera recordings. No control inputs or scene changes."""
import sys,json
import cv2,numpy as np
from settled_lid import SettledEvidence
from confirm_watch import S,O,read,atomic
def replay(stage):
    totals=[]
    for f in sorted((S/stage).glob('*/summary.json')):
        r=read(f);t=r['scores'].get('1b_lid_stable_open')
        inp=cv2.VideoCapture(str(next(f.parent.rglob('first_person_camera_rgb.mp4'))))
        cases=['clean','frozen','missing','dim','occluded','offset']
        gs={name:SettledEvidence() for name in cases}
        first={name:None for name in cases}
        # Start the outage just before the old decision, or at the lift on failures.
        cut=max(0,(r['permit'] or 400)-64)
        frozen=None
        for i in range(r['steps']):
            assert inp.grab()
            if i%4:continue
            ok,x=inp.retrieve()
            assert ok
            rgb=cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
            if i==cut:frozen=rgb
            for name in cases:
                if first[name] is not None:continue
                y=rgb
                if name=='frozen' and i>=cut:y=frozen
                if name=='missing' and i>=cut:y=np.zeros_like(rgb)
                if name=='dim':y=cv2.convertScaleAbs(rgb,alpha=.65)
                if name=='occluded':
                    y=rgb.copy();y[:,y.shape[1]*9//20:y.shape[1]*11//20]=0
                if name=='offset':
                    y=np.pad(rgb,((0,0),(16,0),(0,0)),mode='edge')[:,:rgb.shape[1]]
                if gs[name].update(y)[1]:first[name]=i
        inp.release()
        totals.append(dict(stage=stage,k=r['k'],stable=t,cut=cut,first=first))
        print(stage,r['k'],first,flush=True)
    return totals
def test(stages):
    cv2.setNumThreads(1)
    totals=[r for stage in stages for r in replay(stage)]
    summaries={}
    for name in totals[0]['first']:
        unlock=[r for r in totals if r['first'][name] is not None]
        early=[r for r in unlock if r['stable'] is None or r['first'][name]/50<r['stable']]
        fault=[r for r in unlock if r['first'][name]>=r['cut']] if name in ['frozen','missing'] else []
        summaries[name]=dict(n=len(totals),unlocked=len(unlock),early=len(early),during_outage=len(fault))
    obj={'stages':stages,'results':summaries,'review':totals}
    atomic(O/('GalBot-camera-stress-'+stages[-1]+'.json'),json.dumps(obj,indent=2))
    print(summaries)
if __name__=='__main__':test(sys.argv[1:])
