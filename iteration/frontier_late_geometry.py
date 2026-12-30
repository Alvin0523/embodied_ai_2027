"""Measure a geometric contact trigger without tuning on demonstration test episodes."""
import json
import numpy as np
import torch

from frontier_late_cache import O, split_ids
from frontier_late_grip import bounds, scan, score, sparse, thresholds, ROLES


def fit(rows,anchor):
    """Robust contact envelopes at the two weak events, one vote per episode."""
    output=[]
    for role in (0,1):
        # Close = local source pose, open hand. Release = loaded hand,
        # current height compared with first pickup, wrist settling, and
        # optional horizontal return to the pickup point estimated by odometry.
        features=([0,3,4,5,6,7,8,9,10,12,13] if not role
                  else [0,2,4,5,6,7,8,9,10,11]+([1] if anchor else []))
        windows=[]
        for row in rows:
            event=bounds(row,role)[1]-row['v']-1
            windows.append(row['x'][event-3:event+1,features].numpy().mean(0))
        values=np.stack(windows)
        center=np.median(values,axis=0)
        span=np.maximum(np.median(np.abs(values-center),axis=0)*1.4826,.002)
        output.append(dict(indices=features,center=center.tolist(),scale=span.tolist()))
    return output


def predict(rows,params):
    for row in rows:
        x=row['x'].numpy()
        p=[]
        for i,cfg in enumerate(params):
            delta=np.abs((x[:,cfg['indices']]-cfg['center'])/cfg['scale'])
            dist=delta.mean(1)
            fingers=x[:,0]
            ok=(fingers<.45 if not i else ((fingers>1.)&(fingers<1.665)))
            p.append(np.where(ok,1/(1+dist),0.))
        row['p']=np.column_stack(p)


def sensitivity_cut(calibration):
    # Lower decile of best eligible contact scores on withheld training episodes.
    levels=[]
    for role in (0,1):
        maxima=[]
        for row in calibration:
            lead,p=scan(row,role)
            maxima.append(p[lead<4].max(initial=0.))
        levels.append(float(np.quantile(maxima,.1,method='lower')))
    return levels


def summarize(rows):
    # Report anomalies with recorded demonstrations separately from the policy.
    y=np.stack([r['x'][r['j']-r['v']-1,:].numpy() for r in rows])
    pct=lambda values: np.percentile(values,[10,50,90]).round(4).tolist()
    return dict(episodes=len(rows),xy_proxy_separation_m=pct(y[:,1]),height_diff_m=pct(y[:,2]),
                previous_right_angle_rad=pct(y[:,0]),tip_lag_m=pct(y[:,6]),
                in_load_range=int(((y[:,0]>1.)&(y[:,0]<1.665)).sum()),
                xy_proxy_within_5cm=int((y[:,1]<.05).sum()))


def main():
    rows=torch.load(O/'geometry-windows.pt',map_location='cpu',weights_only=True,mmap=True)
    dev=[r for r in rows if r['dev']]
    alltrain=[r for r in rows if not r['dev']]
    calibration=alltrain[::10]
    cal_ids={r['ep'] for r in calibration}
    train=[r for r in alltrain if r['ep'] not in cal_ids]
    assert {r['ep'] for r in dev}==set(split_ids()) and len(dev)==44
    assert len(train)==617 and len(calibration)==69 and len({r['ep'] for r in rows})==730
    report=dict(train=summarize(train),calibration=summarize(calibration),dev=summarize(dev),
        units='P10/P50/P90 values over unique episodes at demonstrated release. XY compares '
        'estimated hand tips, never object centers. A 5 cm gap is a scale diagnostic only.',
        scope='The demonstration parquet contains joints and actions but no world eef_pos. '
        'The FK tip offset is -0.21 m along local x. Base displacement uses only prior legacy '
        'wheel commands with 0.02 s per tick, a drift-prone proxy. The timing protocol uses '
        'an 80 ms policy cadence projected onto 30 Hz demo frames. The two heads start after '
        'a demonstrated first sponge release and a demonstrated replacement close, respectively. '
        'No action execution. Earlier than 3 frames counts as premature and later than contact '
        'does not count. Thresholds were set on grouped train calibration only.',methods={})
    print('dev',report['dev'])
    for anchor in (False,True):
        method='with_xy' if anchor else 'height_only'
        params=fit(train,anchor)
        predict(calibration+dev,params)
        result=dict(envelopes=params)
        for label,cut in [('coverage',sensitivity_cut(calibration)),('conservative',thresholds(calibration))]:
            s=dict(cut=cut,first_block=sparse(dev,cut))
            print(method,label,cut,s['first_block'])
            for i,k in enumerate(ROLES):
                s[k]=score(dev,cut,i)
                print(k,{key:v for key,v in s[k].items() if key!='details'})
            result[label]=s
        report['methods'][method]=result
    (O/'geometry-trigger.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
