"""Separate transfer diagnostics. No scorer or training tensor enters the actor."""
import hashlib
from hybrid_drop_fit import *


def main():
    z=np.load(D/'TRAIN.npz')
    ids=np.repeat(z['ep'],3)
    p=z['wrist'][:,:3].reshape(-1,3)
    rot=z['rot'][:,:3].reshape(-1,3,3)
    grip=z['gripper'][:,:3].reshape(-1)
    target=z['object'][:,:3,:3].reshape(-1,3)
    tip,x=build(rot,grip,3)
    y=target-p-tip
    estimates=np.empty_like(y)
    sign=[]
    for j in range(5):
        tr=ids%5!=j;ev=~tr
        assert not set(ids[tr]).intersection(ids[ev])
        W=fit(x[tr],y[tr])
        estimates[ev]=x[ev]@W+tip[ev]+p[ev]
        source=(z['ep']%5!=j)&(z['cues'][:,9]>.54)
        check=(z['ep']%5==j)&(z['cues'][:,9]>.54)
        settled=z['object'][:,3,:2]
        adjust=np.median((settled-z['cues'][:,6:8])[source],axis=0)
        prior=np.median(settled[source],axis=0)
        for i in np.flatnonzero(check):
            obs=estimates[3*i+2]
            d=z['cues'][i,6:8]+adjust-obs[:2]
            norm=np.linalg.norm(d)
            if not (.040<norm<.10 and .800<obs[2]<.87):continue
            nudge=d*min(.35,.016/norm)
            true=z['object'][i,2,:2]
            def change(t):
                return 1000*(np.linalg.norm(t-true-nudge)-np.linalg.norm(t-true))
            sign.append([int(z['ep'][i]),change(prior),change(settled[i])])
    def metric(a):
        return np.percentile(a,[50,90]).tolist()
    mm=(estimates-target)*1000
    xy=np.linalg.norm(mm[:,:2],axis=1)
    records=json.loads((D/'checks.json').read_text())
    inspected=records[:61]
    def counts(rows):
        return {key:dict(n=len(arr),flagged=sum(r['shift'] is not None for r in arr))
                for key,outcome in [('placed',True),('missed',False)]if (arr:=[r for r in rows if bool(r['pack'])==outcome])}
    angle=json.loads((D.parent/'seat-replay.json').read_text())
    seat=[dict(supported=sum(r['outcomes'][k]=='supported'for r in angle),
               unsafe=sum(r['outcomes'][k]=='unsupported'for r in angle)) for k in range(2)]
    paths=[D/'TRAIN.npz',D/'archive.npz',D/'archive.json',D/'proposal.json',
           D.parent/'fit.json', D.parent/'seat-replay.json', D/'checks.json',
           Path('iteration/hybrid_sponge.py'),Path('iteration/hybrid_sponge_seat.py'),Path('iteration/hybrid_drop.py')]
    obj=dict(columns=['TRAIN episode','distance change to settled median mm','distance change to own settled point mm'],
             caveats=['Five grouped TRAIN folds, three queries per episode at release minus 32, minus 8 and 0.',
                'Single-frame TRAIN direction check assumes rigid horizontal movement of the held part. No dynamics.',
                'Archive labels used after prediction only. Historical development cases informed the proposed thresholds.',
                'Recorded release positions cannot establish the causal effect of a different command.'],
             train=dict(episodes=len(set(ids)),rows=len(xy),xy_median_p90_mm=metric(xy),
               z_median_p90_mm=metric(abs(mm[:,2])),single_frame_projections=sign),
             counts=counts(inspected),uninspected_at_freeze=counts(records[61:]),
             by_scene={s:counts([r for r in inspected if r['scene']==s])for s in sorted(set(r['scene']for r in inspected))},
             seat=dict(n=len(angle),packed=sum(bool(r['pack']) for r in angle),AngleSeat=seat[0],RegisteredSeat=seat[1]),
             pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in paths})
    (D/'validation.json').write_text(json.dumps(obj,indent=2))
    print(obj['counts'],obj['uninspected_at_freeze'],obj['seat'])
    print('TRAIN median/p90',obj['train']['xy_median_p90_mm'],'associations',len(sign),np.sum(np.array(sign)[:,1:]<0,axis=0))


if __name__=='__main__':main()
