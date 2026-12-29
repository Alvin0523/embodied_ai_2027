"""Motion-gated last-wall checks and optional offline replay on development traces."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np
from feedback_pair_worker import cases
from hybrid_launch import plan_for
from galbot_client.hybrid_backend import Profile
from feedback_wipe import defer_touch,advancing_unloaded


def plan():
    base={r['scene']:r for r in plan_for('whole-verified')}
    r=plan_for('whole-glide')
    assert len(base)==len(r)==20
    for j in range(10):assert cases(r,j)==(2*j,2*j+1)
    for trial in r:assert trial==dict(base[trial['scene']],glide=True)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,glide=True)
    Profile(**opts)
    for other in (dict(wall='travel'),dict(glide=1),dict(surface_checks=False)):
        try:Profile(**{**opts,**other})
        except ValueError:continue
        raise AssertionError(other)



def checks():
    m=np.tile([.00068,.0054,.0017],(5,1))
    # The image ticks can be absolute and the approach ticks local.
    r=[dict(tick=6116+4*i,fresh=True,aligned=True,state='held',
            detection=[45,52,27],angle=1.285) for i in range(6)]
    f=dict(face='y_pos',approach=200)
    assert advancing_unloaded(m,r)
    assert not advancing_unloaded(m[:4],r)
    assert not advancing_unloaded(m,r[1:])
    for k,v in (('angle',1.284),('angle',float('nan')),('tick',0),('detection',None),
                ('fresh',False),('aligned',False),('state','lost')):
        old=r[2]
        r[2]=dict(old,**{k:v})
        assert not advancing_unloaded(m,r)
        r[2]=old
    for c,v in ((0,.00027),(1,.008),(1,-.004),(2,.004),(0,np.nan)):
        m2=m.copy()
        m2[-2,c]=v
        assert not advancing_unloaded(m2,r)
    for extra in (dict(face='x_pos'),dict(face='y_neg'),dict(prior_press={'reason':'dwell'}),
                  dict(approach=None),dict(approach=0)):
        assert not defer_touch(dict(f,**extra),500,.255,m,r)
    assert not defer_touch(f,500,.302,m,r)
    assert not defer_touch(f,500,.201,m,r)
    assert defer_touch(f,500,.252,m,r)
    assert defer_touch(f,520,.256,m,r)
    assert not defer_touch(f,524,.280,m,r)
    assert not defer_touch(f,624,.261,m,r)
    assert f['glide_rejections']==2 and f['glide_start']==500


def replay(path):
    # The captured last-wall windows use the seat estimate as origin. This
    # tests the sensor signature. The live controller recomputes all terms.
    d=json.loads(Path(path).read_text())
    examples=Counter()
    for key,item in d.items():
        a=item['data']
        i=a['tick'].index(item['contact'])
        j=a['tick'].index(item['wall'])
        if i-j<5:continue
        ix=range(i-5,i+1)
        gate=[dict(tick=a['tick'][k],fresh=a['valid'][k],aligned=True,state='held',
                   detection=[1.,2.,3.],angle=a['grip'][k]) for k in ix]
        m=np.asarray([(a['y'][k]-a['y'][k-1],a['lateral'][k],
                       abs(a['grip'][k]-a['grip'][j])) for k in range(i-4,i+1)])
        f=dict(face='y_pos',approach=item['wall'])
        trigger=defer_touch(f,item['contact'],a['y'][i],m,gate)
        examples[bool(item['hit']),trigger]+=1
    print('Historical first contacts by (wall credited, signature)',dict(examples))
    if len(d)==268:
        assert examples[False,True]==10 and examples[True,True]==0

if __name__=='__main__':
    plan()
    checks()
    if len(sys.argv)>1:replay(sys.argv[1])
    print('Glide gates, contact bounds and unchanged 20-start plan OK')
