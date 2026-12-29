"""Calibrate a first-wall risk alarm from prior unassisted development attempts.

Supply GalBot-grasp-clearance.json from the public measurement extractor.
Keep later trials separate. They contribute no examples to the fitted weights.
"""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from feedback_tilt import folded_inputs,FOLDED_RISK,APPROACH_LIMIT


def fit(x,y):
    def loss(w):
        f=x@w
        nll=np.sum(np.logaddexp(0.,f)-f*y)
        return nll+.5*(w[1:]@w[1:]),x.T@(expit(f)-y)+np.r_[0.,w[1:]]
    result=minimize(loss,np.zeros(x.shape[1]),jac=True,method='BFGS')
    assert result.success
    return result.x


def main(path):
    features=[];targets=[];groups=[];sources=[];angles=[]
    for key,s in json.loads(path.read_text()).items():
        a=s['data']
        i=a['tick'].index(s['wall'])
        if a['elbow'][i]>=-2.55 or not a['valid'][i]:continue
        features.append(folded_inputs(a['u'][i],a['grip'][i],a['tilt'][i]))
        targets.append(int(not s['hit']))
        groups.append(s['scene'])
        sources.append(int(key.split('/')[1]))
        angles.append(a['tilt'][a['tick'].index(s['contact']-36)])
    x,y,group,source,pose=map(np.asarray,(features,targets,groups,sources,angles))
    train=source<=103210
    assert train.sum()==49 and y[train].sum()==13
    w=fit(x[train],y[train])
    angle=float(np.median(pose[train&(y==0)]))
    print('weights',w.tolist(),'median of credited approaches',angle)
    np.testing.assert_allclose(w,FOLDED_RISK,atol=1.e-6)
    assert abs(angle-APPROACH_LIMIT)<1.e-7
    pred=expit(x@w)
    for scene in np.unique(group[train]):
        sel=train&(group!=scene)
        held=train&(group==scene)
        pred[held]=expit(x[held]@fit(x[sel],y[sel]))
    for label,selection in [('grouped',train),('later through 104006',(source>103210)&(source<=104006))]:
        alarm=selection&(pred>=.65)
        print(label,'total',int(selection.sum()),'warned misses',int(y[alarm].sum()),'of',int(y[selection].sum()),
              'warned credits',int((1-y[alarm]).sum()),'of',int((1-y[selection]).sum()))


if __name__=='__main__':
    main(Path(sys.argv[1]))
