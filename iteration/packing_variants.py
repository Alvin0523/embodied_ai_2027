"""Matched assisted release comparisons. Only visual tray memory, prior commands and gripper information.
No evaluation labels, object states or future observations determine an adjustment.
"""
import numpy as np
def shift_xy(log,mode):
    if mode=='settle':return np.zeros(2)
    if mode not in ('center','fine'):raise ValueError(mode)
    last=np.asarray(log)[-3:]
    assert len(last)==3
    residual=np.median(last[:,1:3]-last[:,3:5],axis=0)
    cap=.018 if mode=='center' else .009
    return residual*min(.5,cap/max(np.linalg.norm(residual),1e-6))
def block(old,release,shift):
    # Same 0.48 s dwell and base stop in each treatment. Never close an already open hand.
    assert old[15]<0 and release[15]>0
    extra=np.tile(old,(24,1))
    x=np.minimum(np.arange(1,25)/16.,1.)
    extra[:,7:9]+=(x*x*(3-2*x))[:,None]*shift
    extra[:,16:]=0
    return extra
def adjust(src,r,t,cmd,mode):
    assert t%4==0 and (cmd[t:,15]>0).all()
    shift=shift_xy(np.load(src.parent/'rim.npy'),mode)
    extra=block(cmd[t-1],cmd[t],shift)
    post=cmd[t:].copy()
    x=np.clip((np.arange(len(post))-32)/32,0,1)
    post[:,7:9]+=(1-x*x*(3-2*x))[:,None]*shift
    post[:,16:]=0
    return np.concatenate([cmd[:t],extra,post])
if __name__=='__main__':
    from packing_replay import recorded
    for k in ['C53-4','C55-7','C54-10','C54-6','C26-4','C31-2','C32-8','C35-5','C37-0','C38-12','C39-5','C42-1','C42-4','C44-9','C50-4','C51-7','C55-4']:
        src,r,t,cmd=recorded(k)
        for mode in ['settle','center','fine']:
            a=adjust(src,r,t,cmd,mode)
            assert np.array_equal(cmd[:t],a[:t]) and len(a)==len(cmd)+24
            assert np.all(a[t:t+24,15]<0) and np.all(a[t+24:,15]>0)
            assert np.abs(np.diff(a[t-1:t+24,7:9],axis=0)).max()<.002
            assert np.max(np.linalg.norm(a[t+24:,7:9]-cmd[t:,7:9],axis=1))<=.01801
            assert np.isfinite(a).all() and not a[t:,16:].any()
    print('Passed 51 adjustment checks across 17 release records.')
