"""Aggregate the first deployed grip-reference models' own pre-slip states. One round."""
from recheck_dagger import *
def fit(k):
    with np.load(R/'models'/f'anchor-demo-{k}.npz') as data:z=dict(data)
    with np.load(R/'envelope.npz') as d:
        tr=d['arr_1']==0
        demos=-np.stack([d['arr_'+str(i)][tr,:2] for i in (2,3,4)],1).reshape(-1,2)
    with np.load(R/'heights.npz') as h:
        assert len(h['train'])==712
        high=float(np.median(h['data'][:,0]))
    def grab(ids):
        parts=[]
        for case in ids:
            p=next((W/'assisted').glob(case+'-*'))
            info=json.load(open(p/'summary.json'));assert info['valid']
            if case.startswith('w5'):assert info['anchor']=='demo'
            parts.append(query(p)[0])
        return np.concatenate(parts)
    x=grab(['w5-0','w5-1'])
    test=grab(['w2-0','w2-2'])
    def expert(x):return teacher(x,z['gain'],z['cap'])
    def err():return float(np.linalg.norm(predict(test,z)-expert(test),axis=1).mean())
    old=err()
    def phi(v):return np.tanh(v@z['a']+z['b'])-np.tanh(z['b'])
    m=phi(demos);v=phi(x);wt=.4*len(demos)/len(x)
    z['w']=np.linalg.solve(m.T@m+wt*v.T@v+.1*np.eye(len(z['b'])),m.T@expert(demos)+wt*v.T@expert(x))
    result=dict(seed=k+1911,labels=len(x),high=high,before=old,after=err(),teacher='grip displacement feedback')
    assert 1.26<high<1.48 and np.isfinite(z['w']).all()
    np.savez(R/'models'/f'anchor-onpolicy-{k}.npz',**z)
    atomic(R/'results'/f'onpolicy-{k}.json',json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':fit(int(sys.argv[1]))
