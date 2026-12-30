from recheck_anchor import *
def heights(ep):
    assert record(int(ep))['split']=='train'
    with np.load(f'out/finish/cache/{ep:03d}.npz') as z:u,v=int(z['u']),int(z['v'])
    _,a,_=load(int(ep));y=tips(a[u:min(u+270,v)])
    return np.percentile(y[:,2],95),np.percentile(y[:,2],95)-y[0,2]
if __name__=='__main__':
    z=np.load('out/recheck/envelope.npz');train=z['arr_0'][z['arr_1']==0]
    with ThreadPoolExecutor(5) as ex:data=np.array(list(ex.map(heights,train)))
    print(data.shape,np.percentile(data,[25,50,75,90,95],axis=0))
    np.savez('out/recheck/heights.npz',data=data,train=train)
