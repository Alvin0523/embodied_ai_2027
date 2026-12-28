"""Examine train-held-out prediction residuals for acquisition timing and label-frame mismatch."""
from generalist_codec_observe import *
def endpoints(a):
    offsets=torch.arange(-8,9)
    pairs=[]
    for e in a['episode'].unique():
        f=f'{e.item():03}'
        data=load(OPEN/'train'/f'{f}.pt')
        assert data['split']=='train' and data['measured']
        t=a['ix'][a['episode']==e][:,None]+offsets
        assert data['pad_mask'][t].all() and t.min()>=0
        with np.load(BASE/'intent/opening/tracks'/f'{f}.npz')as path:
            pad=torch.from_numpy(path['outer'][t.numpy()]).double()
        pairs.append(pad-data['pads'][t].double())
    bar=torch.cat(pairs)
    assert abs(bar[:,8]-a['bar'].double()).max()<1e-6
    return offsets,bar
def main():
    torch.set_num_threads(1)
    a=load(ROOT/'meta.pt');pred=load(ROOT/'oof.pt')
    offsets,bar=endpoints(a)
    movement=(bar[:,16]-bar[:,0]).norm(dim=-1).mean(1)*1000
    err={};reports={}
    for name in ('head4','head8','all4','wrists4'):
        p=pred[name][:,6:].double().reshape(-1,1,2,3)
        e=(p-bar).norm(dim=-1).mean(2).numpy()*1000
        groups={'all':np.ones(len(e),bool),'moving':(movement.numpy()>40),'stationary':(movement.numpy()<10)}
        for tag,sel in groups.items():
            d=e[sel]
            if not len(d):continue
            j=d.mean(0).argmin()
            reports[name+'/'+tag]=dict(n=len(d),mean=d.mean(0),median=np.median(d,axis=0),best=int(offsets[j]))
            if tag!='stationary':print(name,tag,len(d),int(offsets[j]),np.round(d.mean(0)[::2],2),flush=True)
    emit(ROOT/'lag.json',dict(offsets=offsets.numpy(),results=reports,
         note='Held-out bar-position predictions at image query t compared with measured bar coordinates at t+k in each frame. A loose screen for large offset only. Predictive shrinkage, robot motion, and episode alignment can bias the estimated best k by a few ticks. Moving subset requires >40 mm average bar-coordinate change across a 16-tick interval.'))
if __name__=='__main__':main()
