"""Static RGB support in all 802 training origins. Read no other demonstration split."""
import csv,json
import numpy as np,cv2
from generalist_codec_domain_projection import demo,ROOT
def measure(ref,img,rect,radius=28):
    x,y,w,h=rect
    x0=max(0,x-radius);y0=max(0,y-radius)
    small=ref[y:y+h,x:x+w]
    wide=img[y0:y+h+radius,x0:x+w+radius]
    score=cv2.matchTemplate(wide,small,cv2.TM_CCOEFF_NORMED)
    yy,xx=np.unravel_index(score.argmax(),score.shape)
    return np.r_[xx+x0-x,yy+y0-y,score[yy,xx]]
def main():
    inp=json.loads((ROOT/'domain-projection.json').read_text())['groups']['train']
    patches={key:v['rect'] for key,v in inp['matches'].items()}
    ids=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split']=='train']
    assert len(ids)==802 and any(r['episode']=='67' for r in ids)
    ref=demo(67)
    values=[]
    for r in ids:
        img=demo(int(r['episode']))
        scores=[measure(ref,img,patch) for patch in patches.values()]
        values.append(scores)
    z=np.asarray(values)
    out={'keys':list(patches),'reference':67,'count':len(ids),'episodes':[int(r['episode']) for r in ids],'matches':z,'summary':{}}
    for k in ('all','1','2','3','4'):
        loc=[j for j,r in enumerate(ids) if k=='all' or k==r['batch']]
        t=z[loc]
        d=np.abs(t[:,:,:2]).max(-1)
        c=t[:,:,2]
        strong=(c>.7)
        near=(d<=4)&strong
        both=near[:,:3].sum(1)>=2
        all3=near[:,:3].sum(1)==3
        aff=strong[:,:3].sum(1)>=2
        out['summary'][k]=dict(n=len(t),high_corr_2of3=int(aff.sum()),near4px_2of3=int(both.sum()),near4px_3of3=int(all3.sum()),
                  distance_stats_px=np.quantile(d,[.5,.9,.95],axis=0),corr_stats=np.quantile(c,[.05,.5],axis=0))
        print(k,len(t),'strong 2/3',int(aff.sum()),'strong near 2/3',int(both.sum()),'strong near 3/3',int(all3.sum()),'d50/95',np.quantile(d,[.5,.95],axis=0),'corr5',np.quantile(c,.05,axis=0))
    out['note']='Unsigned max coordinate translation relative to episode 67, median and upper quantiles over all first training frames. Search radius 28 pixels limited by image edges. Patches selected using the nominal anchor projection. This estimates visual support only. Weak texture and moving grippers can affect matches.'
    (ROOT/'domain-allstarts.json').write_text(json.dumps(out,default=lambda a:np.asarray(a).tolist())+'\n')
if __name__=='__main__':main()
