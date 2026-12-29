"""Predict the empty box when the carrying arm hides the sponge. Compare the occupied tray to training views."""
from tray_geometry import *
F=Path('out/finish')
def aligned(im):
    result=border(im)
    if result is None:return None
    o,u,v=result
    xy=o+np.arange(-280,300)[None,:,None]*u+np.arange(127)[:,None,None]*v
    rect=cv2.remap(im,xy.astype('f'),None,cv2.INTER_LINEAR)
    g=rect.mean(2).astype('f').clip(140.,240.)
    # Whiten changes in lighting without letting a dark silhouette dominate.
    a=np.clip(cv2.GaussianBlur(g,(3,3),1)-cv2.GaussianBlur(g,(21,21),5),-16.,16.)
    return o,u,v,a
def match(a,template):
    # Allow a small difference in scale or viewpoint. Coordinates along the table edge.
    res=cv2.matchTemplate(a,template,cv2.TM_CCOEFF_NORMED)
    _,score,_,(x,y)=cv2.minMaxLoc(res)
    return x+58-280+230,y+54,score
class OtherTray:
    def __init__(self):
        self.template=np.load(F/'occupied.npy')
    def locate(self,im):
        info=aligned(im)
        if info is None:return None
        o,u,v,arr=info
        x,y,confidence=match(arr,self.template)
        if not 15<x<275:return None
        return world(o+u*x+v*62),confidence
def main():
    cv2.setNumThreads(1)
    d=np.load(F/'rim-data.npz')
    keep=d['guided']&(d['conf']>=2.)
    imgs=[];data=[]
    for i in np.flatnonzero(keep):
        with np.load(F/'rim'/('%03d.npz'%d['ep'][i])) as z:
            proj=rectify(z['im'],camera(z['raw']))
        o,u,v,a=aligned(proj)
        x=round(float((screen(d['goal'][i])-o)@u))
        data.append((a,x,d['dev'][i]))
        start=280+x-230-58
        if start>=0 and not d['dev'][i] and d['conf'][i]>4.:
            imgs.append(a[8:116,start:start+116])
    template=np.mean(imgs,axis=0)
    print('training patches',len(imgs))
    for j in range(3):
        imgs=[]
        for a,x,dev in data:
            if dev:continue
            pred,py,s=match(a,template)
            if s>.32 and abs(pred-x)<18:
                start=280+pred-230-58
                imgs.append(a[py-54:py+54,start:start+116])
        print('aligned',len(imgs))
        if not imgs:break
        template=np.mean(imgs,axis=0)
    for dev in (False,True):
        z=np.array([[match(a,template)[0]-x,match(a,template)[2]] for a,x,v in data if v==dev])
        for k in (.32,.46,.54):
            mask=z[:,1]>k
            print('dev',dev,k,mask.sum(),len(z),np.round(np.percentile(np.abs(z[mask,0])/350,[50,90,100]),3) if mask.any() else None)
    np.save(F/'occupied.npy',template)
if __name__=='__main__':main()
