"""Estimate which arm leads as the lid begins to reveal the dark chamber in a demonstration."""
import numpy as np
def roles(d):
    ee=d['episode'].numpy()
    label=np.zeros((len(ee),2),dtype=np.float32)
    seen={}
    for e in np.unique(ee):
        j=np.flatnonzero(ee==e)
        t=d['ix'][j].numpy()
        p=d['arm'][j].numpy()
        q=d['points'][j].numpy()
        central=(d['images'][j,0,18:51,29:51].numpy()<90).sum((1,2))/22
        for i in range(3,len(j)-2):
            if t[i]<156 or t[i]>370:continue
            base=np.min(central[i-3:i])
            if min(central[i:i+2])<base+1.8:continue
            # Measure positive motion on the first opening, not late support after a hand change.
            dz=p[i:i+2][:,[2,5]].max(0)-p[i-3:i][:,[2,5]].min(0)
            if dz.max()<.04:continue
            l=dz[0]>dz[1]+.025 and p[i,2]>p[i,5]-.035
            if l:
                label[j,0]=1
                visible=bool(q[i-3:i+2,9].max())
                label[j,1]=visible
                seen[int(e)]=(int(t[i]),int(t[i-2]),visible)
            break
    return label,seen
