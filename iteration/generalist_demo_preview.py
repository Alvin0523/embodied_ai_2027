"""Inspect synchronized source frames and measured wrist poses in train episodes."""
from pathlib import Path
import sys
import cv2,numpy as np
import torch
from ground_data import load,record
from geometry import fk

OUT=Path('out/recheck/generalist-demo')


def preview(index):
    assert record(index)['split']=='train'
    root,a,q=load(index)
    u=int(np.load(f'out/finish/cache/{index:03d}.npz')['u'])
    wrist=fk(torch.tensor(q))[:,0,1].numpy()
    tip=wrist[:,:3,3]-.21*wrist[:,:3,0]
    captures=[cv2.VideoCapture(str(next((root/'videos'/('observation.images.'+cam+'_camera_rgb')).rglob('*.mp4'))))
              for cam in ('first_person','right_hand')]
    for cap in captures:
        assert abs(cap.get(5)-30)<.01
        cap.set(1,u-30)
    cells=[]
    for t in range(u-30,u+1111):
        for cap in captures:
            assert cap.grab()
        if (t-u)%60!=30:
            continue
        head,hand=[cap.retrieve()[1] for cap in captures]
        both=np.hstack([cv2.resize(head,(224,168)),cv2.resize(hand,(168,168))])
        both=cv2.copyMakeBorder(both,0,24,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(both,f'{t}  local tip z {tip[t,2]:.3f}  jaw {q[t,69]:.3f}',(4,186),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,(240,245,255),1,cv2.LINE_AA)
        cells.append(both)
    for cap in captures:cap.release()
    cv2.imwrite(str(OUT/f'{index}.jpg'),np.vstack([np.hstack(cells[j:j+4]) for j in range(0,len(cells),4)]))
    print(index,root)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for i in sys.argv[1:]:
        preview(int(i))
