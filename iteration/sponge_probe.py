from finish_policy import Specialist,torch,np,cv2,CAMS,ROOT
from pathlib import Path
import json
torch.set_num_threads(2);cv2.setNumThreads(1)
net=[Specialist(i,'cpu') for i in (1,3)]
for k in (0,1,4,5):
 d=next((ROOT/'assisted').glob(f'a4-{k}-*'))
 r=json.loads((d/'summary.json').read_text())
 z=np.load(d/'robot.npz')
 caps=[cv2.VideoCapture(str(next(d.rglob(c+'_camera_rgb.mp4')))) for c in ['first_person','right_hand']]
 for shift in (84,136,228):
  t=r['release_tick']+shift;j=t//4
  assert t/50>r['scores']['3_part_in_box_stable']
  raw=torch.tensor(z['q'][j]).float()[None];prev=torch.tensor(z['prev'][j]).float()[None]
  obs={}
  for c,b in zip(caps,[CAMS[0],CAMS[2]]):
   c.set(1,t);obs[b]=c.read()[1][:,:,::-1]
  for p,m in zip((1,3),net):
   y,f,drop,grab,view=m.infer(obs,raw,prev)
   print(k,shift,p,'view,grab',np.round([view,grab],3),'mm',((y[0,3:6]-prev[0,7:10])*1000).numpy().round(1),'v',y[0,18:21].numpy().round(3),'stop',f[0,2]>0,flush=True)
 for c in caps:c.release()
