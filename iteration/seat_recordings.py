from seat_check import *
import concurrent.futures as cf
cv2.setNumThreads(1)
def frames(f):
    r=json.loads(f.read_text());t=r['release_tick']
    if not t:return
    z=np.load(f.parent/'robot.npz')
    v=cv2.VideoCapture(str(next(f.parent.rglob('first_person_camera_rgb.mp4'))))
    v.set(1,t);crops=[];keys=[]
    for j in range(t,min(t+260,len(z['q'])*4)):
        if not v.grab():break
        if j%4:continue
        idx=j//4
        b=crop(v.retrieve()[1][:,:,::-1],z['q'][idx])
        if b is None:continue
        patch,pos,angle=b
        crops.append(patch);keys.append([j-t,z['g'][idx,1],*pos,angle])
    v.release()
    np.savez(F/'seat-traces'/(f.parent.name[:4]+'.npz'),im=crops,key=keys,box=r['scores'].get('3_part_in_box_stable',-1),tick=t)
if __name__=='__main__':
    (F/'seat-traces').mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(2) as p:list(p.map(frames,sorted((F/'assisted').glob('a[234]-*/summary.json'))))
