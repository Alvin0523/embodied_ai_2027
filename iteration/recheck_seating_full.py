"""Compare camera checks using released actions and post-hoc labels only."""
from seat_guard import Seated
from seat_check import crop
from wipe_next import *
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
cv2.setNumThreads(1)
def case(path):
    r=read(path)
    tick=r['release_tick'];gate=r.get('sponge_permit')
    box=r['scores'].get('3_part_in_box_stable')
    goal=box if placed(r) else None
    with np.load(path.parent/'robot.npz') as d:q,g=d['q'],d['g'][:,1]
    cap=cv2.VideoCapture(str(next(path.parent.rglob('first_person_camera_rgb.mp4'))))
    cap.set(1,tick)
    lim=min(len(g)*4-1,gate if gate is not None else tick+800)
    modes=[Seated(False),Seated(True)]
    counters=[0]*2;first=[None]*2;visible=[0]*2
    for t in range(tick,lim+1):
        if not cap.grab():break
        if t%4 or t-tick<20:continue
        ok,img=cap.retrieve()
        if not ok:break
        rgb=cv2.resize(img[:,:,::-1],(640,480),interpolation=cv2.INTER_AREA)
        for j,m in enumerate(modes):
            patch=crop(rgb,q[t//4],rotated_hint=m.rotated_hint)
            visible[j]+=int(patch is not None)
            counters[j]=counters[j]+1 if m.vote(patch,g[t//4],t-tick) else 0
            if counters[j]>=4 and first[j] is None:first[j]=t/50
    cap.release()
    return dict(id=r['stage'][-3:]+'-'+str(r['k']),seed=r['scene_seed'],release=tick/50,valid=goal,views=visible,ready=first,early=[t is not None and (goal is None or t<goal) for t in first])
def main():
    paths=[]
    for i in range(14,52):
        for k,r in done(st(i)).items():
            if r.get('release_tick') is None or r.get('assisted'):continue
            paths.append(next((S/st(i)).glob(str(k)+'-*/summary.json')))
    with ThreadPoolExecutor(3) as pool:items=list(pool.map(case,paths))
    tallies=[]
    for j in range(2):
        tallies.append([sum(r['ready'][j] is not None and not r['early'][j] for r in items),sum(r['early'][j] for r in items)])
    total=sum(r['valid'] is not None for r in items)
    lines=['# Can the camera confirm a seated part?','',stamp()+f' · {len(items)} releases, including {total} verified placements · [Plan](GalBot-final-plan.md)','',
           'Replay the camera check on up to 16 seconds of recorded RGB and joints after release. Stop at the original sponge permission, if present. Keep the four consecutive votes and the stability thresholds. This tests the seating detector alone. The deployed system also checks arm withdrawal and image motion. The recorded video is compressed.','',
           f'Original detector found {tallies[0][0]}/{total} verified placements. Rotated hint found {tallies[1][0]}/{total}. Early or invalid detections were {tallies[0][1]} and {tallies[1][1]}.','',
           '| Attempt | Scene | Release | Verified box | Original views / rotated | Original vote | Rotated vote | Early or invalid |','|---|---|---|---|---|---|---|---|']
    for r in items:
        lines.append('| '+' | '.join(map(str,[r['id'],r['seed'],r['release'],r['valid'],' / '.join(map(str,r['views'])),*r['ready'],any(r['early'])]))+' |')
    atomic(O/'GalBot-seating-audit.md','\n'.join(lines)+'\n')
    atomic(O/'GalBot-seating-audit.json',json.dumps(items,indent=2))
    print(lines[6],len(items),[r for r in items if r['id'] in ('C51-7','C44-0','C50-4')],flush=True)
if __name__=='__main__':main()
