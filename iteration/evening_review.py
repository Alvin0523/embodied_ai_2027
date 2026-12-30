"""Offline diagnostic only. Evaluates the first changed action on each recorded history."""
from intent_pick_audit import *
from evening_budget import BASE,alive
from intent_recenter import Recenter
def review(path):
    r=read(path/'summary.json')
    q=np.load(path/'robot.npz')
    z=np.load(path/'trace.npz')
    gate=z['guard']
    enabled=np.where(gate[:,2]>0)[0]
    if not len(enabled):return
    first=max(0,int(enabled[0])-2)
    last=int(enabled[-1])+1
    clips={k:cv2.VideoCapture(str(next(path.rglob(k+'.mp4')))) for k in CAMS}
    for v in clips.values():
        assert abs(v.get(cv2.CAP_PROP_FPS)-50)<.01
        v.set(cv2.CAP_PROP_POS_FRAMES,4*first)
    with patch('aim_policy.Aimed',lambda k:Aimed(k,device='cpu')):
        m=Focused(MultiPickup(False,device='cpu'),'veto')
    adjust=Recenter(m)
    results=[]
    for j in range(first,last):
        obs=dict(joint_pos=q['q'][j],gripper_pos=q['g'][j],actions=q['prev'][j])
        for k,v in clips.items():
            ok,bgr=v.read()
            assert ok
            obs[k]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            for _ in range(3):v.grab()
        if not gate[j,2]:
            adjust.observe(obs);continue
        out=adjust.predict(obs)
        a=m.log[-1]
        results.append(dict(t=j*4,ask=a[4],allowed=a[5],view=a[1]))
        if adjust.events or a[5]:break
    for v in clips.values():v.release()
    row=dict(scene=r['scene'],mode=r['mode'],permission=r['permission'],window=len(enabled),
        requested=sum(x['ask'] for x in results),last_tick=results[-1]['t'],would_adjust=bool(adjust.events),
        would_close=bool(results[-1]['allowed']),details=adjust.events)
    print(path.name,row,flush=True)
    atomic(BASE/'review'/('pre-'+path.name+'.json'),json.dumps(row,indent=2))
if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(1)
    for s in sorted((BASE.parent/'intent-goal'/'93270').glob('*/summary.json')):
        if not alive():break
        if read(s)['permission'] is not None:review(s.parent)
