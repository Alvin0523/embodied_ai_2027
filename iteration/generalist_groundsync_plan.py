from pathlib import Path
from hashlib import sha256
import json
files=['iteration/'+n+'.py' for n in ['generalist_data','generalist_codec','generalist_model','generalist_fit','joint_features','joint_model','ground_native','generalist_displacements','generalist_motion','night_generalist_fit','night_generalist_motion_fit']]+['out/recheck/generalist/aligned-v1/stats.pt','out/recheck/generalist/aligned-v1/manifest.json','out/recheck/generalist/displacement-stats.pt','iteration/geometry.py','iteration/kinematics.json','iteration/ground_data.py']
files+=['iteration/'+x+'.py' for x in ['generalist_body','generalist_trajectory','generalist_trajectory_codec','generalist_trajectory_data','night_generalist_path_fit']]
files+=['out/recheck/generalist/tracks-v1/'+x+'.pt' for x in ['motion','stats','body']]
files+=['out/recheck/night-generalist-'+n+'/train/index.json' for n in ['edges','approach']]
files+=['iteration/generalist_pose.py','iteration/generalist_pose_codec.py','iteration/night_generalist_pose_b_fit.py','out/recheck/generalist/tracks-v1/poses.pt']
files+=['iteration/'+x+'.py' for x in ['generalist_balance','generalist_balance_rows','night_generalist_balance_fit','generalist_demo_training']]
files+=['out/recheck/night-generalist-dense/coverage.json']
files+=['out/recheck/generalist-demo/training-mix/'+x for x in ['queries.npz','cohorts.json']]
import numpy as np
files+=['iteration/'+x+'.py'for x in ['generalist_spatial','generalist_spatial_codec','generalist_spatial_train','generalist_render_verify','night_generalist_spatial_fit']]
files+=['out/recheck/generalist/tracks-v1/fixed-poses.pt']
R=Path('out/recheck/generalist-render')
files+=['iteration/'+x+'.py'for x in ['generalist_sync','generalist_groundsync_train','night_generalist_groundsync_fit']]
assert sha256((R/'sync-v15/index.json').read_bytes()).hexdigest()=='09a779af6c9c29200455211aea4f4ebabc158e89e4cf1248166553e2cd8aba06'
files+=[str(R/'sync-v15/index.json'),str(R/'sync-v15/stats.pt')]
files+= [str(R/'v2/95331/verified.json'),str(R/'targets-v1/stats.pt'),str(R/'targets-v1/index.json')]
labels=sorted((R/'targets-v1/train').glob('*.pt'))
assert len(labels)==216 and len({p.stem for p in labels})==216
files+=[str(p)for p in labels]
with np.load('out/recheck/generalist-demo/training-mix/queries.npz',allow_pickle=False)as f:
 measured=int(np.isin(f['union'][:,0],[int(p.stem)for p in labels]).sum())
print('Measured windows',measured)
sign={f:sha256(Path(f).read_bytes()).hexdigest() for f in files}
d=Path('out/recheck/night-generalist-groundsync');d.mkdir(exist_ok=True)
assert not (d/'job.id').exists()
rows=[]
for seed,examples,switches,draw in [(2519,457872,28607,'8424892d554101158b163580391fba77e9e3807e26f818494e42bd0af4eae1af'),
                                   (7193,457824,28553,'d63040740de32034fe907e652d28bd39c1631324c0f178a42e29f3d7b698c9cb')]:
    for name,split,sync in [('split',True,.65),('latent',True,0.),('shared',False,.65)]:
        frame='base';geo=.8
        rows.append(dict(kind='fit',name=f"groundsync-{name}-{seed}",source='native16',last=True,history=True,
                  schema=frame+'-local6',warp=True,positions=True,prior_pos=False,prior_rot=False,prior_noise=0.,
                  frame=frame,scene_loss=geo,measured_windows=measured,
                  use_prior=True,balanced=True,drop_prior=0.,omit_passive=True,drop_state=0.,
                  future=.35,path_loss=.65,grip_loss=.25,agreement=0.,trajectory_windows=334615,sync_loss=sync,separate_queries=split,seed=seed,flow_steps=4,batch=24,epochs=1,
                  views=['edges','approach','dense'],windows=366173,files=sign,
                  expected_draw=draw,examples=examples,switches=switches))
(d/'plan.json').write_text(json.dumps(rows,indent=2))
print('Matched plans',len(rows),len(sign))
