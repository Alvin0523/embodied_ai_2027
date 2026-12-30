from mv_matched import *
import json
assert pending()
keys=[('guardedC29',6),('guardedC31',7),('guardedC31',5),('guardedC32',9)]
plan=[]
for stage,k in keys:
    r=done(stage)[k]
    assert not r['premature'] and not r['grip_lost'] and r['scores']['3_part_in_box_stable']>=r['release_tick']/50
    src=next((S/stage).glob(str(k)+'-*/summary.json')).parent
    plan.append(dict(src=str(src),name=stage+'-'+str(k),seed=r['scene_seed']))
F=D.parent
plan=[dict(r,servo=servo) for servo in [False,True] for r in plan]
assert not (F/'a7.id').exists()
atomic(F/'a7.json',json.dumps(plan,indent=2))
check=ids('guardedC34')[0];prior=ids('guardedC33')[0]
assert check=='88542' and prior=='88541'
q=queue()
assert len(active(q,'guardedC34'))==8 and all(v[2]=='PENDING' for v in active(q,'guardedC34'))
assert sum(j[-1] for j in q if j[2]=='RUNNING')<=8
job=shell('sbatch','--hold','--parsable','-p','raus','-c','11','--mem=84G','--time=25','--gres=gpu:1','--array=0-7%8','--dependency=aftercorr:'+prior,'--kill-on-invalid-dep=yes','-J','tray-sponge-a7','-o',str(F/'logs'/'a7-%A-%a.log'),'pilot/sponge-next.sh','a7').split(';')[0]
assert job.isdigit()
atomic(F/'a7.id',job)
print('submitted',job,flush=True)
shell('scontrol','update','JobId='+check,'Dependency=aftercorr:'+job)
for k in range(8):
    assert 'Dependency=aftercorr:'+job in shell('scontrol','show','job','-o',check+'_'+str(k))
atomic(D/(check+'.parent'),job)
atomic(D/(job+'.parent'),prior)
shell('scontrol','release',job)
note('a7',f'Queued A7 job {job} between C33 and C34 by matching Slurm indices. Reproduce the first four autonomous releases from 6361, 6427, 6841 and 7087, then compare camera alignment to an added bounded wrist correction after visual seating permission. Reject trajectories that fail to recreate the box point and exclude all eight from autonomous totals. The correction used 763 training trajectories. Median error on 48 held-out episodes over the last 48 steps went from 30.61 to 21.21 mm, but upper-tail error at the exact close increased, so hand back to the original controller near contact.')
print(stamp(),'released',job)
