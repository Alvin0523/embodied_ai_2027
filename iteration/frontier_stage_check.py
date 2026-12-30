"""Test post-run measurements, including a fall followed by a bounce to the original height."""
import tempfile,json,sys,runpy,os
from pathlib import Path
from unittest.mock import patch
from frontier_stage_audit import arm,report
import numpy as np
def synthetic():
    from types import SimpleNamespace as Box
    class Points(np.ndarray):
        def norm(self,dim):return np.linalg.norm(self,axis=dim)
    task=Box(_new_part_min_z=np.array([.72]),_old_part_ref=np.array([[0.,0.,.72]]))
    # Exercise the same monitoring callback with a small fixture instead of the simulator.
    env={}
    exec(compile("""def _check_success(self,p,closed):
        dt=.02
        lid_norm=np.array([0. if closed else .85])
        lid_closed_still=np.array([closed])
        lid_open_still=~lid_closed_still
        new_pos=p
        placed_still=np.array([closed])
        stage_4=stage_5=np.array([False])
        return False
""","mock/chamber_service_task.py","exec"),dict(np=np),env)
    def simulate(*a,**kw):
        for tick in range(1,181):
            task._score_steps=np.array([tick])
            if tick>=101 and bounce:task._new_part_min_z[:]=.69
            z=.72 if tick<=100 else (.72 if tick>103 else .69) if bounce else .736
            env['_check_success'](task,np.array([[0.,0.,z]]).view(Points),tick>180-n)
    for n in (0,49,50,51,79):
        for bounce in (False,True):
            task._new_part_min_z[:]=.72
            with tempfile.TemporaryDirectory() as d,patch.dict(os.environ),patch.object(sys,'argv',['test','-m','robofinals.applications.eval.entrypoints.env_server']):
                arm(d,100)
                with patch.object(runpy,'run_module',simulate):
                    runpy.run_path(str(Path(__file__).with_name('frontier_stage_meter.py')),run_name='__main__')
                x=report(d,100,180)
                assert x['returned_closed_one_second']==(n>=51)
                assert x['settled_after_lift']==(n>=51 and not bounce)
                assert (x['new_lift_at'] is None)==bounce
                f=Path(d)/'measurements.jsonl'
                rows=f.read_text().splitlines();rows.pop(78);f.write_text('\n'.join(rows))
                try:report(d,100,180)
                except AssertionError:pass
                else:raise AssertionError('gap accepted')
    print('10 dwell and bounce cases, 10 rejected gaps, worker callback passed.')
if __name__=='__main__':synthetic()
