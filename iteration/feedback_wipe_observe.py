"""Training-only, read-only record of tool geometry in an assisted local experiment.
Runs in the simulation process. No policy imports, callbacks or RPC changes.
Only the offline grader examines this file after simulation completion.
"""
from pathlib import Path
import json,os,sys,runpy
assert sys.argv[1:3]==['-m','robofinals.applications.eval.entrypoints.env_server']
out=Path(os.environ['ECM_WIPE_AUDIT'])
assert 'hybrid-diagnostics' in out.parts and (out.parent/'TRAINING_ONLY.json').exists()
assert json.loads((out.parent/'TRAINING_ONLY.json').read_text())['assisted']
module=sys.argv[2];sys.argv=sys.argv[2:]
sink=out.open('x',buffering=65536)
monitor=sys.monitoring
tool=next(i for i in [3,4,5] if monitor.get_tool(i) is None)
monitor.use_tool_id(tool,'training_wipe_measurement')
def capture(code,offset,result):
    if code.co_name!='_update_wipe_faces' or not code.co_filename.endswith('/chamber_service_task.py'):
        return monitor.DISABLE
    a=sys._getframe(1).f_locals
    k=int(a['self']._score_steps)
    if k<1240:return
    vals=[k,int(a['active'][0].item()),int(a['contact'][0].item()),int(a['touching'][0].item()),
          int(a['nearest_face'][0].item()),*a['distances'][0].detach().tolist(),*a['rel'][0].detach().tolist()]
    sink.write(json.dumps(vals)+'\n')
    if k%64==0:sink.flush()
monitor.register_callback(tool,monitor.events.PY_RETURN,capture)
monitor.set_events(tool,monitor.events.PY_RETURN)
try:runpy.run_module(module,run_name='__main__',alter_sys=True)
finally:
    monitor.set_events(tool,0)
    sink.close()
