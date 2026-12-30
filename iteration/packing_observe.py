"""Record packing tolerances for fixed local action replay. No writes to the simulator,
its scores or observations. Outputs are consumed after the server process exits.
"""
import os,sys,runpy,json
assert sys.argv[1:3]==['-m','robofinals.applications.eval.entrypoints.env_server']
module=sys.argv[2]
sys.argv=sys.argv[2:]
path=os.environ['PACK_EVAL_TRACE']
first=int(os.environ['PACK_EVAL_BEGIN'])
sink=open(path,'x',buffering=1)
monitor=sys.monitoring
tool=next(i for i in [3,4,5] if monitor.get_tool(i) is None)
monitor.use_tool_id(tool,'packing_replay_observer')
def capture(code,offset,result):
    if code.co_name!='_part_inside_box' or not code.co_filename.endswith('/chamber_service_task.py'):
        return monitor.DISABLE
    frame=sys._getframe(1)
    if frame.f_back.f_code.co_name!='_check_success':return
    a=frame.f_locals;b=frame.f_back.f_locals
    tick=int(a['self']._score_steps)
    if tick<first:return
    x,y,z=map(float,a['local'][0].detach().tolist())
    half=float(a['half'])
    dx=half-abs(x-float(a['center_x']));dy=half-abs(y-float(a['center_y']))
    dz=float(a['rim_z'])-z
    speed=float(b['old_speed'][0].item())
    released_stage=bool(b['stage_2'][0].item())
    valid=bool(result[0].item())
    print(json.dumps([tick,float(b['dt']),dx,dy,dz,speed,released_stage,valid]),file=sink)
monitor.register_callback(tool,monitor.events.PY_RETURN,capture)
monitor.set_events(tool,monitor.events.PY_RETURN)
try:runpy.run_module(module,run_name='__main__',alter_sys=True)
finally:
    monitor.set_events(tool,0)
    sink.close()
