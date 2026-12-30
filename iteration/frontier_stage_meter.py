"""Local diagnostics only. Write scalar task measurements after the standard evaluator step.
No score edits, early returns or policy calls. No positions returned to the client.
"""
import sys,runpy,os,json
def record(frame):
    b=frame.f_locals
    task=b['self']
    t=int(task._score_steps.item())
    if t<first or 'lid_closed_still' not in b:return
    z=float((b['new_pos'][:,2]-task._new_part_min_z).item())
    distance=float((b['new_pos']-task._old_part_ref).norm(dim=1).item())
    row=[t,float(b['dt']),float(b['lid_norm'].item()),bool(b['lid_closed_still'].item()),
         bool(b['lid_open_still'].item()),z,distance,bool(b['placed_still'].item()),
         bool(b['stage_4'].item()),bool(b['stage_5'].item()),float(b['new_pos'][0,2].item())]
    print(json.dumps(row,allow_nan=False),file=sink)
def capture(code,offset,result):
    if code.co_name!='_check_success' or not code.co_filename.endswith('chamber_service_task.py'):
        return monitor.DISABLE
    record(sys._getframe(1))
if __name__=='__main__':
    assert sys.argv[1:3]==['-m','robofinals.applications.eval.entrypoints.env_server']
    module=sys.argv[2];sys.argv=sys.argv[2:]
    first=int(os.environ['FRONTIER_START'])
    sink=open(os.environ['FRONTIER_METRICS'],'x',buffering=1)
    monitor=sys.monitoring
    tool=next(i for i in [3,4,5] if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool,'late_phase_local_observer')
    monitor.register_callback(tool,monitor.events.PY_RETURN,capture)
    monitor.set_events(tool,monitor.events.PY_RETURN)
    try:runpy.run_module(module,run_name='__main__',alter_sys=True)
    finally:
        monitor.set_events(tool,0)
        monitor.register_callback(tool,monitor.events.PY_RETURN,None)
        monitor.free_tool_id(tool)
        sink.close()
