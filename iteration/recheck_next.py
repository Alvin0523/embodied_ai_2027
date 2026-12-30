"""Independent, bounded next skill. Recheck the grip reference on both recorded prefixes."""
from wipe_next import *
def work():
    result=wait_for('w3')
    if not result or not alive():return
    if any(z['credited'] for z in result):
        while alive() and not (W/'w4.id').exists():time.sleep(12)
        if not alive():return
        wait_for('w4')
    if not alive():return
    controls=read(W/'w1.json')
    rows=[dict(controls[i],anchor=k,seed=i//2,ticks=1240) for k in ('demo','aggregate','disagree') for i in (0,2)]
    if not (W/'w5.id').exists():
        note('w5-plan','W2-2 held the sponge but stayed outside. Test a remembered inside-grip reference under measured wrist and load feedback. Fit the base adapter on demonstration positions only, then add 368 teacher-labeled W1 states or the 184 with largest disagreement. Keep W1 camera control for the rest. All three run on the same two grip histories in scene 6361. These are assisted practice trials. Compare first credited face and grip survival.')
        launch_wipe('w5',rows)
    if not (W/'w5.id').exists():return
    assert read(W/'w5.json')==rows
    out=wait_for('w5')
    for v in out:
        note('w5-r'+str(v['trial']),f"W5-{v['trial']} {v['anchor']} seed {1911+v['seed']}, assisted. Valid handoff {v['valid']}, lost at {v['lost']}, credited faces {v['credited']}.")
    wins=[v for v in out if v['valid'] and v['lost'] is None and v['credited']]
    if wins:alert('w5-grip-advance','Review credited face and retained load on W5 before expanding contact targets.')
    elif out:alert('w5-check','W5 gave no retained credited contact. Review tip-to-grasp errors, measured load, clipping and the actual camera before changing descent.')
if __name__=='__main__':
    lock=open(W/'w5.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while alive():
        try:work();break
        except Exception:traceback.print_exc();time.sleep(45)
