"""Two training seeds for gripper-reference controls with and without on-policy labels."""
from wipe_next import *
R=Path('out/recheck')
def run():
    fits=[read(R/'results'/f'onpolicy-{k}.json') for k in range(2)]
    h=fits[0]['high'];assert fits[1]['high']==h and all(v['after']<v['before'] for v in fits)
    control=read(W/'w1.json')[0]
    rows=[dict(control,anchor=mode,seed=k,clearance=h,ticks=1320) for k in [0,1] for mode in ['demo','onpolicy']]
    note('clearance-plan','The wrist view of W5-0 shows the sponge slipping at the right wall with 0.438 m remaining before the remembered grasp. W5-1 lost load within 0.56 s. Job 89392 estimated a median high tip proxy of 1.390 m across 712 training demonstrations versus 1.225 m at handoff. W6 waits for clearance. Job 89395 aggregated 51 grip-valid states visited by the two W5 baseline fits. Teacher agreement improved in both seeds. Run both against the reference at the same clearance, on the first grip only. These repeats cannot establish generalization to other scenes.')
    prior=wait_for('w5')
    if not prior or not alive():return
    if any(v['credited'] for v in prior):
        alert('w5-gained','Review W5 live contact before changing transfer. Keep the credited controller.');return
    launch_wipe('w6',rows)
    if not (W/'w6.id').exists():return
    assert read(W/'w6.json')==rows
    results=wait_for('w6')
    if not results:return
    for v in results:
        note('clearance-'+str(v['trial']),f"W6-{v['trial']} {v['anchor']} with seed {1911+v['seed']}. Valid start {v['valid']}, lost at {v['lost']}, credited surfaces {v['credited']}.")
    if any(v['credited'] and v['lost'] is None for v in results):
        alert('w6-advance','Check the retained grip and credited contact before expanding to more faces.')
    else:alert('w6-review','Inspect the wrist film and measured clearance. No W6 trial reached contact and retained load.')
if __name__=='__main__':
    lock=open(W/'w6.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while alive():
        try:run();break
        except Exception:traceback.print_exc();time.sleep(45)
