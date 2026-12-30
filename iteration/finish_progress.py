from place_queue import *
F=Path('out/finish')
def pending():return not stopped() and not any((root/'STOP').exists() for root in (F,R)) and time.time()+26*60<deadline
def assisted():
    return [read(f) for f in (F/'assisted').glob('a1-*/summary.json')]
def main():
    lock=open(R/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert len(done('guardedC12'))==8 and (F/'a1.id').exists()
    if (R/'FINISHED').exists() and not (R/'FINISHED-C12').exists():(R/'FINISHED').rename(R/'FINISHED-C12')
    status('Assisted placement diagnostics, excluded from autonomous totals')
    subprocess.run(['zellij','-s','codex','run','--no-focus','--close-on-exit','--cwd',str(Path.cwd()),'--','bash','pilot/carry-report.sh'],check=True)
    while pending() and capacity()<8:time.sleep(4)
    if not pending():return
    a=assisted()
    if len(a)<8:alert('tray-diag','Review missing assisted starts in out/finish/logs')
    def rank_pair(p):
        z=[x for x in a if x['pair']==p and x['plausible_start']]
        return sum(x['release_tick'] is not None and '3_part_in_box_stable' in x['scores'] for x in z),-sum(x['early'] for x in z),sum(x['release_tick'] is not None for x in z)
    choice=max([1,3],key=rank_pair)
    # Promote sponge closure only after evidence from a correctly initialized trial.
    advance=any(x['plausible_start'] and x['release_tick'] is not None and '3_part_in_box_stable' in x['scores'] and x['pair']==choice for x in a) and not any(x['early'] and x['pair']==choice for x in a)
    print(stamp(),'assisted',len(a),choice,advance,flush=True)
    specs=[dict(r,carry_pair=2,event_study=True,min_mean=.76,drop_guard=True,finish_pair=choice,
                use_descent=local,enable_next=advance) for local in (True,False)
                for r in rows([('fusion2',i) for i in (3329,2963,2447,3329)],1776)]
    if not dispatch(13,specs):return
    status('C13 complete. Preparing comparisons for wrist alignment.')
    atomic(F/'C13-ready',stamp())
if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        alert('tray-progress','Inspect out/finish/logs/progress.log')
