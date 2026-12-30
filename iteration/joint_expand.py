"""Extend frozen GR00T inputs to the rest of the training split, sharing the pilot cache."""
from joint_data import index, entries, prep, J
import sys, fcntl

def remaining():
    rows = [r for r in index() if r['pool'] == 'remaining_train']
    ids = {int(r['episode']) for r in rows}
    assert len(ids) == len(rows) == 706 and all(r['split']=='train' for r in rows)
    assert ids.isdisjoint(int(r['episode']) for r in entries())
    return rows

if __name__ == '__main__':
    mode, worker = sys.argv[1], int(sys.argv[2])
    assert 0 <= worker < 8
    rows=remaining()
    if mode=='frames':
        for r in rows[worker::8]:
            if (J/'STOP').exists(): raise RuntimeError('Stopped by request')
            prep(r)
    else:
        assert mode=='features'
        locks=J/'cache-locks'
        locks.mkdir(exist_ok=True)
        model=None
        # Finish this worker's block first, then take remaining unlocked episodes.
        # Workers can run in waves when another process uses an account slot.
        order=[r for k in range(8) for r in rows[(worker+k)%8::8]]
        for r in order:
            if (J/'STOP').exists(): raise RuntimeError('Stopped by request')
            stem='%03d'%int(r['episode'])
            dst=J/'features'/(stem+'.pt')
            if dst.is_file(): continue
            with (locks/stem).open('a') as lock:
                try: fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError: continue
                if dst.is_file(): continue
                if model is None:
                    from joint_features import Whole, extract
                    model=Whole()
                extract(model,r)
    print(mode,worker,'PASS')
