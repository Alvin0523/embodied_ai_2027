"""Post-run sponge audit. The contest event is only a 1 cm rise, not a hold."""
from pathlib import Path
def evidence(v,folder):
    if '4a_sponge_picked_up' not in v['scores']:
        return 'no point'
    assisted=v.get('assisted',False)
    permit=v.get('permit' if assisted else 'sponge_permit')
    close=v.get('next_grip' if assisted else 'sponge_close')
    box=v['scores'].get('3_part_in_box_stable')
    rise=v['scores']['4a_sponge_picked_up']
    release=v.get('release_tick')
    if close is None:return 'no close'
    if (None in (permit,box,release) or v.get('early') or v.get('premature') or v.get('premature_sponge')
        or v.get('lost') or v.get('grip_lost') or (assisted and not v.get('plausible_start'))
        or not release/50<=box<=permit/50<=close/50<=rise):
        return 'order or start failed'
    if not folder:return 'no trace'
    import numpy as np
    try:
        with np.load(Path(folder)/'robot.npz') as robot, np.load(Path(folder)/'trace.npz') as trace:
            stride=int(robot['stride'])
            g=robot['g'][:,1]
            z=robot['p'][:,1,2]
            cmd=trace['cmd'][::stride,15]
    except (OSError,KeyError,ValueError):
        return 'no trace'
    start=close//stride
    if stride!=4 or len(cmd)!=len(g) or len(z)!=len(g) or not 0<=start<len(g):
        return 'unaligned trace'
    # Conservative evidence only. Apply the existing grip proxy offline, then review video.
    first=max(start,int(np.ceil(50*rise/stride)))
    ok=((cmd<0)&(g>.85)&(g<1.665)&(z>z[start]+.035))[first:]
    if len(ok)>=6 and np.convolve(ok.astype(int),np.ones(6),'valid').max()>=6:
        return 'hold candidate'
    return 'no sustained load'
def annotate(v,folder):
    if '4a_sponge_picked_up' in v['scores']:
        v['sponge_evidence']=evidence(v,folder)
    return v
def candidate(v):
    return v.get('sponge_evidence')=='hold candidate'

