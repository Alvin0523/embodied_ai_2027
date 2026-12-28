"""One longer independent probe from the exact state and model of 95744/0.

The first 360 steps are generated anew, never replayed. No state or action
from the earlier rollout is read by this worker.
"""
from pathlib import Path
import os,shutil,sys,json
from night_generalist_handoff import PROJECT,CODE,sha,emit,folder_root,test_wire
from night_generalist_isolated import ENTRY,worker
BASE=folder_root('night-generalist-handoff-v6-forecast')
ROOT=folder_root('night-generalist-handoff-v6-2000')
def plan(write=False):
    assert __debug__ and (BASE/'job.id').read_text().strip()=='95744'
    if write:assert not (ROOT/'job.id').exists()
    dispatch=json.loads((BASE/'dispatch.json').read_text())
    assert sha(BASE/'plan.json')==dispatch['plan_hash']
    entry=CODE/'night_generalist_handoff.py'
    assert sha(entry)==dispatch['entry_hash']
    row=json.loads((BASE/'plan.json').read_text())[0]
    assert row['variant']=='forecast-grounded-2519' and row['episode']==541 and row['split']=='dev'
    assert row['probe']=='carry' and row['start']==1320 and row['steps']==360
    assert row['assisted'] and not row['official'] and row['rate']==50 and row['prefix']==4
    inputs={}
    for rel,digest in row['inputs'].items():
        src=PROJECT/rel
        assert src.parent==BASE/'input/541-1320' and sha(src)==digest
        dst=ROOT/src.relative_to(BASE)
        if write:
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dst)
        assert sha(dst)==digest
        inputs[str(dst.relative_to(PROJECT))]=digest
    files={**row['files'],str(entry.relative_to(PROJECT)):dispatch['entry_hash'],
        str(Path(__file__).resolve().relative_to(PROJECT)):sha(Path(__file__).resolve()),
        str((BASE/'plan.json').relative_to(PROJECT)):dispatch['plan_hash']}
    for p in [ENTRY,CODE/'night_generalist_isolated.py',BASE/'dispatch.json']:
        files[str(p.relative_to(PROJECT))]=sha(p)
    for path,digest in {**files,row['checkpoint']:row['sha256']}.items():
        assert sha(PROJECT/path)==digest,path
        if path.endswith('.py'):compile((PROJECT/path).read_text(),path,'exec')
    test_wire()
    rows=[dict(row,steps=2000,files=files,inputs=inputs,matched_origin=[95744,0],retry_of=None)]
    if write:emit(ROOT/'plan.json',rows)
    assert rows==json.loads((ROOT/'plan.json').read_text())
    print('Verified 1 x 2000 ticks, same start, model and history as 95744/0, one restoration.',ROOT,flush=True)
if __name__=='__main__':
    if sys.argv[1:] in (['--plan'],['--check']):plan(sys.argv[1]=='--plan')
    elif not sys.argv[1:]:
        assert os.environ['ECM_EXPERIMENT']==ROOT.name
        worker()
    else:raise ValueError('Use --plan, --check or a scheduled worker')

