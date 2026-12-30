"""Confirm the most repeatable preview on fresh resets, then gate long episodes."""
from act_compare import Agent,root,i,dest,ck,Path,json,os
base=root/('blend-'+os.environ['PREVIEW_ID'])
rank=[]
for name,source,stride in [('opening',root/'contact-2',4),('parts',root/'after-77585/parts/v4',8)]:
    for tag,decay in [('baseline',None),('uniform',0.),('recent',.7),('older',-.3)]:
        results=[json.loads(p.read_text()) for p in base.glob(f'*/{name}-{tag}/result.json')]
        if len(results)!=8:continue
        counts=[sum(v['points'][key] for v in results) for key in ('2_part_lifted_1cm','1b_lid_stable_open','1a_lid_lifted_1cm')]
        rank.append((counts,name,tag,source,stride,decay))
if not rank:raise RuntimeError('No complete groups of eight previews')
counts,name,tag,source,stride,decay=max(rank,key=lambda x:x[0])
print('Selection',name,tag,counts)
(dest/'selection.json').write_text(json.dumps(dict(name=name,tag=tag,counts=counts)))
if counts[1]+counts[0]==0:
    print('No stable opening or extraction in any complete group. Stopping.')
else:
    assert json.loads((source/'fit.json').read_text())['checkpoint']==ck
    agent=Agent(source/'decoder.pt','cuda')
    results=[agent.trial(dest/f'confirm-{j}',stride,decay,3000) for j in range(3)]
    if any(t['points']['1b_lid_stable_open'] for t in results):
        agent.trial(dest/'full',stride,decay,45000)
