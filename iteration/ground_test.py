"""Regression checks for evaluation gates, base conventions and training data separation."""
from ground_monitor import choose
def rows(n,stable,part):
    return [dict(points={'1a_lid_lifted_1cm':True,'1b_lid_stable_open':i<stable,'2_part_lifted_1cm':i<part}) for i in range(n)]
sets=dict(control=rows(6,2,0),split=rows(6,2,0),native=rows(5,5,0))
assert choose(sets) is None
sets['native']=rows(6,2,0)
assert choose(sets) is None
sets['native']=rows(6,3,0)
assert choose(sets)=='native'
sets['split']=rows(6,1,1)
assert choose(sets)=='split'
from ground_visual import *
from live_model import wheels
for seed in (27,42):
    for p in ['vision','arm']:
        o=read(ROOT/'models'/f'{p}-{seed}.pt')
        train=o['train'];dev=o['validation' if p=='arm' else 'dev']
        assert all(record(i)['split']=='train' for i in train) and all(record(i)['split']=='dev' for i in dev)
        print(p,seed,len(train),len(dev),o['step'],o['metrics' if p=='vision' else 'dev'])
        if p=='arm':assert len(o['heads'])==10
    obj=read(ROOT/'models'/f'vision-{seed}.pt')
    net=Visual();net.load_state_dict(obj['model']);net.eval()
    sample=batch(obj['dev'][:2])
    x=scale(sample['images'][:16])
    p=pose(sample['state'][:16])
    with torch.no_grad():
        v,g,ph,t,c=net(x,p)
    assert torch.allclose(base(F.pad(wheels(v),(16,0))),v,atol=1e-5)
    origin=fk(sample['state'][:16])
    y=sample['y'][:16]
    enc=encode(y,origin,'relative6')
    assert torch.allclose(encode(decode(enc,origin,'relative6'),origin,'relative6'),enc,atol=1e-5)
    assert ph.shape==(16,5) and c.shape==(16,139) and torch.isfinite(c).all()
print('PASS decisions, disjoint splits, native heads, visual controller reload, rotation and wheel transforms')
