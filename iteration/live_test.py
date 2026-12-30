from live_supervisor import *
records={i:dict(split='train' if i<48 else 'dev',fps=30) for i in range(56)}
available=set(records)
def decide(c,d,a=[]):return schedule(c,d,a,records,available,3099)
f=decide({},{});assert f['kind']=='fit' and len(f['train'])==48
def report(n,stable,lift=False):
 return dict(source='0001',results=[dict(points={'1b_lid_stable_open':x<stable,'2_part_lifted_1cm':lift},close=False,motion=1.,score=1+int(x<stable)) for x in range(n)])
c={'0001':f};d={'0001':report(3,0)}
n=decide(c,d);assert n['kind']=='fit' and n['parent']=='0001' and n['brake']>f['brake'] and n['edge']>f['edge']
d['0001']=report(3,1)
c['0002']=decide(c,d);assert c['0002']['kind']=='confirm'
assert decide(c,d,['0002'])['kind']=='fit'
d['0002']=report(4,2)
assert decide(c,d)['kind']=='full'
d['0002']=report(4,0)
assert decide(c,d)['kind']=='fit'
records.update({i:dict(split='train' if i!=66 else 'test',fps=30) for i in range(64,72)})
x=decide(c,d);assert x['kind']=='extract' and 66 not in x['ids']
print('PASS adaptive weighting, trial selection, duplicate guard, full gates and holdout exclusion')
