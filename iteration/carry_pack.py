from carry_data import *
files=sorted((R/'cache').glob('*.pt'))
assert len(files)==851
p=[torch.load(f,weights_only=True,map_location='cpu',mmap=True) for f in files]
d={k:torch.cat([v[k] for v in p]) for k in p[0]}
for v in d.values():assert torch.isfinite(v).all()
tr,va=[d['episode'][d['dev']==x].unique() for x in [False,True]]
assert len(tr)==802 and len(va)==49 and not torch.isin(tr,va).any()
print(len(d['ix']),len(tr),len(va))
torch.save(d,R/'data.tmp');(R/'data.tmp').replace(R/'data.pt')
