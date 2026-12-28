"""Validate cached training archive metadata only. Does not download or unpack."""
from pathlib import Path as P
import json,csv,numpy as np
root=P('out/recheck/generalist');m=json.loads((root/'train-archive-index.json').read_text());allfiles=json.loads((root/'hf-files.json').read_text())
rev=P('pilot/revision').read_text().strip()
assert rev=='b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
rows=[r for r in csv.DictReader(open('out/anchor-check/manifest.csv'))if r['split']=='train'];assert len(rows)==802
groups={}
for b in ('1','2','3','4'):
 selected=[r for r in rows if r['batch']==b and r['episode']!='1'];xs=[]
 for r in selected:
  e=int(r['episode']);q=json.loads(P(f'out/galbot-live/validated/{e:03}.json').read_text())
  rec=m[r['episode']];assert rec['path']in allfiles
  assert rec['path']==f"Roco_ChamberTask/batch{b}/{P(q['path']).name}.tar.gz"
  assert q['signature']==r['action_hash']and q['split']=='train'
  p=P('.cache/hub/datasets--sgeaichallenge--ecm2027_sim_data/snapshots')/rev/rec['path']
  xs.append((rec['size'],e,int(r['frames']),p.exists()))
 sizes=[x[0]for x in xs]
 groups[b]=dict(count=len(xs),bytes=sum(sizes),size_min_median_max=np.percentile(sizes,[0,50,100]).tolist(),
    smallest=sorted(xs)[:4],cached=sum(int(x[-1])for x in xs),bytes_per_frame=np.percentile([x[0]/x[2]for x in xs],[0,50,100]).tolist())
 print(b,groups[b])
print('raw',len([p for p in allfiles if p.startswith('Roco_ChamberTask/')]),'non-tar', [p for p in allfiles if p.startswith('Roco_ChamberTask/') and not p.endswith('.tar.gz')][:6])
out=P('out/recheck/generalist-render/bar-v1/archive-metadata.json')
out.write_text(json.dumps(dict(revision=rev,excluding_episode=1,training_batches=groups),indent=2)+'\n')
