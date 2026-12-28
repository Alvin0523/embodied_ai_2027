"""Both desktop reports read these post-run results. Nothing here controls a rollout."""
from confirm_watch import Path,read,O
W=Path('out/wipe')
def wipe_status():
    rows=[];md=['## Wiping after assisted pickup','',
        'Recorded actions reach a previously verified raised grip. Live control starts at handoff. Each surface needs 0.5 seconds of continuous contact inside the chamber. A replay failure or lost load disqualifies subsequent credits.','',
        '| Attempt | Source | Model | Handoff | Load lost | Surfaces out of 5 | Video |',
        '|---|---|---|---|---|---|---|']
    for spec in sorted(W.glob('w[0-9]*.json'),key=lambda p:int(p.stem[1:])):
        key=spec.stem
        for i,r in enumerate(read(spec)):
            p=next((W/'assisted').glob(f'{key}-{i}-*/summary.json'),None)
            v=read(p) if p else {}
            source=Path(r['source']).name.rsplit('-',1)[0]
            clip=O/f'GalBot-{key}-{i}.mp4'
            info=[key+'-'+str(i),source,('Relative' if r['model']==0 else 'Absolute')+r.get('variant','')+(' + grip reference '+r['anchor'] if r.get('anchor') else ''),v.get('valid','Pending'),v['lost'] is not None if v else '—',len(v['credited']) if v else '—',f'[Watch]({clip})' if clip.exists() else '—']
            if key=='w7':
                info[2:6]=['Excluded · frame error','Excluded','—','—']
            if r.get('zone') and key!='w7':
                info[2]+=f" · {r['zone']} · {1911+r['seed']}"
                if 'pivot' in r:info[2]+=' · pivot' if r['pivot'] else ' · fixed'
            rows.append(info);md.append('| '+' | '.join(map(str,info))+' |')
    md+=['',f'[Six-stage architecture]({O}/GalBot-final-plan.md) · [Assisted wrist correction]({O}/GalBot-wrist-angle.md) · [Placement checks on recorded releases]({O}/GalBot-seating-from-reset.json)','']
    return md,rows
