"""Read-only CPU audit of completed late-v1 materialization."""
from generalist_codec_late_bank import *
def verify():
    torch.set_num_threads(1)
    headers,by,rows,sources=meta()
    m=read(BANK/'index.json');assert m['files']==sources
    seen=set();accum={k:[] for k in ('cohort','selected','retain','held','face','clearance_mask','transfer_mask')}
    episodes={};lookup={int(r['episode']):r for r in rows}
    for item in m['parts']:
        path=Path(item['path'])
        assert allowed(BANK) and sha(path)==item['sha256'] and path.stat().st_size==item['size']
        b=load(path);n=len(b['ix'])
        assert n==item['n'] and all(len(z)==n for z in b.values()) and b['vl'].shape==(n,231,2048)
        assert set(item['episodes'])==set(b['episode'].tolist())
        for j in item['episodes']:
            l,c,z=labels(lookup[j],by)
            ix=b['episode']==j
            t=b['ix'][ix]
            assert j not in episodes and torch.equal(torch.sort(t).values,torch.where(l['keep'])[0])
            assert torch.all(c['support'][t]==b['held'][ix,1])
            for k in ('cohort','selected','retain','held','face'):assert torch.equal(l[k][t],b[k][ix])
            for key,name in [('mask','clearance_mask'),('transfer_mask','transfer_mask'),('clearance','clearance')]:
                assert torch.equal(c[key][t],b[name][ix])
            assert torch.equal(b['future'][ix],z['world'][t].to(b['future'].dtype))
            assert int(b['retain'][ix].sum())==16
            episodes[j]=(b['selected'][ix].sum(0)>0).long()
            for k in t.tolist():
                assert (j,k) not in seen;seen.add((j,k))
        for k in accum:
            u=b[k].sum(0)
            assert u.tolist()==item[k];accum[k].append(u)
        assert torch.equal(b['feedback'][:,16:19],b['context'][:,95:98])
        assert torch.equal(b['held'][:,1],b['clearance_mask'][:,0])
        assert (b['transfer_mask']<=b['clearance_mask']).all()
        assert not b['clearance'][~b['clearance_mask']].any()
        assert (b['selected'][:,1:5].any(-1)<=b['held'].any(-1)).all()
        print('Checked',path.stem, n,flush=True)
    assert len(seen)==m['n']==15936 and len(episodes)==216
    assert all(torch.stack(v).sum(0).tolist()==m[k]for k,v in accum.items())
    print('PASS',len(seen),len(episodes),'held rim',torch.stack(list(episodes.values())).sum(0).tolist(),'face',m['face'],'clearance',m['clearance_mask'],'sha',sha(BANK/'index.json'))
if __name__=='__main__':verify()

