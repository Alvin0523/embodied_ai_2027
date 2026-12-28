"""Check recovered-source overlays against the locked training-only v15 snapshot."""
from generalist_codec_expand_labels import *
from generalist_codec_expand_sources import PINNED
from collections import Counter
import sys,json

PILOT=ROOT/'recover-tree-pilot'
class Overlay(Dataset):
    def __init__(self,folders):
        super().__init__()
        self.paths={}
        for root in folders:
            for p in (root/'compact').glob('*/source.json'):
                i=int(p.parent.name)
                assert i in self.rows and i not in self.old and i not in self.paths
                self.paths[i]=p
    def available(self):
        return sorted(set(super().available())|set(self.paths))
    def source(self,i,verify=True):
        if i not in self.paths:return super().source(i,verify)
        path=self.paths[i]
        r=read(path)
        assert r['episode']==i and r['split']=='train' and r['frames']==int(self.rows[i]['frames'])
        assert r['action_hash']==self.rows[i]['action_hash']
        m=r['archive_ranges']
        assert m['revision']==r['revision']==REV and m['archive']==r['filename'] and m['episode']==i
        assert m['archive'].startswith('Roco_ChamberTask/batch'+self.rows[i]['batch']+'/')
        assert m['split']=='train' and m['action_hash']==r['action_hash']
        assert r['measured_fixture_rows']==r['source_frames']==r['verified_fk_rows']
        assert r['verified_action_rows']==r['verified_q_rows']==r['frames']
        assert r['max_fk_error']<1e-5 and r['max_orientation_error']<1e-5
        src=path.parent/'galbot_success.hdf5'
        assert r['sha256']==r['files'][src.name]['sha256']
        assert src.stat().st_size==r['files'][src.name]['size']==r['bytes'] and not src.is_symlink()
        if verify:assert sha(src)==r['sha256']
        return src,r,dict(origin='compact',reduced=True,hdf5_sha256=r['sha256'],sidecar_sha256=sha(path),source_offset=r['offset'])
def audit(ds,i):
    sy,sm,b,bm=build(ds,i)
    assert bm['missing_fixture']==0 and b['fixture_valid'].all()
    assert bm['offset_count']>0
    file=f'{i:03}.pt'
    old=ROOT/'bar-v15/train'/file
    if old.exists():
        prior=load(old)
        assert not prior['bar_mask'].any()
        close(load(ROOT/'sync-v15/train'/file),sy)
        close({k:prior[k] for k in ('episode','action_hash','split','frames','measured','ix','onset','mid','stop','stable_tick','approach_mask','pad','pad_mask','wrist','wrist_mask')},b)
    return dict(episode=i,prior=old.exists(),frames=bm['frames'],starts=bm['starts'],
       bars=bm['bar_count'],offsets=bm['offset_count'],active=bm['active'],style=bm['style'],style_valid=bm['style_valid'],
       pad_error=bm['max_pad_error'],fk_error=sm['errors']['public_max'],inverse_err=sm['errors']['world_max'])
def main():
    torch.set_num_threads(1)
    ds=Overlay([PILOT]);data=[audit(ds,i)for i in sorted(ds.paths)]
    print('recovered',len(data),'prior',sum(v['prior']for v in data),'new starts',sum(v['starts']for v in data if not v['prior']),
          'offsets',sum(v['offsets']for v in data),'max pad',max(v['pad_error']for v in data),'style',Counter(v['style']for v in data if v['style_valid']))
    dst=PILOT/f'verified-{len(data)}.json'
    assert not dst.exists()or dst.stat().st_size==0
    with dst.with_suffix('.tmp').open('x')as f:json.dump(data,f,indent=2)
    dst.with_suffix('.tmp').replace(dst)
if __name__=='__main__':main()
