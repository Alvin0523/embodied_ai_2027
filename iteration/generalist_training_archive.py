"""Fetch pinned training-only recordings for measured spatial supervision."""
import csv,hashlib,json,tarfile,os
from pathlib import Path
from huggingface_hub import hf_hub_download, get_hf_file_metadata, hf_hub_url

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(episode):
    base=Path('out/recheck/generalist-train-original')
    p=base/str(episode)
    with open('out/anchor-check/manifest.csv') as f:row,=[r for r in csv.DictReader(f) if int(r['episode'])==episode]
    ix=json.loads(Path(f'out/galbot-live/validated/{episode:03}.json').read_text())
    assert ix['episode']==episode and ix['split']==row['split']=='train' and ix['frames']==int(row['frames'])
    fname='Roco_ChamberTask/batch'+row['batch']+'/'+Path(ix['path']).name+'.tar.gz'
    assert fname in json.loads(Path('out/recheck/generalist/hf-files.json').read_text())
    revision=Path('pilot/revision').read_text().strip()
    assert revision=='b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
    args=dict(repo_id='sgeaichallenge/ecm2027_sim_data',filename=fname,revision=revision,repo_type='dataset')
    record=json.loads(Path('out/recheck/generalist/train-archive-index.json').read_text())[str(episode)]
    assert record['path']==fname and row['batch']=='2' and record['size']<400*1024**2
    if (p/'source.json').exists():
        prev=json.loads((p/'source.json').read_text())
        assert prev['archive_sha256']==record['sha256'] and prev['split']=='train' and prev['episode']==episode
        assert prev['files']['galbot_success.hdf5']['sha256']==sha(p/'galbot_success.hdf5')
        return
    p.mkdir(exist_ok=True,parents=True)
    meta=get_hf_file_metadata(hf_hub_url(**args))
    print('archive',fname,meta.size,flush=True)
    assert record['size']==meta.size and meta.commit_hash==revision and record['sha256']==meta.etag
    f=Path(hf_hub_download(**args))
    assert f.stat().st_size==meta.size and meta.etag==sha(f)
    print('archive verified',meta.etag,flush=True)
    files={}
    with tarfile.open(f,'r|gz') as tf:
        for member in tf:
            name=Path(member.name).name
            if name not in ('galbot_success.hdf5','running_args.json') or not member.isfile():continue
            assert name not in files and 0<member.size < (6*1024**3 if name.endswith('hdf5') else 2048)
            dest=p/name
            if not dest.exists():
                tmp=dest.with_suffix('.partial')
                with tf.extractfile(member) as a,tmp.open('wb') as b:
                    while block:=a.read(2**20):b.write(block)
                assert tmp.stat().st_size==member.size
                tmp.replace(dest)
            assert dest.stat().st_size==member.size
            files[name]=dict(size=member.size,sha256=sha(dest))
    assert 'galbot_success.hdf5' in files
    info=dict(episode=episode,split='train',action_hash=row['action_hash'],frames=ix['frames'],filename=fname,revision=revision,archive_sha256=meta.etag,files=files)
    tmp=p/'source.tmp'
    tmp.write_text(json.dumps(info,indent=2))
    tmp.replace(p/'source.json')
    print('ready',episode,files['galbot_success.hdf5']['size'])
if __name__=='__main__':
    import sys
    numbers=list(map(int,sys.argv[1:]))
    assert len(numbers)==len(set(numbers)) and 1<=len(numbers)<=215
    for n in numbers:
        fetch(n)
