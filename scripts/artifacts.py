"""Copy only the recorded run inputs from the trusted source workstation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/'scripts/artifacts.json'
os.chdir(ROOT)

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def record():
    paths = set()
    for location in ['pilot/batch1_16', 'pilot/batch-1798019723/checkpoints/001000/pretrained_model',
                     'iteration/features', 'iteration/cache', '.cache/hub/models--nvidia--Cosmos-Reason2-2B',
                     '.cache/hub/models--nvidia--GR00T-N1.7-3B']:
        paths.update(f for f in Path(location).rglob('*') if f.is_file())
    paths.update([Path('iteration/final/decoder.pt'),Path('iteration/final/adamw.pt')])
    for path in list(paths):
        while path.is_symlink():
            path=Path(os.path.normpath(path.parent / path.readlink()))
            if not path.is_relative_to('.cache/hub') or '..' in path.parts:
                raise ValueError(path)
            paths.add(path)
    result={}
    for path in sorted(paths):
        result[str(path)] = str(path.readlink()) if path.is_symlink() else [path.stat().st_size,sha(path)]
    MANIFEST.write_text(json.dumps(result,indent=1)+'\n')

def verify(full=False):
    errors=[]
    manifest=json.loads(MANIFEST.read_text())
    for name,entry in manifest.items():
        p=Path(name)
        if isinstance(entry,str):
            ok=p.is_symlink() and str(p.readlink())==entry and p.is_file()
        else:
            ok=p.is_file() and not p.is_symlink() and p.stat().st_size==entry[0]
            if ok and full:
                ok=sha(p)==entry[1]
        if not ok:errors.append(name)
    if errors:
        raise SystemExit(f'{len(errors)} missing or mismatched artifacts. Run scripts/artifacts.py pull from a trusted source. First five errors: {errors[:5]}')
    print(f'Checked {len(manifest)} artifact paths. SHA-256 verification: {full}')

def pull(source,dry):
    files=json.loads(MANIFEST.read_text())
    if any(Path(p).is_absolute() or '..' in Path(p).parts for p in files):
        raise ValueError('Invalid manifest path')
    cmd=['rsync','-a','--no-owner','--no-group','--partial','--safe-links','--info=progress2','--files-from=-']
    if dry:cmd.append('--dry-run')
    subprocess.run(cmd+['--',source.rstrip('/')+'/',str(ROOT)+'/'],input='\n'.join(files)+'\n',text=True,check=True)
    if not dry:verify(True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['pull','verify'])
    parser.add_argument('source',nargs='?')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.action=='verify':verify(True)
    elif args.source:pull(args.source,args.dry_run)
    else:parser.error('pass user@host:/absolute/path/to/project')
