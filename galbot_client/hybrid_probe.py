"""Test isolated imports with the packaged dynamic loader and immutable site-packages."""
import json,subprocess,sys,os,tempfile
from pathlib import Path
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
p=Path('out/recheck/hybrid-release')/sys.argv[1]/'private'
root=(p/'bundle/rootfs').resolve(strict=True)
receipt=json.loads((p/'receipt.json').read_text())
conf=json.loads((p/'build/oci/blobs/sha256'/receipt['config'][7:]).read_bytes())['config']
assert conf['User']=='65532:65532' and (p/'readers.json').is_file()
lib=root/'usr/lib/x86_64-linux-gnu'
binary=root/'opt/python/bin/python3.12'
cmd=[str(lib/'ld-linux-x86-64.so.2'),'--inhibit-cache','--library-path',f'{lib}:{root}/opt/python/lib',str(binary),'-Bu']
env=dict(z.split('=',1)for z in conf['Env'])
with tempfile.TemporaryDirectory(dir=p)as home:
    env.update(HOME=home,TMPDIR=home,HF_HOME=home+'/hf',CUDA_VISIBLE_DEVICES='',
               PATH=f'{root}/opt/python/bin:{root}/usr/bin',CANDIDATE_ROOT=str(root/'app'))
    test=Path('iteration/feedback_private_test.py').read_text()
    subprocess.run(cmd+['-c',test],env=env,cwd=root/'app',timeout=450,check=True)
print('Offline CPU import and two-state construction OK',receipt['sha256'],flush=True)
