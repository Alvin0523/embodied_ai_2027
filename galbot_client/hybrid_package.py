"""Private local image construction and audit for a frozen hybrid stage.

Build on a CPU node from the explicit runtime allowlist only. Nothing is uploaded.
"""
import base64
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from archive import Member, UBUNTU, build
from image import interpreter, SITE, PROJECT, BASE_REVISION, COSMOS_REVISION
from package_worker import sha, require, save
from package_verify import verify, TOKEN
import ast
from hybrid_release import files, DIR, SPEC

PARENT=PROJECT / "out/recheck/g1/package-prototype-g1b-1000"
RUNTIME=frozenset("""
absl_py accelerate annotated_doc annotated_types anyio attrs av brotli certifi charset_normalizer
click cloudpickle cuda_bindings cuda_pathfinder cuda_toolkit datasets decord diffusers dill dm_tree
draccus einops farama_notifications filelock fsspec grpcio gymnasium h11 hf_xet httpcore httpcore2
httpx httpx2 huggingface_hub idna importlib_metadata jinja2 jsonlines lazy_importer lerobot
markdown_it_py markupsafe mdurl mergedeep mpmath multiprocess mypy_extensions networkx numpy
nvidia_cublas nvidia_cuda_cccl nvidia_cuda_cupti nvidia_cuda_nvrtc nvidia_cuda_runtime
nvidia_cudnn_cu13 nvidia_cufft nvidia_cufile nvidia_cusolver nvidia_cusparse nvidia_cusparselt_cu13
nvidia_ml_py nvidia_nccl_cu13 nvidia_nvjitlink nvidia_nvshmem_cu13 nvidia_nvtx opencv_python_headless
orjson packaging pandas peft pillow protobuf psutil pyarrow pydantic pydantic_core pygments
python_dateutil pyyaml regex requests rich safetensors scipy setuptools shellingham sympy termcolor
timm tokenizers toml torch torchcodec torchvision tqdm transformers triton truststore typer
typing_extensions typing_inspect typing_inspection tzdata urllib3 wrapt xxhash zipp
""".split())

def runtime():
    remaining=set(RUNTIME)
    versions=[]
    owners={}
    cpu=[]
    accel=[]
    root=PROJECT/'.train-env/lib/python3.12/site-packages'
    for wh in sorted(root.glob("*.dist-info")):
        name,ver=wh.name.removesuffix(".dist-info").split("-",1)
        if name not in RUNTIME:continue
        remaining.remove(name)
        versions.append(name+"=="+ver)
        with (wh/"RECORD").open(newline="") as stream:
            for fn,digest,size in csv.reader(stream):
                p=PurePosixPath(fn)
                if (not p.name or '..' in p.parts or p.is_absolute() or
                    set(p.parts)&{'test','tests','benchmarks','__pycache__'} or
                    fn.endswith(('.pyc','.pyo','.pth')) or fn.startswith(('torch/bin/protoc','hopper/')) or
                    p.name in {'RECORD','direct_url.json','INSTALLER','REQUESTED'}):continue
                # This optional import hint has a stale length in the decord wheel.
                # The actual library and all Python sources retain their RECORD pins.
                if fn=='transformers/testing_utils.py':continue
                if name=='decord' and p.name=='top_level.txt':continue
                require(size.isdigit() and digest.startswith('sha256='),f'unpinned member {fn}')
                if fn in owners:
                    require(owners[fn]==(size,digest),f"alias conflict {fn}")
                    continue
                owners[fn]=(size,digest)
                dst=accel if name.startswith(('torch','triton','nvidia_','cuda_'))else cpu
                source=root/fn
                if fn in {'httpx/_urls.py','httpx2/_urls.py','pydantic/networks.py','urllib3/util/url.py'}:
                    data=source.read_bytes()
                    require(hashlib.sha256(data).digest()==base64.urlsafe_b64decode(digest[7:]+'=='),
                            'unverified upstream source')
                    # Replace sample login syntax in the docstrings only. Keep
                    # the validator strict for every file in the finished image.
                    before=ast.parse(data,filename=fn)
                    docs=[(a.lineno,a.end_lineno)for a in ast.walk(before)if isinstance(a,ast.Expr)and
                          isinstance(a.value,ast.Constant)and isinstance(a.value.value,str)]
                    for m in TOKEN.finditer(data):
                        line=data.count(bytes([10]),0,m.start())+1
                        require(m.group().lower().startswith(b'http') and any(x<=line<=y for x,y in docs),
                                'expected a sample URL inside documentation only')
                    new=TOKEN.sub(b'https://',data)
                    compile(new,fn,'exec')
                    def code(t):
                        for item in ast.walk(t):
                            if isinstance(item,ast.Expr) and isinstance(item.value,ast.Constant)and isinstance(item.value.value,str):
                                item.value.value=''
                        return ast.dump(t)
                    require(code(before)==code(ast.parse(new)),'non-documentation change')
                    dst.append(Member(f"{SITE}/{fn}",new))
                    continue
                dst.append(Member(f"{SITE}/{fn}",source,executable="/bin/" in fn,size=int(size),
                    sha256="sha256:"+base64.urlsafe_b64decode(digest[7:]+'==').hex()))
    require(not remaining,f"missing runtime packages {remaining}")
    cpu.append(Member("app/licenses/runtime-versions.txt",("\n".join(sorted(versions))+"\n").encode()))
    return cpu,accel

def collect(stage):
    proof=json.loads((stage/'stage.json').read_text())
    require(proof['reference']==SPEC,"unrecognised source pin")
    code,reg=files()
    require(set(proof['source'])==code.keys() and set(proof['objects'])==reg.keys(),"stage drift")
    groups={'python':interpreter()}
    groups['libs'],groups['accelerator']=runtime()
    groups.update(client=[],base=[],policy=[])
    for name,text in sorted(code.items()):
        data=text.encode()
        require(hashlib.sha256(data).hexdigest()==proof['source'][name] and
                (stage/'app'/name).read_bytes()==data,f'changed source file {name}')
        groups['client'].append(Member('app/'+name,data))
    for name,p in sorted(reg.items()):
        require((stage/'app'/name).resolve(strict=True)==p.resolve(strict=True),'unapproved stage object')
        key='base' if name.startswith('.cache/') else 'policy'
        groups[key].append(Member("app/"+name,p))
    for k,v in groups.items():
        print(k,len(v),sum(m.size for m in v),flush=True)
    return groups

def main(label,cmd):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','requires CPU only')
    require(re.fullmatch(r'r\d{2}',label),'invalid stage')
    stage=DIR/label
    out=stage/'private'
    if cmd=='verify':
        verify(out)
        return
    require(cmd in ('plan','build'),'input command')
    groups=collect(stage)
    if cmd=='plan':return
    out.mkdir(exist_ok=False)
    (out/'tools').symlink_to(PARENT/'tools',target_is_directory=True)
    inventory={}
    for group in groups.values():
        for i,m in enumerate(group):
            pin=m.sha256
            if not pin:
                pin="sha256:"+(hashlib.sha256(m.source).hexdigest() if isinstance(m.source,bytes) else sha(m.source))
                group[i]=replace(m,sha256=pin)
            require(m.name not in inventory,"duplicate member")
            inventory[m.name]=[m.size,pin]
    save(out/'inventory.json',inventory)
    provenance=dict(status='private local evaluation only',reference=SPEC,stage=sha(stage/'stage.json'),
                    inventory_sha256=sha(out/'inventory.json'),image_base=UBUNTU,
                    base_model=BASE_REVISION,cosmos=COSMOS_REVISION,seed=3982,prefix=4,wire_dim=20,
                    profile=json.loads((stage/'app/hybrid-profile.json').read_text()))
    save(out/'provenance.json',provenance)
    print('building',len(inventory),'runtime files',flush=True)
    result=build(PARENT/'base',out/'build',groups.values(),tag='local-prototype',prefix=4,
                 seed=3982,wire_dim=20,level=1,workers=3)
    save(out/'receipt.json',result)
    print('built private archive',result['bytes'],result['sha256'],flush=True)
    verify(out)

if __name__=='__main__': main(*sys.argv[1:])
