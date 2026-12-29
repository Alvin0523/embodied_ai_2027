"""Build a private, offline inference tree for the mandatory GalBot protocol.
A source allowlist and the resource pins stay outside the staged application.
Only self-contained files are eligible for the image.
"""
import hashlib,json,os,re,sys
from pathlib import Path
from hybrid_export import P,DIR,REF,SPEC,collect,read,pins,profile,pinned
sys.path.insert(0,str(P/'iteration'))
import frontier_bundle as base
from image import _check_content

def files():
    code=collect()
    paths=base.groups()
    for f in ('__init__','actions','client'):
        code['galbot_client/'+f+'.py']=pinned(Path('galbot_client')/(f+'.py')).read_text()
    code['galbot_client/__main__.py']=(P/'galbot_client/hybrid_main.py').read_text()
    code['hybrid-profile.json']=json.dumps(profile(),sort_keys=True)+'\n'
    for p in paths['client']:
        code[str(p.relative_to('ecm2027_sim_track'))]=(P/p).read_text()
    # Static client state only. Keep all simulator configuration, hosts,
    # assessments, demonstration IDs, research outputs and task tapes outside.
    materials=set(paths['specialist']+paths['calibration'])
    admitted={'.json','.npz','.npy','.pt'}
    for path in pins:
        if path.startswith('out/') and not path.startswith('out/recheck/hybrid/') and Path(path).suffix in admitted:
            materials.add(Path(path))
    materials.add(Path('out/recheck/field/entry-pose-v1.json'))
    materials.add(Path('out/recheck/models/anchor-onpolicy-0.npz'))
    materials.add(Path('out/recheck/tilt.npz'))
    # The W12 transport ensemble is initialized only after lifting the
    # sponge. The frozen participant's Python imports omit these file paths.
    # Both tensors are required even if a cold-start probe did not open them.
    for i,sha in enumerate(('30f4d1a1b4d36d22bd2958bc8c39480347f21d0e635c98907ad2aefe317b1fbd',
                            '6d4aa3ed8d98ad0c3471046edef79042c2f84c7d8a9b9039ed04c6474f7e0341')):
        p=Path('out/wipe/models')/f'{i}.pt'
        if hashlib.sha256(pinned(p).read_bytes()).hexdigest()!=sha:
            raise ValueError(f'changed wipe expert {i}')
        materials.add(p)
    registry={}
    for p in sorted(materials):
        p=Path(p)
        assert not p.is_absolute() and '..' not in p.parts
        assert p.suffix in admitted and not any(k in p.parts for k in ('assist','episodes','dev','train','tests','logs'))
        source=(REF/'source'/p)if str(p)in pins else P/p
        if str(p) in pins:
            assert hashlib.sha256(source.read_bytes()).hexdigest()==pins[str(p)]
        if p.suffix=='.json':
            obj=read(source)
            if p.name=='install-offset-v1.json':obj['models']={obj['selected']:obj['models'][obj['selected']]}
            if p.name=='fit.json'and p.parent.name=='night-roll':obj.pop('episode_angles',None)
            if p.name=='contact-down-train-v1.json':
                # Inference verifies the literal bytes of the frozen calibration.
                # Re-serializing it would change the digest at the first wall.
                assert str(p) in pins and obj['split']=='train'
                code[str(p)]=source.read_bytes().decode('utf8')
            else:
                code[str(p)]=json.dumps(obj,allow_nan=False)
        else:registry[str(p)]=source
    for group in ('base','tokenizer','checkpoint'):
        for p in paths[group]:registry[str(p)]=(P/p).resolve(strict=True)
    for name,v in code.items():
        if name.endswith('.py'):compile(v,name,'exec')
        _check_content(v.encode(),name)
        if 'SLURM_' in v or 'sbatch' in v or 'self.prefix[' in v or 'states/rigid_object' in v:
            raise ValueError('non-runtime component '+name)
    for name,p in registry.items():
        if not p.is_file()or p.is_symlink():raise ValueError(name)
        if p.suffix in ('.json','.txt','.md'):_check_content(p.read_bytes(),name)
    return code,registry

def prepare(label):
    assert re.fullmatch('r[0-9]{2}',label)
    src,objects=files()
    assert not src.keys()&objects.keys()
    root=DIR/label
    app=root/'app'
    app.mkdir(parents=True,exist_ok=False)
    hashes={}
    for name,v in sorted(src.items()):
        dst=app/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(v.encode())
        hashes[name]=hashlib.sha256(v.encode()).hexdigest()
    # Local validation uses links to the allowlisted weights only. Packaging
    # will materialize bytes from the bound registry and check hashes.
    for name,p in objects.items():
        dst=app/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.symlink_to(p)
    proof=dict(reference=SPEC,source=hashes,objects={k:str(p.relative_to(P)) if p.is_relative_to(P) else k for k,p in objects.items()})
    (root/'stage.json').write_text(json.dumps(proof,sort_keys=True,indent=2))
    print(label,len(src),len(objects),round(sum(p.stat().st_size for p in objects.values())/1e9,3),'GB')
if __name__=='__main__':prepare(sys.argv[1])
