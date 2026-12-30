"""Collect only the live Python dependencies of the successful hybrid.

Run in the project root. Offline code generation. No evaluator or model load.
"""
from pathlib import Path
import ast, builtins, hashlib, json, re, symtable, sys
P=Path(__file__).resolve().parents[1]
import os
CAMPAIGN=os.environ.get('GALBOT_HYBRID_COLLECTION','finish-fast')
if not re.fullmatch(r'[a-z0-9-]{2,39}',CAMPAIGN):raise ValueError('invalid collection')
REF=P/'out/recheck/hybrid'/CAMPAIGN
DIR=P/'out/recheck/hybrid-release'
SPEC='3474b62dbf951be70b5c289f1500c9a67f80f054b3744634fa5751f724a9243a'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
if CAMPAIGN!='finish-fast':
    SPEC=os.environ['GALBOT_HYBRID_DIGEST']
if sha(REF/'sources.json')!=SPEC:raise ValueError('reference changed')
pins=read(REF/'sources.json')
def pinned(p):
    name=str(p)
    if name not in pins:return P/p
    src=REF/'source'/p
    if sha(src)!=pins[name]:raise ValueError('modified frozen input '+name)
    return src

def profile():
    if CAMPAIGN=='finish-fast':return dict(lift='pose',insertion='momentum',wall='corridor')
    cases=read(pinned(REF.relative_to(P)/'plan.json'))
    held=[]
    for s in cases:
        if any(k in s for k in ('probe_arm','probe_pair','learn_draw','probe_weights','demo_descent','check_fingers')):
            raise ValueError('pilot or exploration rows are not a complete competition policy')
        if s.get('interface')!='participant' or s.get('rng')!=3982:
            raise ValueError('only a measured participant profile may be exported')
        if 'galbot_client/hybrid_backend.py' not in pins:
            raise ValueError('no fixed participant backend')
        held.append(dict(lift=s['lift_mode'],insertion=s['insertion'],wall=s['wallctl'],turn=s['turn'],
           park=s['park'],approach_planner=s.get('approach_planner'),
           return_margin=s.get('return_margin',False),hand_guard=s.get('hand_guard',False),
           verify_trend=s.get('verify_trend',False),
           **{key:s[key] for key in ('release_guard','reach_forecast','transport_forecast','brake_margin','verify_again','late_verification','positive_entry','surface_checks','early_descent','wrist_response','review_slide','settle_retry','inward_reach','withdraw_progress','seat_rebound','verify_unload','finger_clearance','retry_after_pressure','free_roll','calibrated_retry','settle_entry','supported_clearance','post_release','soft_mount','shift_approach','grip_alignment','glide','preshape','landing','touch_feedback','expert_descent','placement_envelope','opening_damping','focus_lid','shear_check','final_support','wall_pivot') if key in s}))
    if not held or any(r!=held[0] for r in held):
        raise ValueError('a single fixed controller is required')
    return held[0]

params=read(P/'out/recheck/frontier-bundle/inference.json')
assert params['checkpoint_step']==13832
from functools import lru_cache
@lru_cache(None)
def pathof(k):
    for rel in [Path('iteration')/(k+'.py'),Path(k+'.py')]:
        if str(rel)in pins:
            return pinned(rel)
        if (P/rel).is_file() and k not in ('setup','site','token','code','email','logging'):
            return P/rel
def source(k):
    p=pathof(k)
    if p is None:raise LookupError(k)
    data=p.read_text()
    if k=='g1_world_codec':
        data=data[:data.index('try:')]+"import g1d6_codec as d6\n"+data[data.index('def _chains('):]
    if k=='eval_galbot':
        i=data.index('data=Path(');j=data.index('def load(device)')
        data=data[:i]+"ck=os.environ['ECM_CHECKPOINT']\ntask="+repr(params['task'])+'\n'+data[j:]
    elif k=='evening_wipe_entry':
        cfg=read(P/'out/wipe/w12.json')[0]
        clean={w:cfg[w]for w in ('anchor','seed','clearance','zone','min_samples')}
        assert clean['anchor']=='onpolicy' and clean['seed']==0 and clean['zone']=='right'
        data=data.replace("json.loads(Path('out/wipe/w12.json').read_text())[0]",repr(clean))
    elif k=='frontier_replace':
        data=data.replace("self.prefix=prefix","assert len(prefix)==0")
    elif k=='night_close_policy':
        data=data.replace("self.prefix,self.pickup,self.release,self.mode=prefix,pickup,release,mode","self.pickup,self.release,self.mode=pickup,release,mode").replace("self.cut=len(prefix)","assert len(prefix)==0;self.cut=0")
    elif k=='pack_gate':
        i=data.index('        d=torch.load(');j=data.index('        self.log=',i)
        data=data[:i]+'        self.lo,self.hi=np.array('+repr(params['release_bounds'])+')\n'+data[j:]
    elif k=='opening_trial':
        data=data.replace("json.loads((P/'instruction.json').read_text())['opening']",repr(params['opening']))
    elif k=='contact_eval':
        i=data.index('    fit=json.loads(');j=data.index('    assert fit[',i)
        conf=dict(seed=params['contact_seed'],draw_hash=params['contact_draw_hash'])
        data=data[:i]+"    assert pool=='alltrain'\n    fit=pair="+repr(conf)+'\n'+data[j:]
    return data

def graph_names(node):
    table=symtable.symtable(ast.unparse(node),'runtime','exec')
    def names(tab):
        for v in tab.get_symbols():
            if v.is_referenced() and v.is_global():yield v.get_name()
        for child in tab.get_children():yield from names(child)
    found=set(names(table))
    if any(isinstance(n,(ast.ListComp,ast.DictComp,ast.SetComp))for n in ast.walk(node)):
        # Python 3.12 can mark inlined comprehension locals as global in a
        # module-level symtable. Only remove a comprehension induction name
        # if no nested code object actually looks it up at module scope.
        import dis,types
        def reads(code):
            for instr in dis.get_instructions(code):
                if instr.opname in ('LOAD_GLOBAL','LOAD_NAME','LOAD_FROM_DICT_OR_GLOBALS'):
                    yield instr.argval
            for inner in code.co_consts:
                if isinstance(inner,types.CodeType):yield from reads(inner)
        candidates={t.id for n in ast.walk(node) if isinstance(n,ast.comprehension)
                    for t in ast.walk(n.target) if isinstance(t,ast.Name)}
        found-=candidates-set(reads(compile(ast.unparse(node),'runtime','exec')))
    return found
def targets(t):
    if isinstance(t,ast.Name):return [t.id]
    if isinstance(t,(ast.List,ast.Tuple)):return [k for i in t.elts for k in targets(i)]
    return []

class Namespace:
    def __init__(self,k):
        self.k=k; self.seq=[]; self.symbols={}; self.star=[]; self.keep=set()
        tree=ast.parse(source(k))
        for n in tree.body:
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                for w in n.names:
                    node=(ast.Import(names=[w])if isinstance(n,ast.Import)else
                          ast.ImportFrom(module=n.module,names=[w],level=n.level))
                    if w.name=='*':
                        self.star.append(node)
                        self.seq.append(node)
                    else:
                        self.add(node,[w.asname or w.name.split('.')[0]])
            elif isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef)):
                if isinstance(n,ast.ClassDef):
                    n.body=[m for m in n.body if not (isinstance(m,ast.FunctionDef)and
                         ((k,n.name,m.name) in OMIT))]
                self.add(n,[n.name])
            elif isinstance(n,ast.Assign):
                self.add(n,[t for item in n.targets for t in targets(item)])
            elif isinstance(n,ast.AnnAssign):self.add(n,targets(n.target))
    def add(self,n,keys):
        if keys:
            self.seq.append(n)
            for k in keys:self.symbols[k]=n

OMIT={('joint_eval','Joint','check'),('intent_replace_contact','LearnedContact','predict'),
      ('frontier_replace','Probe','predict'),('night_close_policy','Approach','predict'),
      ('night_wipe_policy','Lower','predict'),('night_wipe_faces','Faces','predict'),
      ('night_wipe_policy','Lower','__init__'),('night_wipe_faces','Faces','__init__')}
modules={}
def ns(k):
    if k not in modules:modules[k]=Namespace(k)
    return modules[k]
def resolve(k,key,seen=frozenset()):
    if k in seen:return False
    scope=ns(k)
    if key in scope.symbols:return True
    return any(pathof(n.module)and resolve(n.module,key,seen|{k})for n in scope.star)

def local_imports(node):
    # Local imports inside a function are required by their own import statements.
    for part in ast.walk(node):
        if isinstance(part,ast.ImportFrom) and part.module and not part.level and pathof(part.module):
            for item in part.names:
                request(part.module,item.name)
        elif isinstance(part,ast.Import):
            for item in part.names:
                if pathof(item.name):
                    prefix=item.asname or item.name
                    for obj in ast.walk(node):
                        if isinstance(obj,ast.Attribute)and isinstance(obj.value,ast.Name)and obj.value.id==prefix:
                            request(item.name,obj.attr)

def request(k,key):
    s=ns(k)
    if key not in s.symbols:
        for n in s.star[::-1]:
            if pathof(n.module) and resolve(n.module,key):
                s.keep.add(n)
                request(n.module,key)
                return
        if key in dir(builtins) or key in ('__file__','__name__','__package__'):return
        raise ValueError('unknown '+k+'.'+key)
    n=s.symbols[key]
    if n in s.keep:return
    s.keep.add(n)
    local_imports(n)
    if isinstance(n,(ast.Import,ast.ImportFrom)):return
    for name in sorted(graph_names(n)):
        request(k,name)
        imp=s.symbols.get(name)
        if isinstance(imp,ast.Import) and pathof(imp.names[0].name):
            for a in ast.walk(n):
                if isinstance(a,ast.Attribute)and isinstance(a.value,ast.Name)and a.value.id==name:
                    request(imp.names[0].name,a.attr)

def collect():
    data=pinned('galbot_client/hybrid_backend.py').read_text()
    data=data.replace('step = json.loads((root / "ready.json").read_text())["step"]','step = 13832')
    local_imports(ast.parse(data))
    # Keep the processor letterbox registration, which is an intentional side effect.
    out={'galbot_client/hybrid_backend.py':data,
         'iteration/train_galbot.py':(P/'train_galbot.py').read_text().split('if __name__')[0]}
    for k,s in sorted(modules.items()):
        if not s.keep or k=='train_galbot':continue
        text='\n\n'.join(ast.unparse(n)for n in s.seq if n in s.keep)+'\n'
        if k=='eval_galbot':text='import train_galbot\n'+text
        compile(text,k+'.py','exec')
        out['iteration/'+k+'.py']=text
    return out
if __name__=='__main__':
    out=collect()
    print(len(out),sum(len(x)for x in out.values()))
    for k,v in out.items():
        if re.search(r'sbatch|scancel|\.parquet|\bsubprocess\b|/home/|/tier1/|\bSLURM_|\.rglob\(|from benchmark|pilot/lid-root|galbot-live/(deadline|report-path)|obs/|states/|\.read_csv|__main__.*:',v):print('inspect',k)
