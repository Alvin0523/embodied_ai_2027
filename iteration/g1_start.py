"""Submit a reviewed, time-limited NVIDIA GR00T run under the shared account budget."""
import datetime, fcntl, hashlib, json, os, pathlib, re, sys, time
from evening_budget import BASE, D, ROOT, S
from evening_capacity import capacity, queue
from confirm_watch import shell, stamp, atomic
P = pathlib.Path
ROOT1 = P('out/recheck/g1')
DATA = P('out/recheck/g1-data/train-v2')
N = ROOT1 / 'Isaac-GR00T'
REV = "373d34e2723d928870157d07dc216a19a624b5bb"
SRC = "83485ee431d67abd90f3d7032e917df368bef05f"
INDEX = '5511d668af0291d5e0c746087d4a57d996046c7639072868f2519fc978ce91f6'
LIMIT = datetime.datetime(2026, 12, 29, 17, 25, tzinfo=datetime.timezone.utc).timestamp()
def sha(p):
    return hashlib.sha256(P(p).read_bytes()).hexdigest()
def allowed(root, *, until=LIMIT):
    dirs = [BASE, BASE.parent, ROOT, D, S, S.parent, ROOT1, root,
        *map(P, ['out/finish','out/carry','out/wipe','out/joint-pilot','out/joint-drive','out/transfer'])]
    return time.time() < until and not any((p/'STOP').exists() for p in dirs)
D6_INDEX = 'a07b58b65f05e29a4dbc638057ff2c71bc128484b9bcfc7caeee73a57a5ba52e'
MIX_BASE=P("out/recheck/g1-open/roots")
MIX_INDEX='a43ce37b6d06732fb1ce3fd6539d186b76b25ade607e4d94f6b509f986a04451'
def manifest(recipe):
    return MIX_BASE/'index.json' if recipe=='mix' else recipe_paths(recipe)[0]/'train-index.json'

def recipe_paths(recipe):
    assert recipe in ('g1','d6','full-range','mix')
    inputs = DATA.parent/'train-d6' if recipe in ('d6','mix') else DATA
    index = MIX_INDEX if recipe=='mix' else D6_INDEX if recipe=='d6' else INDEX
    config = DATA.parent/('clean-letterbox' if recipe=='g1' else 'clean-d6')
    modality='iteration/g1d6_modality.py' if recipe in ('d6','mix') else 'iteration/g1_data_modality.py'
    return inputs,index,config,modality

def dispatch(name, kind, gpu, micro, visual, minutes, recipe='g1'):
    assert __debug__ and re.fullmatch(r'[a-z][a-z0-9-]{1,40}',name)
    assert kind in ('smoke','train','resume') and gpu in (1,2,4,8)
    assert visual in (0,1) and 1 <= micro <= 32 and 32 % (gpu*micro) == 0
    assert 3 <= minutes <= 715
    root = ROOT1/'runs'/name
    root.mkdir(parents=True,exist_ok=True)
    assert allowed(root) and (ROOT1/'source/verified').read_text().strip()==REV
    assert shell('git','-C',str(N),'rev-parse','HEAD').strip()==SRC
    inputs,index,prepared,modality=recipe_paths(recipe)
    assert sha(manifest(recipe))==index
    orig = P('.cache/hub/models--nvidia--GR00T-N1.7-3B/snapshots')/REV
    for line in (ROOT1/'source/shards.sha256').read_text().splitlines():
        _,file=line.split()
        if file in ('config.json','processor_config.json'):
            x=json.loads((orig/file).read_text())
            fields=x if file=='config.json' else x['processor_kwargs']
            fields['letter_box_transform']=True
            if recipe!='g1': fields['use_percentiles']=False
            assert x==json.loads((prepared/file).read_text())
        else:
            assert (orig/file).samefile(prepared/file)
    spec = dict(gpus=gpu, episode_sampling_rate=(0.01 if recipe=='mix' else 0.02), micro=micro, accumulation=32//(micro*gpu), visual=visual,
        steps=(2 if kind=='smoke' else 20000), save=(2 if kind=='smoke' else 1000),
        recipe=recipe, dataset_sha256=index, model=REV, nvidia=SRC, source={p:sha(p) for p in
        ('iteration/g1_start.py',modality,'pilot/g1.sh', str(prepared/'processor_config.json'),str(prepared/'config.json'))})
    if recipe=='mix':
        assert gpu==2 and micro==8
        assert sha(inputs/'train-index.json')==D6_INDEX
        sched = MIX_BASE.parent/'schedule-100-0.5-256.json'
        meta=json.loads(sched.read_text())
        assert meta['root']==index and meta['ds_weights_alpha']==0.5
        assert meta['episode_sampling_rate']==0.01 and meta['shard_size']==256
        assert meta['seed']==42 and meta['split']=='train'
        check=json.loads((MIX_BASE.parent/'verified.json').read_text())
        assert check['schedule']==sha(sched)
        assert check['stream_sha256']=='f56316475c7d14e6bac201edb22e7c243d52a509674c88f643a611f7825f706c'
        assert check['native_statistics_sha256']==sha(MIX_BASE.parent/'mix-stats.json')
        spec.update(shard_size=256,ds_weights_alpha=0.5)
        for artifact in [sched, MIX_BASE.parent/'verified.json',MIX_BASE.parent/'mix-stats.json',
                         P('iteration/g1_open_data.py'), P('iteration/g1_open_verify.py'),
                         P('iteration/g1_open_schedule.py')]:
            spec['source'][str(artifact)] = sha(artifact)
    if recipe in ('d6','mix'):
        spec['source']['iteration/g1d6_codec.py']=sha('iteration/g1d6_codec.py')
    with (D/'match-submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        plan=root/'train.json'
        label='ecm-g1-'+name
        from htx_jobs import logical,record
        jobs=logical(queue())
        if kind=='resume':
            assert any((root/'model'/name).glob('checkpoint-*/trainer_state.json'))
            previous=json.loads(plan.read_text())
            assert previous.get('recipe','g1')==recipe
            assert previous.get('episode_sampling_rate',0.10)==spec['episode_sampling_rate']
            assert all(spec[k]==previous[k] for k in ('dataset_sha256','model','nvidia','steps','visual','save'))
        elif (root/'job.id').exists():
            print('Already dispatched', (root/'job.id').read_text())
            return
        else:
            assert not (root/'model').exists()
        assert allowed(root) and time.time()+60*(minutes+1) < LIMIT
        assert all(j[1]!=label for j in jobs) and capacity(jobs)>=gpu
        for item,signature in spec['source'].items():
            dst=root/'snapshots'/signature/P(item).name
            dst.parent.mkdir(exist_ok=True,parents=True)
            if not dst.exists():dst.write_bytes(P(item).read_bytes())
            assert sha(dst)==signature
        atomic(plan,json.dumps(spec,indent=2))
        args=['sbatch','--parsable','-p','raus','--nodes=1','--ntasks=1',
            '--cpus-per-task='+str(min(48,10*gpu)), '--mem='+str(min(600,100*gpu))+'G',
            '--gres=gpu:'+str(gpu),'--no-requeue','--time='+str(minutes),
            '--deadline='+datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
            '-J','htx','-o',str(root/'%j.log'),'pilot/g1.sh',name,kind,str(gpu),str(micro),str(visual),recipe]
        assert capacity(queue())>=gpu and allowed(root)
        jid=shell(*args).split(';')[0].strip()
        assert jid.isdigit()
        atomic(root/'job.id',jid)
        record(jid,label)
        with (root/'runs.jsonl').open('a') as out:
            out.write(json.dumps(dict(id=jid,stamp=stamp(),command=args,parameters=spec))+'\n')
        with P('log.md').open('a') as out:
            fcntl.flock(out,fcntl.LOCK_EX)
            out.write(f'\n### {stamp()} · NVIDIA G1 {name} {kind}\n\nJob {jid} ({recipe}) uses {gpu} GPU(s), {micro} examples per rank, {spec["accumulation"]} accumulation steps, batch 32. Sample {spec["episode_sampling_rate"]} per episode split. Train the projector and entire diffusion head with {"trainable" if visual else "frozen"} vision, frozen language, official GR00T weights and all 802 train episodes. [Manifest]({plan.resolve()})\n')
        print(stamp(),name,jid,spec)
if __name__=='__main__':
    if sys.argv[1]=='--verify':
        root=ROOT1/'runs'/sys.argv[2]
        assert __debug__ and allowed(root)
        spec=json.loads((root/'train.json').read_text())
        assert all(sha(path)==digest for path,digest in spec['source'].items())
        recipe=sys.argv[7]
        assert spec['recipe']==recipe
        assert spec['dataset_sha256']==sha(manifest(recipe))
        assert os.environ['SLURM_JOB_ID']==(root/'job.id').read_text().strip()
        assert [spec[k] for k in ('gpus','micro','visual')]==list(map(int,sys.argv[4:7]))
    else:
        dispatch(*sys.argv[1:3], *map(int,sys.argv[3:7]), *sys.argv[7:])
