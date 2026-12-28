"""Produce an isolated public-sensor-only development index for paired V17 offline scoring.

No optimizer, fitting, weights or training statistics. No held-out/test episodes.
"""
from generalist_codec_eval17_source import *
from generalist_trajectory_data import files,load
from generalist_odopublic_codec import sequence,bilateral
from generalist_data import LAGS
from collections import Counter
import concurrent.futures,traceback
import pyarrow.parquet as pq
import torch
SENSORS=ROOT/'observations'
PROOF=ROOT/'proof'
OUTPUT=EVAL/'index.json'

def index(row,q):
    groups=[];counts={};e=int(row['episode'])
    for _,v,m,tag in files([row],('edges','approach'),dev=True):
        meta=load(m);ix=meta['ix'].long()
        assert meta['dev'].all() and (meta['episode']==e).all()
        assert (ix.diff()>0).all() and ix.min()>=0 and ix.max()<len(q)
        assert torch.equal(meta['context'][:,18:95],q[ix])
        # Features were generated from the same public raw joints.
        visual=load(v)
        assert torch.equal(visual['ix'],ix) and torch.equal(visual['raw'],q[ix])
        groups.append(ix);counts[tag]=len(ix)
    ix=torch.cat(groups).sort().values
    assert ix.unique().numel()==len(ix) and ix.min()==0
    return ix,counts

def aligned(row,a):
    p=Path(row['parquet_root'])
    src,=list((p/'data').rglob('*.parquet'))
    raw=pq.read_table(src,columns=['observation.state','frame_index'],use_threads=False)
    n=int(row['frames'])
    assert np.array_equal(raw['frame_index'].to_numpy(),np.arange(n))
    q=raw['observation.state'].combine_chunks().values.to_numpy().astype('f',copy=False).reshape(n,77)
    full=a['joint_pos'];valid=[]
    for start in np.flatnonzero(np.all(full[:len(full)-n+1]==q[0],axis=1)):
        if full[start:start+n].tobytes()==q.tobytes():valid.append(int(start))
    assert len(valid)==1,('ambiguous current public joints',len(valid))
    offset=valid[0]
    values={key:torch.from_numpy(a[key][offset:offset+n].copy())for key in SENSOR_KEYS}
    assert torch.equal(values['joint_pos'],torch.from_numpy(q.copy()))
    return values,offset,sha(q.tobytes())

def validate(source,ix):
    q,p,r=[source[k] for k in SENSOR_KEYS]
    with torch.no_grad():
        pos,rot=bilateral(q,p,r)
        dx=float((pos[:,0]-pos[:,1]).abs().max())
        dr=float((rot[:,0]-rot[:,1]).abs().max())
        assert max(dx,dr)<2.e-5 and torch.isfinite(pos).all() and torch.isfinite(rot).all()
        f,used,s,t=sequence(q,p,r,ix)
        assert torch.equal(s,pos[used]) and torch.equal(t,rot[used])
        assert f.shape==(len(ix),50) and f.isfinite().all() and torch.equal(f[:,4:10],p[ix].flatten(1))
        # Independent causal feature reconstruction, using only present and lagged readings.
        now=torch.cat((pos[:,:,:2].mean(1),rot[:,:,:2,0].mean(1),p.flatten(1)),1)
        direct=torch.cat([now[ix]]+[now[ix]-now[(ix-l).clamp_min(0)]for l in LAGS],1)
        assert torch.equal(direct,f)
    return f.float(),dx,dr

def data(i,local=False):
    assert __debug__ and not OUTPUT.exists() and allowed(ROOT)
    row=manifest()[i]
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='v17-dev-')as d:
        src=Source(i,Path(d)/'measurements.hdf5',local=local)
        a,note=src.collect()
        sensors,offset,qhash=aligned(row,a)
    ix,counts=index(row,sensors['joint_pos'])
    values,dx,dr=validate(sensors,ix)
    identity=dict(split='dev',episode=i,action_hash=row['action_hash'])
    obs=dict(identity,**sensors)
    item=dict(identity,ix=ix,features=values)
    r=dict(identity,frames=int(row['frames']),starts=len(ix),views=counts,offset=offset,
           source_frames=len(a['joint_pos']),q_sha256=qhash,ix_sha256=sha(ix.numpy().tobytes()),
           bilateral_xyz=dx,bilateral_rotation=dr,source=note)
    return item,obs,r
def same(a,b):
    assert set(a)==set(b)
    for k,v in a.items():
        if torch.is_tensor(v):assert torch.equal(v,b[k]) and v.dtype==b[k].dtype
        else:assert v==b[k]
def save(path,x):
    if not path.exists():
        tmp=path.with_suffix('.partial')
        torch.save(x,tmp)
        os.link(tmp,path);tmp.unlink()
    same(x,load(path))
    return digest(path)
def config():
    names=['generalist_codec_eval17','generalist_codec_eval17_source','generalist_codec_recover_tree',
            'generalist_odopublic_codec','generalist_data','generalist_trajectory_data',
            'generalist_archive_ranges','generalist_archive_reduced','generalist_archive_chunks','geometry']
    return {name:digest(Path('iteration',name+'.py'))for name in names}
def one(i):
    dest=PROOF/f'{i:03}.json'
    if dest.exists():return i,'ready'
    try:
        v,a,rec=data(i)
        file=f'{i:03}.pt'
        rec['sha256']=save(EVAL/file,v)
        rec['sensors_sha256']=save(SENSORS/file,a)
        write(dest,rec)
        return i,'ok',rec['starts'],rec['source']['bytes_transfer']
    except Exception as e:
        where=traceback.extract_tb(e.__traceback__)[-1]
        return i,'failed',type(e).__name__,Path(where.filename).name,where.lineno,str(e)[:120]if isinstance(e,(ValueError,AssertionError,KeyError))else ''

def lock(rows):
    records=[];counts=Counter()
    for i,row in sorted(rows.items()):
        f=f'{i:03}.pt';r=read(PROOF/f'{i:03}.json')
        assert r['episode']==i and r['action_hash']==row['action_hash'] and r['split']=='dev'
        assert r['sha256']==digest(EVAL/f) and r['sensors_sha256']==digest(SENSORS/f)
        item=load(EVAL/f);q=load(SENSORS/f)
        for k in ('episode','split','action_hash'):assert item[k]==q[k]==r[k]
        ix,views=index(row,q['joint_pos'])
        assert torch.equal(item['ix'],ix) and r['views']==views
        lens=int(row['frames'])
        assert all(q[k].shape==(lens,*shape) and q[k].isfinite().all() for k,shape in SENSOR_KEYS.items())
        assert sha(q['joint_pos'].numpy().tobytes())==r['q_sha256']
        checked,dx,dr=validate(q,ix)
        assert torch.equal(item['features'],checked) and dx==r['bilateral_xyz'] and dr==r['bilateral_rotation']
        assert r['source']['archive']==row['archive'] and r['source']['revision']==REV
        assert set(r['source']['coverage'])==set(SENSOR_KEYS)
        counts.update(views);records.append(r)
    assert len(records)==49 and counts==Counter(original=9798,edges=1589,approach=108)
    assert sum(r['starts']for r in records)==11495
    bytes_read=0
    for line in (ROOT/'meter.jsonl').read_text().splitlines():
        debit_record=json.loads(line);assert debit_record['episode']in rows
        bytes_read+=debit_record['bytes'];assert debit_record['cumulative']==bytes_read<=LIMIT
    assert read(ROOT/'plan.json')['code']==config()
    body=dict(split='dev',evaluation_only=True,version=17,episodes=49,count=49,queries=11495,
              frames=233289,views=dict(counts),lags=list(LAGS),revision=REV,manifest_sha256=PINS,
              codec=CODE,code=config(),bytes_read=bytes_read,peaks=[max(r[k]for r in records)
              for k in ('bilateral_xyz','bilateral_rotation')],records=records,
              note='Only the 49 designated development episodes. Current public sensor history with no future inputs. Do not fit any network, centering, scaling or sampling distribution on these examples. Use the training normalization from the model. Each NNN.pt stores evaluation-only features in ascending ix order.')
    write(OUTPUT,body)
    for f in [OUTPUT,*(EVAL.glob('*.pt')),*(SENSORS.glob('*.pt')),*(PROOF.glob('*.json'))]:
        f.chmod(f.stat().st_mode&0o444)
    print('LOCKED',OUTPUT,digest(OUTPUT),body['queries'],body['peaks'],bytes_read,flush=True)
def main():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    rows=manifest()
    if sys.argv[1:]==['--check']:
        for i in (541,601):
            item,obs,r=data(i,True)
            print(i,r['starts'],r['views'],r['bilateral_xyz'],r['bilateral_rotation'],r['offset'])
        return
    assert sys.argv[1:]==['--run'] and not OUTPUT.exists()
    for p in (EVAL,SENSORS,PROOF):p.mkdir(exist_ok=True,parents=True)
    plan=dict(split='dev',evaluation_only=True,ids=sorted(rows),cap=LIMIT,revision=REV,manifest=PINS,code=config())
    path=ROOT/'plan.json'
    if path.exists():assert read(path)==plan
    else:write(path,plan)
    failed=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2)as pool:
        for info in pool.map(one,sorted(rows)):
            print(info,flush=True)
            if info[1]=='failed':failed.append(info[0])
    assert not failed,failed
    lock(rows)
if __name__=='__main__':main()
