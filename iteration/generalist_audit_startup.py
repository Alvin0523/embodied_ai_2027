"""First-approach frame, previous-command and flow output diagnostics. Never execute a model."""
import json,numpy as np,torch,sys
from generalist_audit import BASE,D,read,write
from generalist_audit_draws import CACHE,unpack

def compact(v):
    return np.asarray(v,dtype=np.float64).round(5).tolist()
def q(v):return compact(np.quantile(v,[.1,.5,.9],axis=0))
def mm(x):return np.linalg.norm(x.reshape(-1,2,3),axis=2)*1000
def summarize(x,y):
    m=mm(y[:,:6]-x[:,:6])
    speed=np.linalg.norm(y[:,18:20],axis=1)
    diff=np.linalg.norm(y[:,18:20]-x[:,95:97],axis=1)
    return dict(n=len(y),measured_xyz=q(x[:,:6]),base_command=q(y[:,18:21]),
         command_xyz=q(y[:,:6]),wrist_lag=q(m),speed=q(speed),delta_v=q(diff),
         repeat_fraction=round(float((diff<.01).mean()),5),stopped_fraction=round(float((speed<.01).mean()),5))

def train():
    p=D/'startup-train.json'
    if p.exists() and 'zero_q' in read(p):return read(p)
    chunks=[]
    for r in read(CACHE/'manifest.json'):
        if r['split']!='train':continue
        d=unpack(CACHE/f"{int(r['episode']):03}.pt")
        ix=d['ix']<=160
        chunks.append([d['ix'][ix],d['context'][ix,:98],d['target'][ix]])
    t,x,y=[torch.cat(v).numpy() for v in zip(*chunks)]
    assert len(t)==11230 and (t==0).sum()==802
    out={}
    for name,k in [('reset',t==0),('early',(t>0)&(t<=48)),('late',t>48)]:
        out[name]=summarize(x[k],y[k,0])
    out['reset_chunk16_mean_speed']=q(np.linalg.norm(y[t==0,:,18:20],axis=-1).mean(1))
    out['reset_chunk16_wrist_z']=q(y[t==0,:,2].mean(1))
    out['reset_command_x_bin_count']=np.histogram(y[t==0,0,18],bins=[-10,-.05,.05,10])[0].tolist()
    out['reset_command_y_bin_count']=np.histogram(y[t==0,0,19],bins=[-10,-.05,.05,10])[0].tolist()
    zero=~np.any(x[:,18:95]!=0,axis=1)
    for name,k in [('zero_q',(t==0)&zero),('nonzero_q',(t==0)&~zero)]:
        data=summarize(x[k],y[k,0])
        data['reset_chunk16_speed']=q(np.linalg.norm(y[k,:,18:20],axis=-1).mean(1))
        ix=np.flatnonzero(k)
        if (t[ix+1]==12).all():
            data['tick12']=summarize(x[ix+1],y[ix+1,0])
        out[name]=data
    write('startup-train.json',out)
    return out

def live(tag):
    jid=(BASE/tag/'job.id').read_text().strip()
    archive=read(D/f'{tag}-{jid}.json')
    stats=unpack(CACHE/'stats.pt')
    out={}
    for row in archive['rows']:
        assert row['source_reviewed']
        flow=np.load(BASE/tag/jid/str(row['index'])/'flow.npz')
        y=flow['code']
        x=flow['context'][:,:98]
        v=y[:,:,18:21]
        code=(y-stats['mu'].numpy())/stats['sd'].numpy()
        idx=np.arange(0,40,3)
        out[str(row['index'])]=dict(scene=row['scene'],name=row['variant'],base0=compact(v[0,0]),
          cmd0=compact(y[0,0,:6]),measured0=compact(x[0,:6]),lag0_mm=compact(mm(y[0,0,:6]-x[0,:6])[0]),
          standardized_abs0=compact(np.mean(abs(code[0,0,:23]))),
          standardized_xyz0=compact(code[0,0,:6]),mean_start_speed=compact(np.linalg.norm(v[0,:,:2],axis=1).mean()),
          early=summarize(x[idx[1:5]],y[idx[1:5],0]),late=summarize(x[idx[5:]],y[idx[5:],0]))
        r=out[str(row['index'])]
        print(jid,row['index'],r['base0'],r['lag0_mm'],r['standardized_abs0'],r['mean_start_speed'])
    write(f'startup-{jid}.json',out)

if __name__=='__main__':
    torch.set_num_threads(1)
    t=train()
    print(t['reset'],t['reset_chunk16_mean_speed'],t['reset_command_x_bin_count'],t['reset_command_y_bin_count'])
    for tag in sys.argv[1:]:live(tag)

