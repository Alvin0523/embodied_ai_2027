"""Offline-only audit of local reset repeatability. Never import in a policy or a simulator process."""
from pathlib import Path
import ast, re, json, itertools
import numpy as np
import av, cv2
from scipy.spatial.transform import Rotation
ROOT=Path('out/recheck/generalist-codec')
cv2.setNumThreads(1)
NAMES=['Chamber001_01','Chamber002','Chamber002_01','Box291','Box291_01','Table291','spongebody','ground']
def authored(log,key):
    start=log.index(key+'=')
    m=re.search(r'init_state=.*?pos=(\([^)]*\)), rot=(\([^)]*\))',log[start:start+3600])
    return np.array(ast.literal_eval(m.group(1))+ast.literal_eval(m.group(2)))
def rng_audit(seed):
    # Only offline source verification of the first official reset. Do not use as actor input.
    rng=np.random.default_rng(seed)
    def draw():
        pos=np.array([.37,-.5,.85])+rng.uniform(-.05,.05,size=3)
        rot=Rotation.from_euler('z',rng.uniform(0,2*np.pi))*Rotation.from_quat([1.,0.,0.,0.])
        return np.r_[pos,rot.as_quat()]
    spawn=draw()
    sponge_reset=draw()
    root=np.array([.4,-.85,90.])+rng.uniform([-.1,-.1,-10],[.1,.1,10])
    return spawn,sponge_reset,root
def rgb(path):
    with av.open(str(next((path/'run'/'episodes').rglob('first_person_camera_rgb.mp4')))) as f:
        f.streams.video[0].thread_count=1
        im=next(f.decode(video=0))
        assert im.pts==0
        return im.to_ndarray(format='rgb24')
def sponge(im):
    # Locate the turquoise blob independent of luminance and compression.
    r,g,b=im[344:425,256:350].astype(int).transpose(2,0,1)
    mask=(g>175)&(g-r>16)&(b-r>11)&(g>=b-4)&(r>130)
    n,l,s,c=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    i=1+s[1:,-1].argmax()
    assert s[i,-1]>230
    return np.r_[c[i]+[256,344], s[i,-1]]
def template(ref,img,x,y,w,h):
    # Integer displacement around visible geometry in the raw recording.
    small=ref[y:y+h,x:x+w]
    wide=img[y-12:y+h+12,x-12:x+w+12]
    score=cv2.matchTemplate(wide,small,cv2.TM_CCOEFF_NORMED)
    yy,xx=np.unravel_index(score.argmax(),score.shape)
    return np.r_[xx-12,yy-12,score[yy,xx]]
def quant(v):
    return {'min':np.min(v,axis=0),'median':np.median(v,axis=0),'max':np.max(v,axis=0),'sd':np.std(v,axis=0)}
def keypoints(images,rect):
    return quant(np.stack([template(a,b,*rect) for a,b in itertools.combinations(images,2)]))
def camera_delta(images,bright):
    regions={'sky':(90,10,420,70),'floor':(502,145,115,41),'chamber_detail':(22,249,108,91),'box_part':(211,290,66,70),'sponge':(265,348,66,68),'table':(270,250,94,34)}
    out={}
    for k,(x,y,w,h) in regions.items():
        frames=[f[y:y+h,x:x+w].astype('f') for f in images]
        pairs=[(bright[i]==bright[j],float(np.abs(frames[i]-frames[j]).mean())) for i,j in itertools.combinations(range(len(images)),2)]
        out[k]={tag:quant([v for match,v in pairs if match==condition]) for tag,condition in [('same',True),('diff',False)]}
    return out
def run():
    src=json.loads((ROOT/'domain.json').read_text())
    pose=json.loads((ROOT/'domain-geometry.json').read_text())['groups']
    output={'note':'First reset, official local example scene, CPU PhysX, single environment. Authoring values from logged configuration before physics, not measured resting poses. Sponge pre-settle reset derived from official seeded draw order, independently compared with the configured earlier spawn draw, measured robot base and visual centroid repeatability. No policy observations, control signals or simulator settings changed.','per_seed':{}}
    for seed in ['6361','5523']:
        rows=[r for r in src['records'] if r['group']==seed]
        assert [r['key'] for r in rows]==pose[seed]['ids']
        logs=[];images=[];bright=[]
        for row in rows:
            path=Path(row['key'])
            logs.append((path/'run'/'server.log').read_text())
            cfg=json.loads((path/'run'/'local-scene.json').read_text())
            assert cfg['seed']==int(seed) and cfg['device']=='cpu' and cfg['num_envs']==1 and cfg['physics_backend']=='physx'
            images.append(rgb(path))
            bright.append(row['bright'])
        observed=np.asarray(pose[seed]['pose'])
        spawn,reset,root=rng_audit(int(seed))
        assert np.max(np.abs(root-observed),axis=0)[0:2].max()<1e-6
        assert np.max(np.abs(root-observed),axis=0)[2]<1e-4
        fixtures={}
        for key in NAMES:
            poses=np.stack([authored(log,key) for log in logs])
            assert (poses==poses[0]).all(),key
            fixtures[key]=poses[0]
        assert np.max(abs(spawn-fixtures['spongebody']))<1.e-7
        locations={k:v[:3] for k,v in fixtures.items() if k not in ('spongebody','ground')}
        locations['sponge_reset_pre_settle']=reset[:3]
        rot=Rotation.from_euler('z',np.deg2rad(observed[0,2])).as_matrix()[:2,:2]
        body={k:(v[:2]-observed[0,:2])@rot for k,v in locations.items()}
        groups={'left_detail':(20,235,130,100),'chamber_detail':(17,278,130,78),'left_edge':(16,330,155,80) if seed=='6361' else (16,354,155,100),'replacement_tray':(215,280,63,80),'right_robot':(387,291,42,57)}
        corr={name:keypoints(images,v) for name,v in groups.items()}
        cen=np.stack([sponge(f) for f in images])
        delta=camera_delta(images,bright)
        output['per_seed'][seed]=dict(count=len(rows),raw_configured_fixture_xyz_xyzw=fixtures,
          measured_base_xy_yaw_deg=quant(observed),expected_seeded_root_xy_yaw_deg=root,initial_world_xyz=locations,body_xy=body,
          estimated_sponge_centroid_px_area=quant(cen),template_dx_dy_corr=corr,head_mae=delta,bright=sum(bright))
        print(seed,'centroid',quant(cen),'body',body)
        for key,z in corr.items():print(seed,key,z['min'],z['max'])
        print('delta',[ (k,round(v['same']['median'],2),round(v['diff']['median'],2)) for k,v in delta.items()])
    for k in NAMES:
        if k!='spongebody':
            a,b=[v['raw_configured_fixture_xyz_xyzw'][k] for v in output['per_seed'].values()]
            assert np.array_equal(a,b)
    (ROOT/'domain-scene.json').write_text(json.dumps(output,default=lambda x:np.asarray(x).tolist(),indent=2)+'\n')
if __name__=='__main__':run()
