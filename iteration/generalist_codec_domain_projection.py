"""Offline calibration of static reset geometry against unmodified recorded images."""
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_codec_domain_scene import ROOT,quant,template,rgb,sponge
from tray_geometry import camera,pixels
from pxr import Usd,UsdGeom
def demo(ep):
    with ZipFile(Path('out/joint-pilot/frames')/f'{ep:03}.npz') as z,z.open('first_person_camera_rgb.npy') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert shape[1:]==(480,640,3) and not fortran and dtype==np.dtype('uint8')
        return np.frombuffer(f.read(480*640*3),dtype=dtype).reshape(480,640,3)
def proj(base,xyz):
    rot=Rotation.from_euler('z',np.deg2rad(base[2])).as_matrix()
    body=(np.asarray(xyz)-[base[0],base[1],0.])@rot
    return pixels(camera(np.zeros(77)),body)
def run():
    records=json.loads((ROOT/'domain.json').read_text())['records']
    meta=json.loads((ROOT/'domain-scene.json').read_text())['per_seed']
    authored=meta['6361']['initial_world_xyz']
    scene='ecm2027_sim_track/robofinals/data/assets/Scene/scene04_1.usd'
    stage=Usd.Stage.Open(scene)
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
    def bounds(n):
        box=bbox.ComputeWorldBound(stage.GetPrimAtPath('/World/'+n)).ComputeAlignedRange()
        return np.array([box.GetMin(),box.GetMax()])
    shell=bounds('Chamber001_01/Chamber001')
    lid=bounds('Chamber001_01/Chamber001_Lid001')
    floor=bounds('FlatGrid/Environment/Geometry')
    # Use the nominal .4,-.85,90° reset as a reference projection for the demonstrations only.
    # No measured 3D root for those 131+4 episodes is present in the converted files.
    corners=np.array([[shell[1,0],float(y),float(z)] for y in (lid[0,1],lid[1,1]) for z in (shell[1,2],shell[0,2])])
    result=dict(scene=scene,floor=floor,shell=shell,lid=lid,corners=corners,groups={})
    for group in ['train','dev','6361','5523']:
        rows=[r for r in records if r['group']==group]
        is_demo=group in ('train','dev')
        base=[.4,-.85,90.] if is_demo else meta[group]['measured_base_xy_yaw_deg']['median']
        xyz=authored if is_demo else meta[group]['initial_world_xyz']
        marks={k:proj(base,v) for k,v in xyz.items() if not (is_demo and k.startswith('sponge'))}
        im=[demo(r['key']) if is_demo else rgb(Path(r['key'])) for r in rows]
        ref=demo(67) if is_demo else im[0]
        anchors=proj(base,corners)
        has={}
        for name,point in [('rear',anchors[2]),('near',anchors[0]),('near_low',anchors[1]),('replacement',marks['Chamber002_01']),('empty_box',marks['Box291'])]:
            x,y=np.round(point).astype(int)
            if x<0 or y>467:continue
            rect=(max(x-30,12),max(12,min(407,y-30)),60,60)
            vals=np.array([template(ref,img,*rect) for img in im])
            has[name]=dict(rect=rect,stats=quant(vals),identical=int(np.all(vals[:,:2]==0,axis=1).sum()),
                           within1px=int(np.all(np.abs(vals[:,:2])<=1,axis=1).sum()))
            print(group,name,'ref',point.round(1),'0pix',has[name]['identical'],'within1px',has[name]['within1px'],'/',len(vals),'corrP05/50',np.percentile(vals[:,2],[5,50]).round(2))
        data=dict(reference_base_xy_yaw_deg=base,anchors=anchors,projections=marks,matches=has)
        if not is_demo:
            centroids=np.stack([sponge(img)[:2] for img in im])
            residual=centroids-marks['sponge_reset_pre_settle']
            data['sponge_prediction_residual_px']=quant(np.linalg.norm(residual,axis=1))
            print(group,'sponge projected',marks['sponge_reset_pre_settle'],'median residual',data['sponge_prediction_residual_px']['median'])
        result['groups'][group]=data
    result['note']='Public sensor diagnostics only. Static 3D authored coordinates projected at the measured live base and the official nominal demonstration anchor. For training and dev the anchor is a projection hypothesis. Visual repeatability compares templates near the projections to episode 67. Match displacements for each live group are within-seed relative to its first member. Compressed frames, no resampling or image alterations.'
    (ROOT/'domain-projection.json').write_text(json.dumps(result,default=lambda a:np.asarray(a).tolist(),indent=2)+'\n')
if __name__=='__main__':run()
