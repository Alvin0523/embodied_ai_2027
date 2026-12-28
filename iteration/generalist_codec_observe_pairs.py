"""Evaluate paired bar geometry and two-view error complementarities. All combinations are diagnostic only."""
from generalist_codec_observe import *
def main():
    torch.set_num_threads(1)
    a=load(ROOT/'meta.pt');pred=load(ROOT/'oof.pt');frames=load(ROOT/'frames.pt')
    g=a['bar'].double()
    axis=g[:,1]-g[:,0]
    axis=axis/axis.norm(dim=-1,keepdim=True)
    v=torch.tensor([0.,0.,1.],dtype=torch.double).expand_as(axis)
    orth=torch.linalg.cross(v,axis);orth=orth/orth.norm(dim=-1,keepdim=True)
    up=torch.linalg.cross(axis,orth)
    geom=torch.stack((axis,orth,up),1)
    role=a['role'];ix=torch.arange(len(role))
    near=(a['lag']>=-32)&(a['lag']<=0)
    diff={};projection=[]
    for tr,te in folds(a,20261229):
        # Only training-fold separations may be used for rigid pair fitting. No
        # held-out camera pose, body heading, label, role, or timing is used.
        separation=(g[tr,1]-g[tr,0]).norm(dim=-1).median()
        base=pred['head4'][te,6:].reshape(-1,2,3)
        b=base[:,1]-base[:,0]
        perp=b/b.norm(dim=-1,keepdim=True)
        fixed=base.mean(1,keepdim=True)+.5*separation*torch.stack((-perp,perp),1)
        if 'paired_head' not in diff:diff['paired_head']=torch.zeros_like(g)
        diff['paired_head'][te]=g[te]-fixed
        projection.append((separation.item(),(b.norm(dim=-1)-separation).abs().median().item()))
    raw=frames['head4_0.1']['root']
    own=frames['own4_0.1']['direct']
    fk=combine(a,pred['fk+head4'])['direct']
    diff.update(head=raw,own=own,head_direct_fk=fk,half=(raw+own)*.5,
        head75=(.75*raw+.25*own),head_prior=(raw+fk)*.5)
    scores={}
    for k,errs in diff.items():
        chosen=errs[ix,role]
        e=(geom@chosen[...,None])[...,0][near].abs().numpy()*1000
        norms=np.linalg.norm(e,axis=1)
        scores[k]=dict(n=len(e),p50_90=np.percentile(norms,[50,90]),axial_inward_up=np.percentile(e,[50,90],axis=0),
              within10mm_vertical=np.mean(e[:,2]<10),within20mm_inward=np.mean(e[:,1]<20),
              both=np.mean((e[:,2]<10)&(e[:,1]<20)),both_whole=np.median(errs[near].norm(dim=-1).numpy()*1000))
        print(k,'P50',np.round(scores[k]['p50_90'],2),'median',np.round(scores[k]['axial_inward_up'][0],2),'both',round(scores[k]['both'],3),flush=True)
    emit(ROOT/'pairs.json',dict(score=scores,separation=projection,
        note='Evaluation axes from true handle-to-handle vector, perpendicular in base XY, and remaining vertical direction. Active role only for diagnostics. Physical separation for pair projection estimated on training fold only. Thresholds describe error scale and imply no task credits.'))
if __name__=='__main__':main()
