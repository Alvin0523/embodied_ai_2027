from live_model import *
def extract_new(ids):
    from expand import extract
    roots={i:Path(json.loads((ROOT/f'validated/{i:03}.json').read_text())['path']) for i in ids}
    extract(ROOT/'features',episodes=ids,roots=roots,sampler=windows)
    for i in ids:
        d=pack(i)
        assert torch.isfinite(d['tokens']).all()
class Coordinated:
    def __init__(self,weights):
        from eval_galbot import load,task,ck
        assert ck==CK
        self.task=task
        self.model=Flow().cuda().eval()
        self.model.load_state_dict(torchload(weights))
        self.policy,self.pre,_=load('cuda')
        self.policy.config.use_bf16=False
        self.net=self.policy._groot_model
        self.net.action_head.action_decoder.layer1.register_forward_pre_hook(self.capture)
        self.zero=torch.zeros(1,16,132,device='cuda')
    def capture(self,_,args):
        self.tokens=args[0][:,-16:].detach()
    @torch.inference_mode()
    def predict(self,obs):
        from decoder_data import forward
        raw=torch.as_tensor(obs['joint_pos'],dtype=torch.float32).reshape(1,77)
        batch={'task':[self.task],'observation.state':raw.clone()}
        for cam in ('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb'):
            batch['observation.images.'+cam]=torch.tensor(obs[cam]).permute(2,0,1)[None]/255.
        bi,ai=self.net.prepare_input(self.policy._filter_groot_inputs(self.pre(batch),include_action=False))
        assert ai.embodiment_id.item()==10
        bo=self.net.backbone(bi)
        h=self.net.action_head
        features=h._encode_features(bo,ai)
        d=dict(emb=ai.embodiment_id,vl=features.backbone_features,sf=features.state_features,att=bo.backbone_attention_mask,image=bo.image_mask)
        self.tokens=None
        forward(h,d,self.zero,1)
        out=self.model.infer(self.tokens,fk(raw).cuda()).cpu()[0]
        assert torch.isfinite(out).all() and out.shape==(16,20)
        assert (out[:,[3,4,5,6,10,11,12,13]].reshape(-1,4).norm(dim=-1)>.99).all()
        self.trace.append(out[:4].numpy())
        return out.numpy()
def evaluate(dest,cfg):
    from benchmark import run
    source=ROOT/'jobs'/cfg.get('source',dest.name)
    model=Coordinated(source/'model.pt')
    results=[]
    if cfg.get('resume_from'):
        results=json.loads((ROOT/'jobs'/cfg['resume_from']/'recovered.json').read_text())
        atomic(dest/'progress.json',results)
    for j in range(len(results),cfg['trials']):
        if (ROOT/'STOP').exists():return
        model.trace=[]
        name='full' if cfg['kind']=='full' else f'trial-{j}'
        ticks=45000 if name=='full' else cfg['ticks']
        path=dest/name
        result=run(model,path,4,ticks,rate=50)
        a=np.concatenate(model.trace)[:result['steps']]
        np.save(path/'commands.npy',a)
        close=a[:,15]<0
        edges=np.flatnonzero(np.diff(np.r_[False,close,False])).reshape(-1,2)
        sustained=any(int(e-s)>=30 for s,e in edges if s<1500)
        v=base(torch.tensor(a)).numpy()
        motion=float((np.linalg.norm(v[350:550,:2],axis=1)>.02).mean()) if len(v)>350 else None
        results.append(dict(**result,close=sustained,motion=motion))
        atomic(dest/'progress.json',results)
    atomic(dest/'done.json',dict(results=results,source=source.name))
if __name__=='__main__':
    dest=Path(sys.argv[1])
    cfg=json.loads((dest/'config.json').read_text())
    torch.set_num_threads(5)
    assert os.environ['ECM_CHECKPOINT']==CK
    print('Worker',dest,cfg['kind'],time.ctime())
    if cfg['kind']=='extract':
        extract_new(cfg['ids'])
        atomic(dest/'done.json',dict(ids=cfg['ids']))
    else:
        if cfg.get('resume_from'):
            import shutil
            for filename in ['model.pt','fit.json']:
                shutil.copyfile(ROOT/'jobs'/cfg['resume_from']/filename,dest/filename)
        elif cfg['kind']=='fit':train(dest,cfg)
        evaluate(dest,cfg)
