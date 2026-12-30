"""Independent offline sensitivity experiment. No checker state or autonomous policy is used."""
from dense_restore import root,folder,factory,load_eval_config,torch,np,snapshot,diff,json,os
def run():
    cfg=load_eval_config(str(root/'chamber_server.local.json'));cfg.seed=6361
    source=root/'out/finish/dense/test-88537-0'
    raw=json.loads((source/'results.json').read_text())
    assert len(raw)==6 and all(v['after']['rigid_object/Chamber002/root_pose/pos_mm']<1 for v in raw if v['tick'] in (800,948))
    path=next((root/'out/approach-study/confirm/guardedC29').glob('6-*/trace.npz'))
    with np.load(path) as z:a=z['cmd'].copy().astype('f')
    for s in (slice(3,7),slice(10,14)):
        a[:,s]=a[:,s]/np.linalg.norm(a[:,s].astype('d'),axis=1,keepdims=True)
    a=torch.from_numpy(a)
    env=factory.make_env(cfg,factory.app_launcher_args)
    env.reset()
    rows=[]
    try:
        for t,dx,dy in [(948,0,0),(948,-5,0),(948,0,5),(948,0,0),(948,5,0),(948,0,-5),(948,0,0),(800,0,0),(800,0,0)]:
            state=torch.load(source/f'state-{t}.pt',map_location='cpu',weights_only=True)
            env.reset_to(state,env_ids=None,is_relative=True)
            actual=snapshot(env)
            err=diff(state,actual)
            assert max(v for k,v in err.items() if k.endswith('pos_mm'))<.1
            def pos(s,name):return s['rigid_object'][name]['root_pose'][0,:3].detach().cpu().numpy().copy()
            start=pos(actual,'Chamber002');other=pos(actual,'Chamber002_01')
            heights=[]
            for i in range(t,1040):
                cmd=a[i:i+1].clone()
                cmd[0,7:9]+=torch.tensor([dx,dy])*min((i-t+1)/8,1)/1000
                _,_,term,trunc,_=env.step(cmd)
                assert not term.any() and not trunc.any()
                if i%4==3:
                    q=snapshot(env)
                    heights.append(float((pos(q,'Chamber002')-start)[2]*1000))
            row=dict(tick=t,dx_mm=dx,dy_mm=dy,initial_mm=max(v for k,v in err.items() if k.endswith('pos_mm')),
                     peak_mm=max(heights),end_mm=heights[-1],raised_6=bool(min(heights[-6:])>80),
                     outside_motion_mm=float(np.linalg.norm(pos(q,'Chamber002_01')-other)*1000))
            rows.append(row)
            tmp=folder/'branch.tmp';tmp.write_text(json.dumps(rows,indent=2));tmp.replace(folder/'branch.json')
            print('branch',row,flush=True)
    finally:
        env.close()
        factory.simulation_app.close()
if __name__=='__main__':run()
