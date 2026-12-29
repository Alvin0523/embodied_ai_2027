"""Use live cameras and joints for the entire approach and opening. No recorded actions are looked up."""
from landing_model import Landing,point_features,L,cfg,torch
from landing_points import labels
from landing_frames import CAMS,small,np,cv2
from front_data import visual,odom,state
from geometry import decode,fk
from live_model import wheels

def pixels(rgb):
    a=np.stack([small(x) for x in rgb])
    im=torch.from_numpy(np.stack([cv2.resize(x,(80,60),interpolation=cv2.INTER_AREA) for x in a]))[None]
    q=torch.tensor([labels(a)],dtype=torch.float32)
    for c,h in [(1,6),(2,10)]:
        if q[0,h+3]:
            u=int(q[0,h]*160);v=int(q[0,h+1]*120)
            if np.median(a[c,max(0,v-7):v-2,u-5:u+6])<185 or np.median(a[c,v+3:v+8,u-5:u+6])<185:q[0,h:h+4]=0
    return im,q
class Spatial:
    def __init__(self,index,left=False,motion=False):
        from landing_left import LeftFirst
        name="land-left" if left else "land-fusion"
        if motion:
            import open_motion
            name='land-motion'
            self.history=open_motion.History()
        self.variants=[];self.log=[]
        cv2.setNumThreads(1)
        for k in [2*index,2*index+1]:
            z=torch.load(L/'models'/f'{name}-{k}.pt',map_location='cpu',weights_only=True)
            if motion:
                assert z['info']['config']==open_motion.config(k)
                net=open_motion.make_net(Landing)
            else:
                assert z['info']['config']==cfg(k,left)
                net=(LeftFirst if left else Landing)(cfg(k,left)['inject'])
            net.load_state_dict(z['net'])
            self.variants.append((net.cuda().eval(),z))
        self.info=[z['info'] for _,z in self.variants]

    def step(self,m,obs):
        raw=torch.tensor(obs['joint_pos']).float()[None]
        wrists=fk(raw)[:,0]
        pose=wrists[:,:,:3,3]
        arm=pose.flatten(1)
        rgb=[obs[c] for c in CAMS]
        vl=m.m.build({c:obs[c][None] for c in CAMS},raw)
        vision=visual(vl['vl'],vl['image'],m.proj).cpu()
        a=torch.cat(m.cmd) if m.cmd else torch.empty(0,20)
        body=state(odom(a),torch.tensor([len(a)]))
        x=torch.cat([vision,arm,body],1)
        im,q=pixels(rgb)
        p=point_features(q)[0]
        if hasattr(self,'history'):x=self.history.update(x,p,a)
        p=p.cuda()
        im=im.cuda().float()/127.5-1
        ys=[];flags=[];phase=[];pts=[]
        for net,z in self.variants:
            u=((x-z['mx'])/z['sx']).clamp(-5,5)
            if hasattr(self,'history'):
                from open_motion import mask
                u=mask(u,z['info']['config']['feedback'])
            out,goal,marks=net(im,u.cuda(),p)
            y=out[0,:,:21].cpu()*z['sy']+z['my']
            if z['info']['config']['relative']:y[:,:6]+=arm
            ys.append(y);flags.append(out[0,:,21:].cpu());phase.append(goal[0,9].sigmoid().item());pts.append(marks[0].cpu())
        y=torch.stack(ys).mean(0)
        if hasattr(self,'tip') and not m.authorized:
            assert not hasattr(self,'corrector')
            y=self.tip(wrists,body,y,float(np.mean(phase)),len(a))
        if hasattr(self,'corrector') and len(a)>=84 and not m.authorized:
            y=self.corrector(x,a,y)
        flag=torch.stack(flags).mean(0)
        vel=torch.where(flag[:,2:]>0,0.,y[:,18:21]).clamp(-2,2)
        grip=torch.where(flag[:,:2]>0,-1.,1.)
        grip[:,1]=1.
        out=decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0)
        assert out.shape==(16,20) and torch.isfinite(out).all() and (out[:,15]>0).all()
        # Here "transfer" records detected onset of opening. The same network acts on both sides.
        m.transition.append(float(np.mean(phase)))
        if m.transfer is None and len(m.transition)>=3 and np.mean(m.transition[-3:])>.60:m.transfer=len(a)
        m.cmd.append(out[:4].clone());m.probs.append(m.transition[-1])
        m.trace.append((out[:4].numpy(),None,pose[0].numpy()))
        self.log.append(torch.cat([q[0],torch.stack(pts).mean(0)]).numpy())
        return out.numpy()
