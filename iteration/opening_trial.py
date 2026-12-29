"""Lid-only tests. No pickup controller, scripted poses, scorer data or phase labels in control."""
from front_eval import FrontPolicy,torch,decode,wheels,projection,odom,state
from inside_fit import Inside
from inside_data import features
from phase_open_fit import P
from phase_prompt_test import OPEN,CAMS,joint_features
from geometry import fk
import json
class OpeningTrial(FrontPolicy):
    average_transition=False
    alignment=None
    def enable(self,mode):
        assert mode in ('short','opening')
        super().enable('coordinated')
        self.mode_name=mode
        self.spec=torch.load(P/(mode+'.pt'),map_location='cpu',weights_only=True)
        self.opener=Inside()
        self.opener.load_state_dict(self.spec['net']);self.opener.eval()
        self.transition=[];self.veto_count=0
        self.default_text=joint_features.task
        assert OPEN==json.loads((P/'instruction.json').read_text())['opening']
    @torch.inference_mode()
    def predict(self,obs):
        if self.front_mode is None:return super().predict(obs)
        raw=torch.tensor(obs['joint_pos']).float()[None]
        w=fk(raw)
        imgs={c:obs[c][None] for c in CAMS}
        # Keep approach input identical across arms. Only the lid specialist sees a short prompt.
        original=None
        if self.transfer is None or self.mode_name=='opening':
            original=self.m.build(imgs,raw)
        lid=original
        if self.mode_name=='short':
            try:
                joint_features.task=OPEN
                lid=self.m.build(imgs,raw)
            finally:joint_features.task=self.default_text
        a=torch.cat(self.cmd) if self.cmd else torch.zeros(0,20)
        pose=w[:,0]
        v=features(lid['vl'],lid['image'],self.proj).cpu()
        arm=torch.cat([pose[:,:,:3,3].flatten(1),pose[:,:,:2,:3].flatten(1)],1)
        body=state(odom(a),torch.tensor([len(a)]))
        d=self.spec
        x=torch.cat([v,arm,body],1)
        p,g,c=self.opener(((x-d['mx'])/d['sx']).clamp(-5,5))
        self.transition.append(float(c[0,0].sigmoid()))
        recent=self.transition[-3:]
        readiness=sum(recent)/len(recent) if self.average_transition else min(recent)
        if self.transfer is None:
            signal=len(recent)==3 and readiness>.6
            if self.alignment is not None:
                signal=self.alignment.ready(obs[CAMS[0]],signal)
            if signal:self.transfer=len(a)
        if self.transfer is None:
            from front_data import visual
            vis=visual(original['vl'],original['image'],self.proj).cpu()
            m=self.z
            if 'correction' in m:
                from calibrated_base import calibrated,base
                body=state(calibrated(base(a),m['correction']),torch.tensor([len(a)]))
            y,_,_=self.net(((torch.cat([vis,arm[:,:6],body],1)-m['mx'])/m['sx']).clamp(-5,5))
            y=y[0]*m['sy']+m['my']
            vel=y[:,18:21].clamp(-2,2)
            grip=torch.where(y[:,21:23]<0,-1.,1.)
        else:
            y=p[0]*d['sy']+d['my']
            vel=torch.where(g[0,:,2:]>0,0.,y[:,18:21]).clamp(-2,2)
            grip=torch.where(g[0,:,:2]>0,-1.,1.)
        # The right gripper may support the lid. This test never enables object pickup.
        self.veto_count+=int(grip[0,1]<0)*4
        grip[:,1]=1.
        out=decode(torch.cat([y[:,:18],grip,wheels(vel)],1),None,'absolute6').repeat_interleave(4,0)
        assert out.shape==(16,20) and torch.isfinite(out).all() and (out[:,15]>0).all()
        self.cmd.append(out[:4].clone());self.probs.append(self.transition[-1])
        self.trace.append((out[:4].numpy(),None,pose[0,:,:3,3].numpy()))
        return out.numpy()
