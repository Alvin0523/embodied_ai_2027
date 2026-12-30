"""Cached input parity and decision logic tests on the local GalBot dataset."""
import unittest
from landing_model import torch,L,cfg,Landing,point_features
from landing_left import LeftFirst
from landing_frames import frames,CAMS,Path,np
from landing_policy import pixels
from landing_follow import checked,compare
from front_data import visual,projection
from geometry import fk
class CheckLanding(unittest.TestCase):
    def test_inputs(self):
        d=torch.load(L/'combined.pt',weights_only=True)
        self.assertFalse(torch.isin(d['episode'][d['dev']],d['episode'][~d['dev']]).any())
        self.assertTrue((d['target'][:,:,22]>0).all())
        for eid in [int(d['episode'][d['dev']][0]),1]:
            loc=torch.where(d['episode']==eid)[0]
            p=Path('out/joint-pilot/frames')/f'{eid:03}.npz'
            f=torch.load(Path('out/joint-pilot/features')/f'{eid:03}.pt',map_location='cpu',weights_only=True,mmap=True)
            idx=np.searchsorted(f['ix'].numpy(),d['ix'][loc].numpy())
            n=int(idx[-1])+1
            x={c:frames(p,c,n) for c in CAMS}
            for j,i in zip(loc,idx):
                im,pixels_q=pixels([x[c][i] for c in CAMS])
                torch.testing.assert_close(im[0],d['images'][j])
                torch.testing.assert_close(pixels_q[0],d['points'][j],atol=1e-6,rtol=1e-5)
            v=visual(f['vl'][idx],f['image'][idx],projection())
            torch.testing.assert_close(v,d['vis'][loc],atol=.0001,rtol=.0001)
            torch.testing.assert_close(fk(f['raw'][idx])[:,0,:,:3,3].flatten(1),d['arm'][loc])
    def test_models(self):
        d=torch.load(L/'combined.pt',weights_only=True,mmap=True)
        i=torch.where(d['dev'])[0][:4]
        p=point_features(d['points'][i])[0]; im=d['images'][i].float()/127.5-1
        x=torch.cat([d[k][i] for k in ('vis','arm','body')],1)
        for left in [True,False]:
            for k in range(8):
                base='land-left' if left else 'land-fusion'
                z=torch.load(L/'models'/f'{base}-{k}.pt',map_location='cpu',weights_only=True)
                self.assertEqual(cfg(k,left),z['info']['config'])
                m=(LeftFirst if left else Landing)(cfg(k,left)['inject']).eval()
                m.load_state_dict(z['net'])
                u=((x-z['mx'])/z['sx']).clamp(-5,5)
                with torch.no_grad():
                    a,b,c=m(im,u,p)
                    self.assertEqual(tuple(a.shape),(len(x),4,24))
                    self.assertTrue(all(torch.isfinite(t).all() for t in [a,b,c]))
                    if left:torch.testing.assert_close(m(im,u,p,torch.ones(4,1))[0],a)
                    if not cfg(k,left)['inject']:torch.testing.assert_close(m(im,u,p,torch.ones(4,1))[0] if left else m(im,u,torch.zeros_like(p))[0],a)
    def test_evaluation(self):
        rows=checked('guardedL01')+checked('guardedL02')
        ranked,scores=compare(rows)
        self.assertEqual(len(ranked),4)
        self.assertEqual(scores['fusion0'][0],1)
        self.assertEqual(scores['fusion2'][0],0)
        self.assertEqual(sum(t[-2] for t in scores.values()),8)
        with self.assertRaises(AssertionError):compare(rows[:-1])
if __name__=='__main__':unittest.main()
