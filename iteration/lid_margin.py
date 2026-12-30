"""Offline check of the additional terminal-motion guard. Never consulted by the policy."""
from grip_validation import done,folder,np
import collections
def main():
    from confirm_watch import S
    for max_delta in [.08,.065,.060,.055]:
        total=0;accepted=[];early=[];retained=[]
        for n in [*range(4,21),26]:
            for k,r in done('guardedC%02d'%n).items():
                total+=1
                if r['transfer'] is None:continue
                p=folder(r);g=np.load(p/'guard.npy');h=np.load(p/'lid-motion.npy')
                if r.get('extra_lid'):extra=np.load(p/'additional.npy')
                normal=extra[:,0] if r.get('extra_lid') else g[:len(h),1]
                w=np.lib.stride_tricks.sliding_window_view(normal,36)
                ok=(w.min(1)>.69)&(w.mean(1)>.76)&(h[35:,1]>=10)
                if r.get('extra_lid'):
                    z=np.lib.stride_tricks.sliding_window_view(extra[:,:2].max(1),36)
                    ok|=(z.min(1)>.74)&(z.mean(1)>.81)&(h[35:,1]>=16)
                end=np.lib.stride_tricks.sliding_window_view(h[:,0],4)[32:].max(1)
                idx=np.flatnonzero(ok&(end<max_delta)&(h[35:,2]==0)&(np.arange(35,len(h))*4>=r['transfer']))
                if len(idx):
                    t=(int(idx[0])+35)*4
                    accepted.append((n,k,t))
                    if t/50<r['scores'].get('1b_lid_stable_open',1e6):early.append((n,k,t))
                    if r.get('carry_tick'):retained.append((n,k,t))
        print(max_delta,total,len(accepted),'early',early,'carry',retained,'C26',[(k,t) for n,k,t in accepted if n==26],flush=True)
if __name__=='__main__':main()
