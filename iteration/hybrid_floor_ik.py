"""Kinematic desk check only. No physics, no replay or scene labels."""
from hybrid_floor_compare import *
from tray_geometry import transform
from scipy.optimize import least_squares

LO,HI=np.radians([[-172.13,-92.13,-167.13,-107.13,-167.13,-42.13,-88.13],
                  [172.13,92.13,167.13,147.13,167.13,47.13,88.13]])
IDX=np.array([j for j,*_ in arms[1][-7:]])
LO+=.010;HI-=.010
OFF=np.array(default)[IDX]


class Probe:
    def __init__(self,q):
        self.prefix=transform(q,arms[1][:-7])
        chain=arms[1][-7:]
        self.starts=[np.array(k[1])for k in chain]
        self.ends=[np.array(k[3])for k in chain]
        self.prior=np.clip(q[IDX]+OFF,LO,HI)
    def fk(self,Q):
        T=self.prefix
        axes=np.zeros((7,3));centers=axes.copy()
        c=np.cos(Q);s=np.sin(Q);turn=np.eye(4)
        for j in range(7):
            T=T@self.starts[j]
            centers[j]=T[:3,3]
            axes[j]=T[:3,2]
            turn[0,0]=turn[1,1]=c[j]
            turn[0,1]=-s[j];turn[1,0]=s[j]
            T=T@turn@self.ends[j]
        tip=T[:3,3]-.21*T[:3,0]
        return tip,T[:3,:3],np.cross(axes,tip-centers).T,axes.T
    def solve(self,xyz,rot):
        ref=self.prior
        def fun(q,derivative=False):
            p,r,j,k=self.fk(q)
            if derivative:
                return np.concatenate((j/.006,k/.12,.15*np.eye(7)))
            return np.r_[(p-xyz)/.006,R.from_matrix(r@rot.T).as_rotvec()/.12,.15*(q-ref)]
        bounds=(np.maximum(LO,ref-.21),np.minimum(HI,ref+.21))
        opt=least_squares(fun,ref,jac=lambda q:fun(q,True),bounds=bounds,max_nfev=10,ftol=1e-4)
        self.prior=opt.x
        d=fun(opt.x)
        return [np.linalg.norm(d[:3])*.006,np.linalg.norm(d[3:6])*.12,np.sum(np.minimum(opt.x-LO,HI-opt.x)<.01)]


def sim(q,loc,delta):
    model=Probe(q)
    tip,rot,*_=model.fk(q[IDX]+OFF)
    assert np.linalg.norm(tip-loc)<.001
    shift=np.r_[delta,0.]
    fit=json.loads((D/'night-roll/fit.json').read_text())
    x,y=[np.array(fit[k])for k in ('axis','gripper_axis')]
    goal=np.column_stack((x,y,np.cross(x,y)))
    path=[]
    for u in np.linspace(0.,1.,8)[1:]:
        path.append(model.solve(tip-u*shift,rot))
    v=R.from_matrix(rot.T@goal).as_rotvec()
    middle=tip-shift;middle[2]=1.085
    for u in np.linspace(0.,1.,16)[1:]:
        step=rot@R.from_rotvec(u*v).as_matrix()
        path.append(model.solve((1-u)*(tip-shift)+u*middle,step))
    for z in np.linspace(1.085,.875,12):
        path.append(model.solve(np.r_[middle[:2],z],goal))
    ar=np.array(path)
    return np.r_[ar[:7,0].max()*1000,ar[21,0]*1000,np.degrees(ar[21,1]),ar[-1,0]*1000,np.degrees(ar[-1,1]),ar[-1,2]]


def main():
    for folder,t in zip(FOLDERS,[2500,1864,2364,3828,2444,1868]):
        a,b,d=readings(D/folder)
        i=t//4
        print(folder,t,d['local'][i].round(3),flush=True)
        for delta in [[0.,0.],[.09,-.045],[.09,0.],[.09,.045],[.09,.09],[.06,.13]]:
            print(delta,sim(d['q'][i],d['local'][i],delta).round(1),flush=True)


if __name__=='__main__':main()
