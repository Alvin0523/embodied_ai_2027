"""Grouped training-only style predictability without clock or scene inputs."""
from generalist_codec_open_rgb import *
from generalist_codec_intent_probe import centered,standard,folds
from generalist_codec_open_styles import loadrows
def assess(a,y,gs,g,fold):
    Y=torch.nn.functional.one_hot(y).double();freq=torch.bincount(y)
    results={}
    for j in range(5):
        tr=torch.where(fold!=j)[0];te=torch.where(fold==j)[0]
        assert len(te)>0 and len(y[tr].unique())==len(freq)
        p=centered(gs,tr)
        v=centered(g,tr)
        for name,K in [('proprio',p),('rgb',v),('both',(p+v)/2)]:
            target=Y[tr]-Y[tr].mean(0)
            extrap=torch.linalg.solve(K[tr]+.1*torch.eye(len(tr),dtype=torch.double),target)
            pred=K[te]@extrap+Y[tr].mean(0)
            for label,scores in [(name,pred),(name+'-balanced',pred/Y[tr].mean(0))]:
                s=results.setdefault(label,torch.zeros_like(Y))
                s[te]=scores
    out={}
    for name,m in results.items():
        pred=m.argmax(1)
        conf=torch.bincount(y*len(freq)+pred,minlength=len(freq)**2).reshape(len(freq),len(freq))
        out[name]=dict(correct=int(conf.diag().sum()),n=len(y),bal=float((conf.diag().double()/freq).mean()),conf=conf.tolist())
    return out
def run():
    torch.set_num_threads(1)
    a=load(OUT/'native.pt')
    info,classes,models=loadrows()
    assert np.array_equal(a['episode'].numpy(),info['episode'])
    report=dict(alg='Five-fold linear kernel ridge readouts on the 216 training demonstrations. Folds hold out entire initial sponge layouts. No time, spatial measurements or future event labels enter the readout. Event times are only for defining offline cohorts. Descriptive right-depth classes use a two-component Gaussian fit to the training demonstrations.',pred={})
    for split,use in [('all',torch.ones(len(classes),dtype=torch.bool)),('matched',a['zero']),('nonzero',~a['zero'])]:
        group=a['layout'][use].numpy()
        fold=torch.tensor(folds(group))
        labels=torch.tensor(classes)[use]
        reports={}
        print(split,'counts',torch.bincount(labels).tolist(),flush=True)
        for i,t in enumerate(TICKS):
            x=a['vl'][use,i].float().flatten(1)
            prop=a['prop'][use,i].double()
            gs=prop@prop.T
            g=(x.double()@x.double().T)
            parts={};line=[]
            for name,y in [('hand',(labels>0).long()),('style',labels)]:
                z=assess(a,y,gs,g,fold)
                parts[name]=z
                line.extend(round(z[k]['bal'],3)for k in ['proprio','rgb','both','both-balanced'])
            reports[t]=parts
            print(t,line,flush=True)
        report['pred'][split]=reports
    emit(OUT/'style-probe.json',report)
if __name__=='__main__':run()
