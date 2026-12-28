from generalist_codec_intent_probe import *
def main():
    torch.set_num_threads(1)
    a=load(ROOT/'release.pt')
    lay=layouts(a)
    report=dict(note='Held-out within 216 training demos. Future events used only for labels and eligibility. Measurements are not policy inputs. Old release vs final sponge release both lead to actions on the outer table. Regrip is next co-moving contact after first sponge release. Crossing compares old and replacement at x≈0 on their opposed traversals.',results={})
    for c,offset in enumerate((-48,-16,16,48,0)):
        for tag in (['crossing']if c==4 else ['next','regrip']):
            cols=[0,1]if tag!='regrip' else [2]
            valid=a['eligible'][:,c,cols].all(1)
            if c<4:
                valid&=(a['actual'][:,c,cols]<a['next'][:,cols]).all(1)
                if offset<0:valid&=(a['actual'][:,c,cols]>=a['first'][:,cols]).all(1)
                if offset>0:valid&=(a['actual'][:,c,cols]>=a['release'][:,cols]).all(1)
            else:
                valid&=(a['loaded'][:,c,cols]&a['carry_after'][:,cols]&(a['carry_x'][:,cols].abs()<.15)).all(1)
            n=int(valid.sum())
            y=(a['destination'][valid][:,cols]-1).flatten() if c<4 else torch.arange(2).repeat(n)
            if tag=='next':assert torch.equal(y,torch.arange(2).repeat(n))
            assert set(y.tolist())=={0,1}
            f=[a[k][valid,c][:,cols].flatten(0,1)for k in ('prop','grip')]
            gv=grams(a['vl'][valid,c][:,cols].flatten(0,1))
            group=np.repeat(lay[valid.numpy()],len(cols))
            out={}
            for split,q in [('layout',group),('episode',np.repeat(a['episode'].numpy()[valid.numpy()],len(cols)))]:
                fold=torch.tensor(folds(q))
                pred=scores(y,fold,gv,*f)
                results=metrics(y,pred,torch.ones(len(y),dtype=torch.bool),q)
                out[split]=results
                if split=='layout':
                    print(tag,offset,torch.bincount(y).tolist(),compact(results),'balanced',round(results['all+proprio']['balanced'],3),round(results['all+proprio+through8']['balanced'],3),flush=True)
                if tag=='crossing':
                    both=(a['hand'][valid,c,:2]==1).all(1)
                    g=f[1][:,1]
                    both&=((g>1.55)&(g<1.64)).reshape(n,2).all(1)
                    out[split+'/matched-grip']=metrics(y,pred,both.repeat_interleave(2),q)
                if tag=='regrip':
                    # Similar outer-table release where the next grasp could be either sponge or replacement.
                    outer=a['release_xyz'][valid,2,0].flatten()>.15
                    out[split+'/outer']=metrics(y,pred,outer,q)
            report['results'][f'{tag}_{offset}']=out
            emit(ROOT/'release-probe.json',report)
if __name__=='__main__':main()
