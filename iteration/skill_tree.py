"""A learned approach/contact/lift selector for opening windows only."""
import json
from pathlib import Path
import py_trees as bt
import torch
from fit_decoder import load_set, regress, predict, score
from geometry import metrics
from select_decoder import TRAIN, DEV, TEST

NAMES = ('approach', 'contact', 'lift/release')

class Skill(bt.behaviour.Behaviour):
    def __init__(self, router, index):
        super().__init__(name=NAMES[index])
        self.router, self.index = router, index

    def update(self):
        r = self.router
        if r.choice != self.index:
            return bt.common.Status.FAILURE
        r.result = predict(r.model['skills'][self.index], r.inputs)
        return bt.common.Status.SUCCESS

class Router:
    def __init__(self, model):
        self.model = model
        self.tree = bt.composites.Selector('Opening', memory=False,
            children=[Skill(self, i) for i in range(3)])

    def tick(self, first, origin):
        self.inputs = dict(first=first, origin=origin)
        logits = (first.mean(1)-self.model['mean']) @ self.model['gate']
        self.choice = logits.argmax(1).item()
        self.result = None
        self.tree.tick_once()
        assert self.result is not None and torch.isfinite(self.result).all()
        return self.result

def fit(train, alpha):
    # Training labels follow the eight anchor windows and four driving windows.
    labels = torch.tensor([0,0,1,1,2,2,2,2,0,0,0,0]*len(TRAIN))
    x = train['first'].mean(1).double()
    mean = x.mean(0)
    x -= mean
    y = torch.nn.functional.one_hot(labels,3).double()
    gram = x @ x.T
    gate = x.T @ torch.linalg.solve(gram + .01*gram.diag().mean()*torch.eye(len(x)), y)
    skills = []
    for i in range(3):
        subset = {k:v[labels==i] for k,v in train.items()}
        skills.append(regress(subset,'first','relative6',alpha))
    return dict(mean=mean.float(),gate=gate.float(),skills=skills,alpha=alpha)

def evaluate(model, data):
    router = Router(model)
    chunks, routes = [], []
    for first, origin in zip(data['first'],data['origin']):
        chunks.append(router.tick(first[None],origin[None]))
        routes.append(router.choice)
    return dict(metrics=metrics(torch.cat(chunks),data['y']),routes=routes)

def train(dest):
    tr, dev = [load_set(ids,range(12)) for ids in (TRAIN,DEV)]
    candidates = [fit(tr,a) for a in (.001,.01,.1,1.,10.)]
    best = min(candidates,key=lambda m: score(evaluate(m,dev)['metrics']))
    test = load_set(TEST,range(12))
    report = dict(alpha=best['alpha'],dev=evaluate(best,dev),test=evaluate(best,test))
    torch.save(best,dest/'skills.pt')
    (dest/'tree.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=='__main__':
    import sys
    train(Path(sys.argv[1]))
