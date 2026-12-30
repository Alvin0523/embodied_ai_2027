from carry_submit import *
def first():
    models=[read(R/'models'/f'{i}.json') for i in range(8)]
    assert all(m['train']==802 and m['dev']==49 for m in models)
    scores={i:sum(m['objective'] for m in models[2*i:2*i+2])/2 for i in range(4)}
    top=sorted(scores,key=scores.get)[:2]
    print('Offline ordering',scores,top)
    starts=[('fusion0',2539),('fusion2',2447),('fusion2',2963),('fusion2',3329)]
    params=[dict(r,carry_pair=pair) for pair in top for r in rows(starts,1680)]
    return params
if __name__=='__main__':
    assert len(done('guardedC00'))==8 and not any(r['premature'] for r in done('guardedC00').values())
    while capacity()<8 and not stopped() and not (R/'STOP').exists():time.sleep(4)
    launch('guardedC01',first())
