from hybrid_budget import available
def gpu(i,p=False,n=1):
    return (str(i),'sim','PENDING' if p else 'RUNNING','0:00','Dependency' if p else 'host',n)
def check():
    nodes=[gpu(1),gpu(2),gpu(3,True),gpu(4,True),gpu(5,True),gpu(6,True)]
    edges={'3':'1','4':'2','5':'3','6':'4'}
    def free(rows,parents=edges):
        return available(rows,lambda *_:2,lambda:parents)
    assert free([(*j[:4],'('+j[4]+')',j[5]) for j in nodes])==8
    assert free(nodes)==8 and free(nodes,{})==4
    assert free(nodes,dict(edges,**{'4':'1'}))==7
    assert free(nodes[1:])==8
    assert free(nodes+[gpu(7,True,2)],dict(edges,**{'7':'5'}))==6
    assert free(nodes+[gpu('10_'+str(i),i>=2) for i in range(9)])==6
    assert free(nodes+[gpu(i+10) for i in range(8)])==0
    assert free([gpu(1),gpu(2)],{'2':'1'})==8
    assert free([gpu('1_0'),gpu(2,True)],{'2':'1'})==8
    assert free([gpu(1,True),gpu(2,True)],{'1':'2'})==8
    def cap(rows,edges):
        return available(rows,lambda *_:1,lambda:edges)
    a=[gpu(11)]+[gpu('12_'+str(i),True) for i in range(3)]
    b=[gpu('13_'+str(i),True) for i in range(3)]
    parents={j[0]:'11'for j in a[1:]}|{j[0]:'12_*' for j in b}
    assert cap(a+b,parents)==9
    assert cap(a+b,dict(parents,**{'13_0':'12_1'}))==8
    assert cap(a+b,dict(parents,**{'12_1':None}))==8
    assert cap(a+b,dict(parents,**{j[0]:'12_1' for j in b}))==8
    assert cap(a+b,dict(parents,**{j[0]:'11' for j in b}))==8
    assert cap(a+b,dict(parents,**{j[0]:'11_*' for j in a[1:]}))==8
    assert cap(a+b+[gpu(14,True)],dict(parents,**{'14':'13_*'}))==9
    assert cap([gpu('11_0')]+a[1:]+b,parents)==8
    both=[gpu('22_3'),gpu('22_5'),gpu(23,True),gpu(24,True)]
    handoff={'23':'22_3','24':'22_5'}
    assert cap(both,handoff)==8
    assert cap(both+[gpu(25,True)],dict(handoff,**{'25':'22_3'}))==7
    assert cap(both+[gpu(25,True,2)],dict(handoff,**{'25':'22_*'}))==6
    assert cap([both[0],both[1],gpu(23,True,2),gpu(24,True)],{'23':'22_*','24':'22_5'})==7
    assert cap(both,{'23':'22_5','24':'22_5'})==7
    assert cap(both,{'23':'22_5','24':'22_2'})==7
    assert cap(both+[gpu('22_6',True)],handoff)==6
    assert cap(both+[gpu(25,True)],dict(handoff,**{'25':'24'}))==8
    assert cap(both[1:],handoff)==8
    assert cap([gpu(22,True),gpu(25)],{'22':'25'})==9
    assert cap([gpu(22,True),gpu(23,True),gpu(25)],{'22':'25','23':'25'})==8
    assert cap([gpu(22,True),gpu(25,True)],{'22':'25','25':'22'})==9
    assert cap([gpu(22,True),gpu(25,True)],{'22':'25'})==8
    assert cap([gpu(22,True),gpu('25_4'),gpu('25_3',True)],{'22':'25_4'})==8
    repack=[gpu('19_0'),gpu(22,True),gpu(27,True),gpu('18_3',True),gpu('18_5',True)]
    chain={'22':'19_*','27':'22','18_3':'27','18_5':'27'}
    assert cap(repack,chain)==9 and cap(repack[::-1],chain)==9
    assert cap(repack[1:],chain)==8
    assert cap(repack,dict(chain,**{'22':'18_*'}))<=8
    assert cap(repack,dict(chain,**{'18_5':'22'}))==8
    assert cap(repack+[gpu(17,True)],dict(chain,**{'17':'27'}))==8
    assert cap(repack,dict(chain,**{'22':'19'}))==7
    waiting=(*gpu('19_1',True)[:4],'(JobArrayTaskLimit)',1)
    assert cap([waiting]+repack,chain)==9
    assert cap([gpu('19_1',True)]+repack,chain)==8
    assert cap([waiting]+repack[1:],chain)==8
    assert cap([waiting]+repack,dict(chain,**{'18_3':'27','27':'18_*'}))<9
    print('GPU reservation checks OK')
if __name__=='__main__':check()
