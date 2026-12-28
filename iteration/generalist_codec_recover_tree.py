"""Independent absolute-offset validator for the pinned corpus's ordinary HDF5 chunk trees.

No fields here are used by the policy. Only image dataset chunk *metadata* and the
two-byte zlib wrapper are inspected. Image payloads are never opened as images.
"""
from collections import Counter, defaultdict
import struct,re,zlib
from pathlib import Path
from generalist_archive_ranges import MB, offsets

def leaves(data):
    # HDF5 v0 B-tree keys for a 4D chunked dataset of uint8 with RGB channels.
    # A B-tree child entry has encoded size, filter mask, 5 offsets and an address.
    out={}
    for m in re.finditer(b'TREE\x01\x00',data):
        p=m.start()
        if p+24>len(data):continue
        count,left,right=struct.unpack_from('<HQQ',data,p+6)
        if not 4<=count<=64 or p+24+56*count>len(data):continue
        entries=[];last=None
        for j in range(count):
            size,filters,t,y,x,c,b,ptr=struct.unpack_from('<II6Q',data,p+24+56*j)
            key=(t,y,x,c)
            if filters or b or t>100000 or y>=480 or x>=640 or c>=3:break
            if size<8 or size>=8*MB or not 0<ptr<50*1024*MB:break
            if last is not None and key<=last:break
            last=key;entries.append((ptr,size))
        if len(entries)==count:out[p]=(left,right,entries)
    return out

def register(data):
    nodes=leaves(data)
    if len(nodes)<2:return None
    # For linked leaf A -> B, right(A) = true absolute location of B while
    # left(B) = true absolute location of A. The two estimates must coincide.
    left_lookup=defaultdict(list)
    for j,(left,right,entries) in nodes.items():
        if left<50*1024*MB:left_lookup[left+j].append(j)
    votes=Counter()
    for i,(left,right,entries) in nodes.items():
        for j in left_lookup.get(right+i,[]):
            if i!=j and right>j and nodes[j][0]-i==right-j:
                votes[right-j]+=1
    if len(votes)!=1:return None
    origin,pairs=next(iter(votes.items()))
    covered=0;confirmed=0;verified_nodes=0
    for loc,(left,right,entries) in nodes.items():
        for sib,which in [(left,1),(right,0)]:
            k=sib-origin
            if k in nodes and nodes[k][which]!=loc+origin:return None
        ok=0
        for ptr,size in entries:
            p=ptr-origin
            if p<0 or p+size>len(data):continue
            covered+=1
            # Standard HDF5 DEFLATE wrapper bytes. Never inflate any RGB chunks.
            if data[p:p+2]not in (b'\x78\x01',b'\x78\x5e',b'\x78\x9c',b'\x78\xda'):return None
            ok+=1;confirmed+=1
        if ok>=4:verified_nodes+=1
    if confirmed<24 or confirmed!=covered or verified_nodes<2:return None
    return origin,dict(nodes=len(nodes),reciprocal_pairs=pairs,absolute_chunks=confirmed,verified_nodes=verified_nodes)

def decode(blob):
    """Require concordant independent DEFLATE starts, co-located metadata and bytes."""
    links=offsets(blob)
    calls=0;found=[]
    for a,b in links.items():
        if b not in links or a<0 or blob[b]!=0:continue
        k=links[b]
        if k-a<=32778:continue
        calls+=1
        if calls>6:break
        try:
            z=zlib.decompressobj(-15,zdict=(blob[a+5:b]+blob[b+5:k])[-32768:])
            raw=z.decompress(blob[k:],76*MB)
            if z.unconsumed_tail or z.unused_data or len(raw)<MB:continue
            located=register(raw)
            if located:
                found.append((k,raw,*located))
                if len(found)==2:break
        except zlib.error:continue
    if len(found)!=2:raise ValueError('No two independently registered HDF5 tree windows')
    one,two=found
    if not (one[0]<two[0] and one[2]<two[2] and one[1].endswith(two[1]) and
            one[2]+len(one[1])==two[2]+len(two[1])):
        raise ValueError('Disagreement between two independently registered HDF5 windows')
    return two[2],two[1],dict(starts=[one[0],two[0]],origins=[one[2],two[2]],tree_checks=[one[3],two[3]])

def trial():
    import json
    assert __debug__
    original=Path('pilot/original1/galbot_success.hdf5')
    archive=Path('pilot/episode1.tar.gz')
    start=[80,301,527,780,940,1120,1312,1521,1635,1772]
    cases=[]
    with original.open('rb')as truth,archive.open('rb')as packed:
        for mb in start:
            packed.seek(mb*MB);b=packed.read(20*MB)
            try:
                origin,raw,checks=decode(b)
            except ValueError as e:
                print(mb,'no proof',str(e),flush=True);continue
            truth.seek(origin)
            assert truth.read(len(raw))==raw
            altered=bytearray(raw)
            for k in leaves(raw):altered[k+8:k+24]=b'\xff'*16
            assert register(altered) is None
            altered=bytearray(raw)
            pos=next(p-origin for _,(_,_,items)in leaves(raw).items()for p,n in items
                     if 0<p-origin<len(raw)-n)
            altered[pos]=0
            assert register(altered) is None
            cases.append(dict(mb=mb,origin=origin,verified=len(raw),checks=checks))
            print(mb,origin,checks['tree_checks'][1],flush=True)
    print('verified',len(cases),'exact bytes',sum(x['verified']for x in cases))
    assert len(cases)>=6
    folder=Path('out/recheck/generalist-render/recover-tree-pilot')
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'local.json').open('x')as f:
        json.dump(dict(controls=cases,negative=['all reciprocal pointers destroyed','one linked byte changed']),f,indent=2)
if __name__=='__main__':trial()
