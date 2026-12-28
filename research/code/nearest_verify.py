"""Recheck all nearest-only bounds. --compact needs Python 3.11+ and NumPy.
Add --raster (SciPy) to reconstruct every qualifying sample from the small archive.
Use nearest_replay.py with the full environment, raw data and predictions to rebuild the inputs.
"""
from nearest_stats import ROOT,source,get,D,LOC,REPORT,cases,build
from negative_verify import sha
from collections import Counter
import json,sys,argparse
import numpy as np
def raster(a,b,path,records,expected):
    from scipy import ndimage as ndi
    labels,m0=ndi.label(a,structure=np.ones((3,3),int))
    m1=ndi.label(b,structure=np.ones((3,3),int))[1]
    coords=np.indices(a.shape)
    residue=(coords[0]%3)*3+coords[1]%3
    distance=ndi.distance_transform_edt(a==0)
    inactive,n=ndi.label(distance>4)
    histogram=np.bincount((9*inactive+residue).ravel(),minlength=9*(n+1)).reshape((-1,9))
    histogram[0]=0
    # Independent implementation. Sample the offsets, encode (candidate, affected region)
    # as single integers and deduplicate these pairs. Work in the padded pixel coordinates.
    el=[(y,x) for y in range(-2,3) for x in range(-2,3) if abs(y)<2 or x==0]
    disc=sorted([(y,x) for y in range(-4,5) for x in range(-4,5) if x*x+y*y<=16],key=lambda v:(v[0]**2+v[1]**2,v))
    assert len(el)==17 and len(disc)==49
    def neighbourhood(pos,offsets):
        y,x=np.divmod(pos,512)
        coords=[((y+v)*512+x+u,(y+v>=0)&(y+v<512)&(x+u>=0)&(x+u<512)) for v,u in offsets]
        return np.array([np.where(ok,p,-1) for p,ok in coords]).T
    cand=neighbourhood(path,el)
    unique=np.unique(cand[cand>=0])
    near=neighbourhood(unique,disc)
    pair=np.where(near>=0,inactive.ravel()[near],0)+np.arange(len(unique))[:,None]*(n+1)
    p,h=np.divmod(np.unique(pair.ravel()),n+1)
    mass=np.stack([np.bincount(p,weights=histogram[h,v],minlength=len(unique)) for v in range(9)],axis=1).astype(int)
    # Direct per-sample comparison, including original support and border clipping.
    at=np.searchsorted(unique,cand)
    ok=cand>=0
    for j,value in enumerate([mass.max(1),(mass.sum(1)+8)//9]):
        np.testing.assert_array_equal(np.where(ok,value[at],a.size+1).min(1),expected[:,j])
    seen=(ok&a.ravel()[cand].astype(bool)).any(1)
    def own(q):
        y,x=divmod(q,512)
        for v,u in disc:
            if 0<=v+y<512 and 0<=u+x<512 and labels[y+v,x+u]:return labels[y+v,x+u]
        return 0
    offset=0
    for r in records:
        k=int(r['samples'])
        assert (m0,m1)==(int(r['components_a']),int(r['components_cp']))
        assert int(r['covered'])==int(seen[offset:offset+k].sum())
        assert own(path[offset])==own(path[offset+k-1])>0
        offset+=k
    assert offset==len(path)
def verify(compact=False,scan=False,write=False):
    if not __debug__:raise ValueError('Enable assertions')
    if write:assert scan and not compact
    book=get(D+'inventory.json')
    replay=get(D+'io_replay.json')
    assert replay['check']==sha('code/nearest_replay.py')
    assert replay['archive']==sha(D+'inventory.json') and replay['unchanged']==book['files']
    assert sha(D+'algorithm.json')==book['seal']==replay['seal']
    for tag in [D+'design.json',D+'algorithm.json',D+'inventory.json']:
        for file,h in get(tag)['files'].items():
            if compact and not (ROOT/file).is_file() and file.startswith(('results/certified/','results/acquisition/certified/')):
                assert file.endswith(('.csv.gz','.zst'))
                continue
            assert sha(file)==h,file
    unit=get(D+'tests.json')
    assert unit['tiles'][-1]==[512,512,29241]
    n=sum(z['tested'] for z in unit['exhaustive'])
    assert n==5242880 and sum(z['valid'] for z in unit['exhaustive'])==1713185
    table,summaries=build()
    assert table==REPORT and summaries==book['counts']
    with np.load(ROOT/(D+'pack.npz')) as z:
        ids=z['id'];pixels=z['x'];paid=z['cost'];masks=z['masks']
    assert masks.shape==(len(ids),2,512,64) and pixels.shape==(summaries['samples'],)
    assert len(ids)==summaries['all']['images_with_cases']
    assert paid.shape==(len(pixels),2) and 0<=paid.min()<=paid.max()<=29241
    assert (paid[:,0]>=paid[:,1]).all() and np.all((pixels>=0)&(pixels<512*512))
    stream=source(D+'routes.csv.gz')
    start=ix=0
    residuals=[]
    for panel,s,doc,v,indices,dist,ends in cases():
        if not indices:continue
        assert ids[ix]==doc['id']
        a,b=np.unpackbits(masks[ix],axis=-1,bitorder='little')
        assert int((a<b).sum())==int(v['cp_added']) and int(a.sum())==int(v['base_area'])
        data=[];off=start
        for j in indices:
            r=next(stream);data.append(r);n=int(r['samples'])
            assert int(r['offset'])==start and int(r['case'])==ix and ends[j]==(pixels[start],pixels[start+n-1])
            yy,xx=np.divmod(pixels[start:start+n],512)
            assert np.all(np.maximum(np.abs(np.diff(yy)),np.abs(np.diff(xx)))==1)
            price=paid[start:start+n]
            assert (price[:,0]==0).sum()==int(r['closed'])
            for col,tag in enumerate(('price','area_price')):
                assert sorted(price[:,col].tolist())[int(r['need'])-1]==int(r[tag])
            if int(r['price'])==0 and not int(v['near_union_certified'])>>j&1:
                residuals.append([panel,s,doc['id'],j])
            start+=n
        if scan:raster(a,b,pixels[off:start],data,paid[off:start])
        ix+=1
        if ix%500==0 and scan:print('independent raster',ix,len(ids),flush=True)
    assert next(stream,None) is None and start==len(pixels) and ix==len(ids)
    assert len(residuals)==summaries['all']['no_small_island']-summaries['all']['filtered']
    res=dict(inventory=sha(D+'inventory.json'),io=sha(D+'io_replay.json'),verifier=sha('code/nearest_verify.py'),
             exhaustive=n,verified_candidates=summaries['all']['candidates'],verified_pixels=len(pixels),
             residuals=residuals)
    f=D+'verified.json'
    if write and not (ROOT/f).exists():(ROOT/f).write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')
    assert get(f)==res
    return dict(checked=ix,candidates=res['verified_candidates'],samples=len(pixels),raster=scan,unsettled=len(residuals))
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    for s in ('compact','raster','write'):arg.add_argument('--'+s,action='store_true')
    args=arg.parse_args()
    print(verify(args.compact,args.raster,args.write))
