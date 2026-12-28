"""Reconstruct coverage-first results. Requires NumPy and Python 3.11.
--compact uses the lightweight archive. Add --raster with OpenCV for a separate
full-grid and exact optimisation check on the included challenging fixtures.
Full mode with --raster independently checks every mask and archived path row.
"""
from negative_verify import ROOT,source,get,sha,scopes
from nearest_stats import D,LOC,SEEDS
from collections import defaultdict,Counter
import csv,sys,argparse,math,json,statistics
import numpy as np
Q=D+'rooted/'
ANCESTORS=('ALL','source_val','CFD','Concrete400_train','Concrete400_validation','LSU_test','PaveCrack1300')
def save(f,rows,write):
    if write and not (ROOT/f).exists():
        with (ROOT/f).open('x',encoding='utf-8',newline='') as out:
            w=csv.DictWriter(out,list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    for a,b in zip(rows,source(f),strict=True):
        assert {k:str(v) if v is not None else '' for k,v in a.items()}==b,(f,a,b)
    return sha(f)
def paired_summary(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['scope']].append(row)
    table=[]
    for tag,data in sorted(groups.items()):
        assert len(data)==3
        result=dict(scope=tag,seed_count=3)
        stats=[]
        for k in data[0]:
            if k in ('scope','seed'):continue
            v=[row[k] for row in data if row[k] is not None]
            assert len(v) in (0,3)
            if v:
                a=statistics.mean(v);s=statistics.stdev(v);h=4.302652729696142*s/math.sqrt(3)
                stats.append((k,(a,s,a-h,a+h,3)))
            else:stats.append((k,(None,None,None,None,0)))
        for j,post in enumerate(('mean','sd','lo95','hi95','n')):
            for k,res in stats:result[k+'_'+post]=res[j]
        table.append(result)
    return table
def aggregate(s,tag,data):
    total=lambda k:sum(int(row[k]) for row in data)
    def average(k):
        v=[float(row[k]) for row in data if row[k]!='']
        return statistics.mean(v) if v else None
    def ratio(t,f,n):
        return t/(t+f+n) if t+f+n else 1.
    before=[]
    for r in data:
        tp,fp,fn=[int(float(r[k])) for k in ('tp','fp','fn')]
        t,f=[int(r[k]) for k in ('tp_before','fp_before')]
        before.append(ratio(t,f,tp+fn-t))
        assert tp>=t and fp>=f and tp+fp-t-f==int(r['added'])
        assert abs(ratio(tp,fp,fn)-float(r['iou']))<1e-12
    out=dict(scope=tag,seed=s,images=len(data),orig_iou=statistics.mean(before),
        gain_iou=average('iou')-statistics.mean(before),exact=total('exact'),dominates=total('dominates'),
        branched_images=sum(int(v['conflicts'])>0 for v in data),states=total('states'),
        maximum_states=max(int(v['states']) for v in data),edited=sum(int(v['added'])>0 for v in data),
        recovered=total('p01'),cap=sum(int(v['possible_routes']).bit_count() for v in data),
        broken=total('p10'),wrong_new=total('n01'),wrong_removed=total('n10'),
        common_recovered=sum(int(v['common_added']).bit_count() for v in data),
        common_new=sum(int(v['wrong_added']).bit_count() for v in data),
        gained_true=average('tp')-average('tp_before'),gained_false=average('fp')-average('fp_before'))
    for k in ('candidates relaxed gain possible added iou dice precision recall cldice boundary_f1 apls connected false_link new_break new_false longest_gap length_error fp fn utility covered').split():
        out[k]=average(k)
    return out
def audit_grid(a,x,z,r,full=True):
    from inspection import raster
    import cv2
    m=a.copy();m.ravel()[x]=1
    u=m.copy();u.ravel()[z]=1
    assert int(a.sum())==int(r['base']) and int(u.sum())==int(a.sum())+len(x)+len(z)
    ac,ha=raster(a);mc,hm=raster(m)
    where=a.ravel()>0
    ids=np.zeros(mc.max()+1,'i4');ids[mc[where]]=ac[where]
    assert np.array_equal(np.sort(ids),np.arange(ac.max()+1)) and np.array_equal(ids[mc],ac)
    hu=cv2.dilate(u,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    assert int(ha.sum())==int(r['before_grid']) and int(hm.sum()-ha.sum())==int(r['gain'])
    assert np.all(hm<=hu) and int(hu.sum()-ha.sum())==int(r['possible'])
def brute(a,r,x):
    """Enumerate the full clipped disc closing, ignoring all internal pruning."""
    import cv2
    from inspection import raster
    ball=np.uint8(np.sum((np.indices((9,9))-4)**2,axis=0)<=16)
    c=cv2.erode(cv2.dilate(a,ball),ball,borderType=cv2.BORDER_CONSTANT,borderValue=1)
    y=np.flatnonzero(c^a)
    assert len(y)==int(r['candidates'])<=10
    src,h=raster(a)
    # Independent direct check for every subset via 8-connected labels and nearest ranks
    # on the changed sites only. This uses no candidate owner implications.
    n=src.max()+1
    cy,cx=np.where(cv2.dilate(a^c,ball))
    offsets=sorted((i*i+j*j,i,j) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16)
    query=(cy*(a.shape[1]+8)+cx)[:,None]+np.array([(i+4)*(a.shape[1]+8)+j+4 for _,i,j in offsets])
    w=src.reshape(a.shape)[cy,cx];ref=src[a.ravel()>0]
    site=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    scores=[]
    for k in range(1<<len(y)):
        z=y[(k>>np.arange(len(y)))&1!=0]
        b=a.copy();b.ravel()[z]=1
        v,labels=cv2.connectedComponents(b,connectivity=8)
        if v!=n:continue
        idx=np.zeros(n,'i4');idx[labels[a>0]]=ref
        if len(np.unique(idx))!=n:continue
        table=idx[np.pad(labels,4).ravel()[query]]
        win=table[np.arange(len(table)),(table>0).argmax(1)]
        if not np.array_equal(win,w):continue
        scores.append((int(cv2.dilate(b,site).sum())-int(h.sum()),len(z),k))
    best=max(scores)
    expect=sum(1<<int(u) for u in np.searchsorted(y,x))
    assert (int(r['gain']),len(x),expect)==best
    return [1<<len(y),len(scores)]
def verify(compact=False,raster=False,write=False):
    assert __debug__
    if write:assert raster and not compact
    if raster:
        import cv2
        cv2.setNumThreads(1)
        if not compact:from predictions import Reader
    files={};raw={};rows=[];counts=Counter()
    for name in ['plan','freeze','unit']:
        f=Q+name+'.json';files[f]=sha(f)
        if name!='unit':
            for path,h in get(f)['files'].items():assert sha(path)==h,path
    small=get(Q+'unit.json')['small']
    counts['tiny_ordered']=sum(z['ordered'] for z in small)
    assert counts['tiny_ordered']==255879
    bounds={(r['scope'],int(r['seed'])):int(r['maximum']) for r in source('results/stats/nearest_resolution.csv')}
    cases=[];fixtures=[];check=[];brute_counts=[]
    f=Q+'checks.npz'
    if (ROOT/f).exists():
        with np.load(ROOT/f) as v:fixtures=v['bases']
    for panel in ('original','extra'):
        docs=[v for v in get('data/index/manifest.json' if panel=='original' else 'results/audit/capture_index.json') if v['split']!='train']
        for s in SEEDS:
            label=f'{panel}_{s}';base=Q+label
            info=get(base+'.json')
            files[base+'.json']=sha(base+'.json')
            assert info['freeze']==files[Q+'freeze.json']
            for path,d in info['files'].items():
                if path.startswith(Q+'raw/'):
                    raw[path]=d
                    if compact and not (ROOT/path).exists():continue
                else:files[path]=d
                assert sha(path)==d
            tab=list(source(base+'.csv.gz'));old=list(source(LOC+label+'.csv.gz'))
            assert len(docs)==len(tab)==len(old)==int(info['image_runs'])
            groups=defaultdict(list)
            with np.load(ROOT/(base+'.npz')) as v:
                p,q,index,key=[v[k] for k in ('added','unselected','begin','loose')]
            for starts,bits in ((index,p),(key,q)):
                assert len(starts)==len(tab)+1 and starts[0]==0 and starts[-1]==len(bits)
                assert (np.diff(starts)>=0).all() and ((bits>=0)&(bits<512*512)).all()
            if not compact:
                with np.load(ROOT/(Q+'raw/'+label+'.npz')) as v:
                    paths,rev,offset,back=[v[k] for k in ('forward','reverse','begin','back')]
                assert paths.shape==(offset[-1],16) and rev.shape==(back[-1],5)
                assert len(offset)==len(back)==len(tab)+1 and offset[0]==back[0]==0
                if raster:
                    reader=Reader(ROOT/('results' if panel=='original' else 'results/acquisition')/'certified'/str(s))
            sample=0
            selected=sorted([i for i,r in enumerate(tab) if int(r['conflicts']) and int(r['candidates'])<=10],
                              key=lambda i:(-int(tab[i]['candidates']),i))[:3]
            for i,(doc,r,o) in enumerate(zip(docs,tab,old,strict=True)):
                assert doc['id']==r['id']==o['id']
                item=lambda k:int(r[k]);P=item('P');N=item('N');counts['images']+=1
                counts['positive']+=P;counts['negative']+=N
                assert P==int(o['P']) and N==int(o['N']) and item('start')==int(o['near_start'])
                x=p[index[i]:index[i+1]];z=q[key[i]:key[i+1]]
                assert len(x)==item('added')<=item('relaxed')==len(x)+len(z)<=item('candidates')
                assert 0<=item('gain')<=item('possible') and item('dominates')==int(item('gain')==item('possible'))
                assert item('possible_routes')&~int(o['near_contact'])==0
                assert not item('rescued')&~item('possible_routes') and not item('start')&item('possible_routes')
                assert item('rescued').bit_count()==item('p01') and item('p10')==item('n01')==item('n10')==0
                assert int(r['common'])==int(o['common_start'])
                assert not item('wrong')&item('wrong_added') and not item('common')&item('common_added')
                assert not item('dominates') or item('rescued')==item('possible_routes')
                assert item('exact') in (0,1)
                counts['exact']+=item('exact');counts['dominates']+=item('dominates')
                counts['recovered']+=item('p01');counts['cap']+=item('possible_routes').bit_count()
                counts['other_wrong']+=item('wrong_added').bit_count()
                counts['conflicts']+=int(item('conflicts')>0)
                for group in scopes(doc):groups[group].append(r)
                if not compact:
                    b=paths[offset[i]:offset[i+1]]
                    assert len(b)==P+N and (b[:P,3]==0).all() and (b[P:,3]==1).all()
                    asbits=lambda v:sum(int(x)<<j for j,x in enumerate(v))
                    assert asbits(b[:P,4])==item('start') and asbits(b[:P,9])==item('start')|item('rescued')
                    assert asbits(b[P:,4])==asbits(b[P:,9])==item('negative')
                    assert np.array_equal(b[:,8],b[:,13]) and (b[:P,10]>=b[:P,5]).all()
                    if raster:
                        a=reader.read(doc['id'],'bicubic')
                        audit_grid(a,x,z,r)
                if i in selected:
                    cases.append([label,i,doc['id']])
                    if compact:
                        if raster:a=np.unpackbits(fixtures[len(cases)-1],axis=1,bitorder='little')
                    elif raster:check.append(np.packbits(a,axis=1,bitorder='little'))
                    if raster:brute_counts.append(brute(a,r,x))
            if raster and not compact:reader.stream.close()
            for group,t in sorted(groups.items()):
                entry=aggregate(s,group,t)
                assert 0<=entry['recovered']<=bounds[group,s] and entry['cap']>=bounds[group,s]
                rows.append(entry)
            if raster:print('replay',label,len(tab),flush=True)
    assert len(rows)==45 and counts['images']==21537 and counts['positive']==427623
    assert counts['recovered']<=63<=counts['cap']
    counts['six']=sum(r['recovered'] for r in rows if r['scope']=='ALL')
    assert counts['six']<=15
    if write and not (ROOT/f).exists():np.savez_compressed(ROOT/f,bases=np.array(check))
    if raster:
        with np.load(ROOT/f) as v:
            assert len(v['bases'])==len(cases)
            if not compact:assert np.array_equal(v['bases'],np.array(check))
    files[f]=sha(f)
    for key,t in [('seeds',rows),('summary',paired_summary(rows))]:
        f='results/stats/rooted_'+key+'.csv';files[f]=save(f,t,write)
    files['code/rooted_verify.py']=sha('code/rooted_verify.py')
    f=Q+'verified.json'
    if not raster:brute_counts=get(f)['brute']
    doc=dict(files=files,only_large=raw,counts=dict(counts),cases=cases,brute=brute_counts)
    if write and not (ROOT/f).exists():(ROOT/f).write_text(json.dumps(doc,indent=2)+'\n',encoding='utf8')
    assert doc==get(f)
    return doc['counts']
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['compact','raster','write']:p.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    print(verify(a.compact,a.raster,a.write))
