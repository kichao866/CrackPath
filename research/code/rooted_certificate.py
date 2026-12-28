"""Merge the exact solver's replacements into an in-memory view. Replay and compare.
Use --solve for a fresh solution on every previously capped image. Works from the
compact archive with Python 3.11, NumPy, and (for --solve) OpenCV.
"""
from rooted_verify import ROOT,LOC,D,Q,SEEDS,source,sha,get,scopes,aggregate,paired_summary,save
from collections import Counter,defaultdict
import numpy as np
import argparse,json
P=Q+'completion/'
def subgroups(prefix,seed):
    tag=prefix+'_'+str(seed)
    group=get('data/index/manifest.json' if prefix=='original' else 'results/audit/capture_index.json')
    return tag,[r for r in group if r['split']!='train']
def build(write=False,solve=False):
    assert __debug__
    if write:assert solve
    if solve:
        from rooted_exact import maximise
        from rooted_verify import audit_grid
    files={Q+'verified.json':sha(Q+'verified.json'),P+'seal.json':sha(P+'seal.json'),P+'unit.json':sha(P+'unit.json')}
    for f,d in get(P+'seal.json')['files'].items():assert sha(f)==d
    for f,d in get(Q+'verified.json')['files'].items():assert sha(f)==d
    tests=get(P+'unit.json')
    assert tests['tiny']==4138 and tests['larger']==90 and tests['decomposed']>0
    stats=[];sums=Counter();path_rows=0
    for panel in ['original','extra']:
        for s in SEEDS:
            name,docs=subgroups(panel,s)
            tab=list(source(Q+name+'.csv.gz'))
            group=list(source(P+name+'.csv.gz'))
            info=get(P+name+'.json')
            assert info['seal']==files[P+'seal.json'] and info['limited']==len(group) and info['rows']==len(tab)
            files[P+name+'.json']=sha(P+name+'.json')
            for f,d in info['files'].items():assert sha(f)==d
            with np.load(ROOT/(P+name+'.npz')) as h:
                bases,px,start,paths,rev,fr,bk,work=[h[k] for k in ['bases','added','begin','forward','rev','start','back','work']]
            with np.load(ROOT/(Q+name+'.npz')) as h:
                prior,index,loose,key=[h[k] for k in ['added','begin','unselected','loose']]
            assert len(bases)==len(group)
            for b,w in [(px,start),(paths,fr),(rev,bk)]:
                assert len(w)==len(group)+1 and w[0]==0 and w[-1]==len(b) and (np.diff(w)>=0).all()
            assert [i for i,z in enumerate(tab) if not int(z['exact'])]==[int(t['ordinal']) for t in group]
            assert work.shape==(len(tab),3) and np.min(work)>=0
            sums['replayed']+=len(tab);sums['same_optimum']+=len(tab)-len(group)
            sums['states']+=int(work[:,0].sum())
            sums['with_new_split']+=int((work[:,1]>0).sum())
            sums['limited']+=len(group)
            for j,line in enumerate(group):
                i=int(line['ordinal']);r=tab[i]
                assert r['id']==line['id']==docs[i]['id']
                assert int(line['exact'])==1
                assert work[i].tolist()==[int(line[k]) for k in ('states','splits','rejected')]
                for k in 'start negative base tp_before fp_before common wrong candidates relaxed possible possible_routes P N'.split():
                    assert r[k]==line[k],(name,i,k)
                a=np.unpackbits(bases[j],axis=1,bitorder='little')
                x=px[start[j]:start[j+1]]
                b=prior[index[i]:index[i+1]];c=loose[key[i]:key[i+1]]
                z=np.setdiff1d(np.r_[b,c],x)
                assert len(x)==int(line['added']) and len(x)+len(z)==int(line['relaxed'])
                assert (int(line['gain']),len(x),tuple(x[::-1]))>=(int(r['gain']),len(b),tuple(b[::-1]))
                assert int(line['changed'])==int(not np.array_equal(x,b))
                sums['changed']+=int(line['changed'])
                sums['more_coverage']+=int(line['gain'])>int(r['gain'])
                sums['extra_sites']+=int(line['gain'])-int(r['gain'])
                sums['more_pixels']+=len(x)>len(b)
                if solve:
                    audit_grid(a,x,z,line)
                    m,expect=maximise(a)
                    assert np.array_equal(x,np.flatnonzero(m^a))
                    for k,v in expect.items():assert int(line[k])==v
                n=int(line['P']);L=int(line['N'])
                tr=paths[fr[j]:fr[j+1]]
                assert len(tr)==n+L;path_rows+=len(tr)
                code=lambda a:sum(int(v)<<p for p,v in enumerate(a))
                assert code(tr[:n,4])==int(line['start'])
                assert code(tr[:n,9])==int(line['start'])|int(line['rescued'])
                assert code(tr[n:,9])==code(tr[n:,4])==int(line['negative'])
                assert int(line['rescued']).bit_count()==int(line['p01'])
                assert int(line['p10'])==int(line['n10'])==int(line['n01'])==0
                tab[i]=line
            groups=defaultdict(list)
            for i,(doc,v) in enumerate(zip(docs,tab,strict=True)):
                assert doc['id']==v['id']
                v['states']=str(int(work[i,0]))
                sums['dominating']+=int(v['dominates'])
                sums['recovered']+=int(v['p01'])
                sums['common_recovered']+=int(v['common_added']).bit_count()
                sums['other_wrong']+=int(v['wrong_added']).bit_count()
                for h in scopes(doc):groups[h].append(v)
            for tag,g in sorted(groups.items()):stats.append(aggregate(s,tag,g))
    sums['six']=sum(t['recovered'] for t in stats if t['scope']=='ALL')
    assert len(stats)==45 and sums['replayed']==21537 and sums['limited']==121 and sums['same_optimum']==21416
    assert sums['recovered']<=63 and sums['six']<=15
    for key,t in [('seeds',stats),('summary',paired_summary(stats))]:
        f='results/stats/rooted_exact_'+key+'.csv';files[f]=save(f,t,write)
    files['code/rooted_certificate.py']=sha('code/rooted_certificate.py')
    f=P+'certificate.json'
    record=dict(files=files,counts=dict(sums),path_overlay_rows=path_rows,tests=tests)
    if write and not (ROOT/f).is_file():(ROOT/f).write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    assert get(f)==record
    return record['counts']
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['write','solve']:p.add_argument('--'+k,action='store_true')
    a=p.parse_args();print(build(a.write,a.solve))
