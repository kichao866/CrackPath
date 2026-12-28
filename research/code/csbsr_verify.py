"""Portable, CPU-only checks for one third-party checkpoint and its 512-grid input sensitivities.
python code/csbsr_verify.py [--compact]
"""
from journal_verify import SEEDS,read,sha,compare,rows,validate_files,ROOT
import sys,math,itertools,statistics,collections
AUD='results/audit/csbsr/'
RAW='results/acquisition/csbsr/0/'
def mean(z):
    z=[float(k) for k in z if k not in ('',None)]
    return math.fsum(z)/len(z) if z else None
def maybe(a,b):
    if a is None:assert b=='',b
    else:compare(a,b)
def minus(a,b):
    return None if a is None or b is None else a-b
def cut(h):
    n=sum(h[1]);best=-1
    for k in range(13,244):
        tp=sum(h[1][k:]);fp=sum(h[0][k:])
        v=tp/(n+fp)
        if v>best:best=v;out=dict(threshold=k,tp=tp,fp=fp,fn=n-tp,val_micro=v)
    return out
def run(compact):
    plan=read('code/csbsr_plan.json')
    fix=read(AUD+'seal.json')
    validate_files(fix['files'],compact)
    for k,v in plan['files'].items():assert fix['files']['vendor/CSBSR/'+k]==v
    for f in plan['public']:assert f['sha256']==plan['files']['weights/'+f['file']]
    cal=read(AUD+'source.json')
    assert cal['inputs']==408 and cal['seal']=='source'
    assert [cut(h) for h in cal['histograms']]==cal['fitted']
    assert all(sum(map(sum,h))==408*512*512 for h in cal['histograms'])
    v=read(AUD+'verification.json')
    conf=read(RAW+'complete.json')
    assert conf['seal']==v['seal']==sha(AUD+'seal.json')
    assert not conf['trial'] and conf['tensors']==cal['tensors'] and conf['inputs']==852
    assert conf['source_cut']==[x['threshold'] for x in cal['fitted']]
    assert conf['runner']==cal['runner']==sha('code/csbsr_public.py')
    assert conf['probe']==cal['probe'] and len(conf['probe'])==64
    assert cal['repeated']==dict(observations=6,composed_direct_and_repeated_exact=True,threshold_pixels=6*2*512**2)
    assert conf['parameters']==cal['parameters']==conf['kbpn']+conf['head']
    assert conf['methods']==plan['methods'] and conf['image_method_rows']==3408
    validate_files(v['sources'],False)
    def data(k):
        f='results/stats/csbsr_'+k+'.csv'
        assert sha(f)==v['tables']['csbsr_'+k]
        return list(rows(f))
    cohorts=collections.defaultdict(dict)
    for r in read('results/audit/capture_index.json'):
        k='LSU_test' if r['ds']=='LSU' else 'Concrete400_'+r['original_split']
        cohorts[k][r['id']]=r['group']
    assert set(cohorts)==set(plan['scopes'])
    assert sum(len(g) for g in cohorts.values())==852
    raw={}
    for who,folder,methods in [('author',RAW,plan['methods'])]+[(str(s),'results/acquisition/'+str(s)+'/',plan['controls']) for s in SEEDS]:
        for m in methods:raw[who,m]={}
        f=folder+'images.csv.gz'
        assert f in v['sources']
        for z in rows(f):
            if z['method'] in methods:
                t=raw[who,z['method']]
                assert z['id'] not in t
                t[z['id']]=z
        assert all(len(d)==852 for d in raw.values())
    assert len(raw)==22
    fields='iou dice cldice precision recall boundary_f1 apls connected false_link fp fn utility longest_gap length_error'.split()
    computed={}
    for e in data('systems'):
        s=e['checkpoint'];label=e['scope'];m=e['method'];selection=cohorts[label]
        assert (e['origin']=='public')==(s=='author')
        block=[raw[s,m][k] for k in selection]
        assert all(z['group']==selection[z['id']] for z in block)
        out={f:mean(x[f] for x in block) for f in fields}
        sums=[sum(int(float(x[k])) for x in block) for k in ['tp','fp','fn']]
        tp,fp,fn=sums
        out['micro_iou']=tp/(tp+fp+fn)
        key=(s,label,m)
        assert key not in computed
        computed[key]=out
        for k,a in out.items():maybe(a,e[k])
        assert [int(float(e[k+'_total'])) for k in ('tp','fp','fn')]==sums
        assert len(block)==int(e['n_images']) and len(set(selection.values()))==int(e['groups'])
        assert int(e['missed'])==sum(float(x['tp'])==0 and int(x['area'])>0 for x in block)
        assert int(e['flag'])==sum(float(x['fp'])>0 and int(x['area'])==0 for x in block)
    assert len(computed)==66
    pairs=set()
    for vrow in data('contrasts'):
        a=(vrow['local_seed'],vrow['scope'],vrow['A'])
        b=('author',vrow['scope'],vrow['B'])
        assert (a,b) not in pairs;pairs.add((a,b))
        for k,x in computed[a].items():maybe(minus(x,computed[b][k]),vrow[k])
    assert len(pairs)==216
    means={}
    for z in data('groups'):
        key=tuple(z[k] for k in ('scope','A','B','metric','group'))
        assert key not in means
        means[key]=z['delta']
    families=collections.defaultdict(list)
    for z in data('flips'):
        desc=tuple(z[k] for k in ('scope','A','B','metric'))
        label,a,b,m=desc;items=cohorts[label]
        assert a in ('crackpath','sr_joint') and b in plan['methods'] and m in ('iou','connected','false_link')
        di=collections.defaultdict(list)
        for uid,key in items.items():
            u=[raw[str(s),a][uid][m] for s in SEEDS];w=raw['author',b][uid][m]
            assert all(bool(v)==bool(w) for v in u)
            if w:di[key].append(mean(u)-float(w))
        numbers=[]
        for key in sorted(set(items.values())):
            mu=mean(di[key]);maybe(mu,means.pop((*desc,key)))
            if mu is not None:numbers.append(mu)
        obs=[q for seq in di.values() for q in seq]
        assert len(numbers)==int(z['scene_groups']) and len(obs)==int(z['n_images'])
        maybe(mean(obs),z['image_delta']);maybe(mean(numbers),z['scene_delta'])
        total=int(z['swaps']);extreme=int(z['as_extreme'])
        assert 0<=extreme<=total
        if len(set(items.values()))<=16:
            assert int(z['exact'])==1 and total==2**len(set(items.values()))
            threshold=abs(math.fsum(numbers))-1.e-12
            exact=sum(abs(math.fsum(a*b for a,b in zip(numbers,signs)))>=threshold for signs in itertools.product((-1,1),repeat=len(numbers)))
            assert extreme==exact*(total//(1<<len(numbers)))
            value=extreme/total
        else:
            assert total==99999 and int(z['exact'])==0
            value=(extreme+1)/100000
        maybe(value if numbers else None,z['p_two_sided'])
        families[label].append((value if numbers else 1,z['p_holm'],bool(numbers)))
    assert not means and len(families)==3
    for q in families.values():
        assert len(q)==24
        current=0
        for j,(p,right,valid) in enumerate(sorted(q)):
            current=min(1,max(current,p*(24-j)))
            maybe(current if valid else None,right)
    return dict(checkpoints=1,images=852,methods=4,rows=3408,cells=len(computed),local_differences=len(pairs),flips=sum(map(len,families.values())))
if __name__=='__main__':print(run('--compact' in sys.argv))
