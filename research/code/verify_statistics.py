"""Read-only statistical audit for the full and small archives (standard library).

Checks matching *_seeds.csv and *_summary.csv files, missing metrics, SD and Student intervals;
replays Holm from exported unadjusted p-values; verifies paired-seed effect records when
the three individual differences are available. This does not infer missing independent sites.
Use --record when building a new study, not when auditing a released package.
"""
from pathlib import Path
from collections import defaultdict,Counter
import math,csv,json,hashlib,itertools,argparse,sys
ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'results/stats'
RECORD=ROOT/'results/audit/statistical_checks.json'
SEEDS={42,3407,2026}
STUDENT={2:12.706204736432095,3:4.302652729696142}
PACK=['_mean','_sd','_lo95','_hi95','_n']
def check(ok,*reason):
    if not ok:raise ValueError(reason)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(2**19):h.update(b)
    return h.hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        g=csv.DictReader(f)
        hdr=g.fieldnames
        check(hdr and len(set(hdr))==len(hdr),p)
        for i,row in enumerate(g,2):
            check(None not in row and None not in row.values(),p,i)
            yield row
def optional(s):
    if s is None or s.lower().strip() in ('','na','nan'):return None
    v=float(s)
    check(math.isfinite(v),'nonfinite',s)
    return v
def describe(v):
    n=len(v)
    if not n:return [None,None,None,None,0]
    mu=math.fsum(v)/n
    if n<2:return [mu,None,None,None,1]
    sd=math.sqrt(math.fsum((x-mu)**2 for x in v)/(n-1))
    h=STUDENT[n]*sd/math.sqrt(n)
    return [mu,sd,mu-h,mu+h,n]
def roughly(a,b,scale):
    if a is None or b is None:return a==b
    # The seed rows and summaries are each rounded separately to 10 significant digits.
    return abs(a-b)<=max(5e-12,2e-8*max(abs(a),abs(b),scale))
def check_long(f,seeds):
    data=defaultdict(dict)
    for row in read(seeds):
        group=(row['scope'],row['method'],row['images'],row['groups'])
        s=int(row['seed'])
        check(s in SEEDS and s not in data[group],seeds,s)
        data[group][s]=row
    checked=set()
    for r in read(f):
        group=(r['scope'],r['method'],r['images'],r['groups'])
        attr=r['metric']
        check(group in data and (group,attr) not in checked and len(data[group])==3,group)
        values=[float(data[group][s][attr]) for s in SEEDS]
        check(all(math.isfinite(x) for x in values),attr)
        for col,want in zip(('mean','sd','lo95','hi95'),describe(values)[:4]):
            check(roughly(float(r[col]),want,max(map(abs,values))),group,attr,col,r[col],want)
        checked.add((group,attr))
    expected={(group,key) for group,d in data.items() for key in d[42] if key not in ('scope','method','images','groups','seed')}
    check(checked==expected,f)
    return dict(seed_rows=len(data)*3,summaries=len(data),summary_metrics=len(checked),defined_n_3=len(checked))
def pairing(f,seeds):
    if f.name=='inspection_summary.csv':return check_long(f,seeds)
    first=next(read(f))
    fields=list(first)
    check('seed_count' in first,f)
    groups=fields[:fields.index('seed_count')]
    data=fields[len(groups)+1:]
    if f.name=='system_cost_summary.csv':
        check(data.pop()=='complete_triplet',f)
    if f.name=='runtime_contrasts_summary.csv':
        check(data[-2:]==['p_paired_seed_t','p_holm'],f)
        data=data[:-2]
    check(len(data)>0 and len(data)%5==0,f,len(data))
    targets=[s[:-len('_mean')] for s in data[:len(data)//5]]
    check(data==[q+suffix for suffix in PACK for q in targets],f,targets[:3])
    by=defaultdict(dict)
    key=lambda row:tuple(row[q] for q in groups)
    excluded=0
    for row in read(seeds):
        if f.name=='equal_cost_summary.csv' and row['matched']!='True':
            check(row['matched']=='False' and not row['iou'],f,row)
            excluded+=1;continue
        k=key(row);s=int(row['seed'])
        check(s in SEEDS and s not in by[k],seeds,k,s)
        by[k][s]=row
    result=Counter()
    for row in read(f):
        k=key(row)
        check(k in by,f,k)
        records=by.pop(k)
        size=len(records)
        check(int(row['seed_count'])==size,f,k)
        result['seed_rows']+=size;result['summaries']+=1
        if 'complete_triplet' in row:check(row['complete_triplet']==str(size==3),f,k)
        if size!=3:result['summary_under_three']+=1
        for t in targets:
            vals=[a for x in records.values() if (a:=optional(x[t])) is not None]
            reference=describe(vals)
            result['summary_metrics']+=1
            result['defined_n_'+str(len(vals))]+=1
            scale=max((abs(x) for x in vals),default=0.)
            for suffix,y in zip(PACK,reference):
                x=optional(row[t+suffix])
                ok=x==y if suffix=='_n' else roughly(x,y,scale)
                # Only these diagnostic aggregates retain float32 from operation_stats.py.
                # Count any comparisons that need the roundoff of a float32 sum/divide.
                if not ok and f.name=='local_utility_summary.csv' and t in {'raw_restoration','deployed','pair','independent'}:
                    if suffix in {'_mean','_lo95','_hi95'} and x is not None and y is not None:
                        ok=abs(x-y)<=3*2.**-24*max(scale,abs(x),abs(y))
                        if ok:result['float32_roundoff']+=1
                check(ok,f.name,k,t,suffix,vals,x,y)
    check(not by,f.name,'unmatched groups',len(by))
    check(result['summaries']>0,f)
    if excluded:result['unattainable_settings']=excluded
    if f.name=='runtime_contrasts_summary.csv':
        result.update(verify_holm(list(read(f)),'p_holm',['bs'],'p_paired_seed_t'))
    return dict(result)
def verify_holm(entries,field,group_keys,pvalue='p_paired_group_wilcoxon'):
    groups=defaultdict(list)
    for d in entries:
        p=optional(d[pvalue]);adj=optional(d[field])
        if p is None:
            check(adj is None,'unadjusted missing',field,d.get('metric'));continue
        check(0<=p<=1 and adj is not None and 0<=adj<=1,field,p,adj)
        groups[tuple(d[k] for k in group_keys)].append((p,adj))
    for key,raw in groups.items():
        prev=0.
        for j,(p,adj) in enumerate(sorted(raw)):
            prev=max(prev,min(1.,(len(raw)-j)*p))
            check(math.isclose(prev,adj,rel_tol=3e-8,abs_tol=1.e-300),field,key,prev,adj,p)
    return {field+'_families':len(groups),field+'_values':sum(map(len,groups.values()))}
def effects(rows):
    count=Counter()
    cols=next((c for c in (['delta_'+str(s) for s in sorted(SEEDS)],['delta_seed_'+str(s) for s in sorted(SEEDS)])
                         if set(c)<=set(rows[0])),None)
    if not cols:return {}
    for row in rows:
        raw=[float(row[c]) for c in cols]
        mu,sd,a,b,n=describe(raw)
        scale=max(map(abs,raw))
        for field,z in [('delta_A_minus_B',mu),('delta_sd',sd),('delta_lo95',a),('delta_hi95',b)]:
            check(roughly(optional(row[field]),z,scale),field,z,row[field],raw)
        count['paired_intervals']+=1
        p=next((optional(row[k]) for k in ['p_paired_seed_t','p_seed_t','seed_t_p'] if k in row),None)
        if p is not None:
            check(0<=p<=1,p)
            if sd<=max(1.e-12,scale*1.e-8):
                count['near_constant_not_retested']+=1
            else:
                # Exact two-sided Student t probability for two degrees of freedom.
                u=abs(mu)*math.sqrt(3)/sd
                v=math.hypot(u,math.sqrt(2))
                ans=(2/v)/(v+u)
                check(abs(ans-p)<=1.e-8,'paired seed p',raw,p,ans)
                count['paired_seed_p']+=1
        if 'sign_flip_p' in row and optional(row['sign_flip_p']) is not None:
            # For exported, rounded values only, allow either ordering at a numerical tie.
            q=optional(row['sign_flip_p'])
            tol=max(1.e-11,1.e-8*scale)
            ds=[abs(math.fsum(k*x for k,x in zip(w,raw)))-abs(math.fsum(raw))
                for w in itertools.product([-1,1],repeat=3)]
            lo=sum(z>tol for z in ds)/8;hi=sum(z>=-tol for z in ds)/8
            check(lo<=q<=hi and (q*8).is_integer(),'flip p',raw,q,lo,hi)
            count['sign_flip_bounds']+=1
    return dict(count)
def paired(f):
    rows=list(read(f))
    check(rows,f)
    h=rows[0]
    result=effects(rows)
    if set(['experiment','scope','p_holm','p_paired_group_wilcoxon'])<=set(h):
        fields=['scope'] if f.name=='paired_coherent_fixed.csv' else ['experiment','scope']
        result.update(verify_holm(rows,'p_holm',fields))
        if 'p_holm_all_settings' in h:
            field='p_holm_all_settings'
            check(all(optional(r[field]) is None for r in rows if r['scope']!='ALL'),f,field)
            result.update(verify_holm([r for r in rows if r['scope']=='ALL'],field,['scope']))
        if 'p_holm_over_conditions' in h:
            result.update(verify_holm(rows,'p_holm_over_conditions',['scope']))
    if f.name=='paired_variant_runtime.csv':
        result.update(verify_holm(rows,'p_holm',['budget'],'p_seed_t'))
    return result
def audit():
    files={};tests={};overall=Counter()
    for f in sorted(DIRECTORY.glob('*_summary.csv')):
        seeds=f.with_name(f.name[:-12]+'_seeds.csv')
        if not seeds.exists():continue
        tests[f.name]=q=pairing(f,seeds)
        for p in [f,seeds]:files[p.name]=digest(p)
        overall.update(q);overall['summary_tables']+=1
    for f in sorted([*DIRECTORY.glob('paired_*.csv'),*DIRECTORY.glob('expanded_tests_*.csv')]):
        try:q=paired(f)
        except Exception as e:raise RuntimeError(f.name) from e
        if q:
            tests[f.name]=q
            files[f.name]=digest(f);overall.update(q);overall['paired_tables']+=1
    check(overall['summary_metrics']>0 and overall['p_holm_values']>0,'expected summary/paired files')
    return dict(tests=tests,sha256=files,counts=dict(overall),program=digest(Path(__file__)))
if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument('--record',action='store_true')
    args=c.parse_args()
    report=audit()
    if RECORD.exists():check(json.loads(RECORD.read_text(encoding='utf-8'))==report,'record differs')
    elif args.record:RECORD.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print('Statistical checks passed')
    print(json.dumps(report['counts'],indent=2,sort_keys=True))
