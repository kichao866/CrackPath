"""Independent, standard-library checks for the full and review packages. No network or GPU.
  python code/review_verify.py
  python code/review_verify.py --paths --json
--paths reads all three primary path streams. It takes longer than the summary pass.
See docs/07 for the raw fields. Masks use one shared path key per distinct image prediction.
"""
import argparse,csv,gzip,hashlib,itertools,json,math,statistics,sys,time
from pathlib import Path
from collections import Counter,defaultdict
if not __debug__:raise RuntimeError('Enable Python assertions. Do not pass -O.')
ROOT=Path(__file__).resolve().parents[1]
MAIN=ROOT/'results/main/segformer_x4_plain_real'
T=ROOT/'results/stats'
SEEDS=(42,3407,2026)
METHODS='bicubic real union closing geometry learned_fusion direct_lr crackpath pair independent no_state no_I matched no_graph plain separate'.split()
ARM='crackpath';BASE='bicubic'
FIVE=['iou','connected','new_break','false_link','utility']
METRICS=FIVE+['dice','cldice','apls']
SETS={'DeepCrack':237,'CRACK500':1124,'S2DS':93,'SZCrack':1407,'SegCODEBRIM':441,'UAV-CrackX':1200}
SLOTS='p00 p01 p10 p11 n00 n01 n10 n11'.split()
POLICY=['budget','random','direct_gain','global_entropy','local_entropy','low_confidence']
QUOTAS=[0,25,50,75,100]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',newline='',encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)
def close(a,b,context,eps=2.e-8):
    if a in (None,'') or b in (None,''):
        assert a in (None,'') and b in (None,''),(context,a,b)
    else:assert math.isclose(float(a),float(b),abs_tol=eps,rel_tol=eps),(context,a,b)
def ratio(a,b):return a/b if b else None
def avg(seq):
    x=[v for v in seq if v is not None]
    return statistics.fmean(x) if x else None
def signed_rank(groups):
    """Two-sided Pratt statistic with mid-ranks, tie variance correction and no continuity correction."""
    a=sorted(groups,key=abs)
    n=len(a);n0=a.count(0)
    if n==n0:return 1.
    w=0.;ties=0.;offset=0
    for magnitude,g in itertools.groupby(a,key=abs):
        members=list(g);size=len(members)
        if magnitude:
            w+=sum(x>0 for x in members)*(offset+(size+1)/2)
            ties+=size**3-size
        offset+=size
    expected=(n*(n+1)-n0*(n0+1))/4.
    variance=(n*(n+1)*(2*n+1)-n0*(n0+1)*(2*n0+1)-ties/2.)/24.
    return math.erfc(abs(w-expected)/math.sqrt(2*variance))
def check_paths(root,mapping,events):
    # Only the two prespecified masks are materialized. Other methods stay in the audit stream.
    observed=defaultdict(dict);count=0
    with gzip.open(root/'paths.csv.gz','rt',newline='') as f:
        src=csv.reader(f);header=next(src)
        assert header[:4]==['id','key','direction','route']
        for r in src:
            count+=1
            uid,key,direction=r[:3]
            if direction!='gt' or uid not in mapping or key not in (BASE,mapping[uid]):continue
            j=int(r[3]);negative=int(r[7]);state=int(r[8]);current=int(r[9])
            assert current==state%2 and negative in (0,1) and 0<=state<4
            assert j not in observed[uid,key]
            observed[uid,key][j]=(r[4],r[5],r[6],negative,state)
    total=0
    for uid,key in mapping.items():
        a=observed[uid,BASE];b=observed[uid,key]
        assert len(a)==len(b) and set(a)==set(b)==set(range(len(a)))
        cells=[0]*8
        for j,item in a.items():
            target=b[j];assert target[:4]==item[:4]
            assert item[4] in (0,3) and item[4]%2==target[4]//2
            cells[target[3]*4+target[4]]+=1
        assert cells==events[uid],(uid,key,cells,events[uid])
        total+=len(a)
    return dict(path_stream_records=count,primary_reference_paths=total)
def collect(seed,eligible,paths):
    root=MAIN/str(seed);v=defaultdict(dict);mapping={};events={};count=0
    for row in rows(root/'images.csv.gz'):
        count+=1
        uid=row['id'];m=row['method']
        if uid not in eligible:continue
        d=eligible[uid]
        assert (row['ds'],row['split'],row['group'])==(d['ds'],d['split'],d['group'])
        assert m in METHODS and uid not in v[m]
        tp,fp,fn,tn=[int(row[z]) for z in ['tp','fp','fn','tn']]
        assert tp+fp+fn+tn==512**2 and min(tp,fp,fn,tn)>=0
        close(row['iou'],tp/(tp+fp+fn) if tp+fp+fn else 1.,(uid,'iou'))
        close(row['dice'],2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,(uid,'dice'))
        cells=[int(row[k]) for k in SLOTS];pp=sum(cells[:4]);nn=sum(cells[4:])
        assert int(row['positive_paths'])==pp and int(row['negative_paths'])==nn
        close(row['connected'],ratio(cells[1]+cells[3],pp),(uid,'connected'))
        close(row['false_link'],ratio(cells[5]+cells[7],nn),(uid,'false_link'))
        close(row['new_break'],ratio(cells[2],cells[2]+cells[3]),(uid,'new_break'))
        utility=sum(float(row[k] or 0)*w for k,w in zip(['dice','iou','connected','covered','false_link'],[.45,.15,.25,.15,-.2]))
        close(utility,row['utility'],(uid,'utility'))
        if m==BASE:assert row['path_key']==BASE and cells[1]==cells[2]==cells[5]==cells[6]==0
        if m==ARM:mapping[uid]=row['path_key'];events[uid]=cells
        v[m][uid]=tuple(float(row[k]) if row[k] else None for k in METRICS)
    assert count==101232 and all(set(v[k])==set(eligible) for k in METHODS)
    summary={r['method']:r for r in rows(T/'graph_seeds.csv') if r['experiment']=='repair' and r['scope']=='ALL' and int(r['seed'])==seed}
    for m in METHODS:
        assert int(summary[m]['n_images'])==4502 and int(summary[m]['n_groups'])==1536
        for j,k in enumerate(METRICS):close(avg(x[j] for x in v[m].values()),summary[m][k],(seed,k,m))
    info=dict(seed=seed,all_image_records=count,primary_method_records=len(eligible)*len(METHODS))
    if paths:info.update(check_paths(root,mapping,events))
    info.update(check_budgets(root,eligible,v,mapping,seed))
    diffs={}
    for uid in eligible:
        diffs[uid]=tuple(a-b if a is not None and b is not None else None for a,b in zip(v[ARM][uid],v[BASE][uid]))
    return info,diffs
def check_budgets(root,eligible,v,mapping,seed):
    grouped=defaultdict(list);selectors={}
    for r in rows(root/'decisions.csv.gz'):
        uid=r['id']
        if uid not in eligible:continue
        assert uid not in selectors
        grouped[r['ds']].append(uid);selectors[uid]={m:float(r[m]) for m in POLICY}
    assert set(selectors)==set(eligible) and {k:len(v) for k,v in grouped.items()}==SETS
    ranks={}
    for policy in POLICY:
        for group in grouped.values():
            for j,uid in enumerate(sorted(group,key=lambda u:(-selectors[u][policy],u))):ranks[uid,policy]=j
    values=defaultdict(list);seen=set()
    for r in rows(root/'allocation.csv.gz'):
        uid=r['id'];policy=r['policy'];q=int(r['budget'])
        if r['experiment']!='policies' or uid not in eligible:continue
        assert policy in POLICY and q in QUOTAS and (uid,policy,q) not in seen
        seen.add((uid,policy,q))
        n=SETS[eligible[uid]['ds']]
        restored=ranks[uid,policy]<(n*q+50)//100
        name=ARM if restored else BASE
        assert name==r['used_method'] and int(r['restored'])==restored,(uid,policy,q)
        assert r['chosen_path_key']==(mapping[uid] if restored else BASE)
        values[policy,q].append(v[name][uid])
    assert len(seen)==len(eligible)*30
    ref={(r['method'],int(r['budget'])):r for r in rows(T/'budget_seeds.csv') if r['experiment']=='policies' and r['scope']=='ALL' and int(r['seed'])==seed}
    assert len(values)==len(ref)==30
    for k,z in values.items():
        for j,metric in enumerate(METRICS):close(avg(y[j] for y in z),ref[k][metric],(seed,k,metric))
    return dict(checked_allocations=len(seen))
def report(paths):
    plan=read(ROOT/'code/analysis_plan.json')['primary']
    assert plan['metrics']==FIVE and plan['method']==ARM and plan['reference']==BASE
    records=read(ROOT/'data/index/manifest.json')
    eligible={r['id']:r for r in records if r['ds'] in SETS and r['split'] in ('test','external')}
    assert Counter(r['ds'] for r in eligible.values())==SETS
    test_groups={r['group'] for r in eligible.values()}
    assert len(test_groups)==1536 and test_groups.isdisjoint({r['group'] for r in records if r['split'] in ('train','val','dev')})
    audits=[];runs=[]
    for s in SEEDS:
        checks,changes=collect(s,eligible,paths)
        audits.append(checks);runs.append(changes)
    family=[r for r in rows(T/'paired_graph.csv') if r['experiment']=='repair' and r['scope']=='ALL' and r['p_paired_group_wilcoxon']]
    paired={r['metric']:r for r in family if r['A']==ARM and r['B']==BASE}
    prev=0.
    for idx,r in enumerate(sorted(family,key=lambda r:float(r['p_paired_group_wilcoxon']))):
        pv=min(1.,(len(family)-idx)*float(r['p_paired_group_wilcoxon']))
        prev=max(pv,prev)
        assert math.isclose(prev,float(r['p_holm']),rel_tol=2.e-8,abs_tol=1.e-290)
    contrasts={}
    for j,k in enumerate(METRICS):
        ds=[avg(t[j] for t in arm.values()) for arm in runs]
        mean=statistics.fmean(ds);sd=statistics.stdev(ds);se=sd/math.sqrt(3)
        lo,hi=mean-4.30265272975*se,mean+4.30265272975*se
        t=mean/se;seed_p=1-abs(t)/math.sqrt(t*t+2.)
        row=paired[k]
        for value,tag in [(mean,'delta_A_minus_B'),(lo,'delta_lo95'),(hi,'delta_hi95'),(seed_p,'p_paired_seed_t')]:close(value,row[tag],tag)
        g=defaultdict(list)
        for uid,r in eligible.items():
            triplet=[x[uid][j] for x in runs]
            if None not in triplet:g[r['group']].append(statistics.fmean(triplet))
        assert len(g)==int(row['n_original_groups']) and sum(map(len,g.values()))==int(row['n_complete_images'])
        group_values=list(map(statistics.fmean,g.values()))
        close(statistics.fmean(group_values),row['group_mean_delta'],'group mean')
        p=signed_rank(group_values)
        # Decimal parsing and summation order can split exact rank ties in exported tables.
        reference=float(row['p_paired_group_wilcoxon'])
        assert math.isclose(p,reference,rel_tol=1.e-5,abs_tol=1.e-290),(k,p,reference)
        contrasts[k]=dict(delta=mean,seed_sd=sd,ci95=[lo,hi],paired_seed_p=seed_p,original_groups=len(g),
             independent_pratt_p=p,reported_pratt_p=reference,holm=float(row['p_holm']))
    return dict(method=ARM,reference=BASE,images=len(eligible),groups=len(test_groups),registered_metrics=FIVE,
        records=audits,holm_family=len(family),differences=contrasts)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--paths',action='store_true');parser.add_argument('--json',action='store_true')
    parser.add_argument('--save-audit',action='store_true',help='record full replay in a new study')
    args=parser.parse_args()
    if args.save_audit and not args.paths:parser.error('--save-audit requires --paths')
    result=report(args.paths)
    if args.save_audit:
        target=ROOT/'results/audit/review_primary.json'
        if target.exists():
            assert read(target)==result,'An existing audit differs. Use a clean study directory.'
        else:target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if args.json:print(json.dumps(result,indent=2,allow_nan=False))
    else:
        print('Verified',result['images'],'images,',result['groups'],'scene groups,',len(SEEDS),'seeds.')
        for d in result['records']:print(d)
        print('Paired differences, fractions except utility. Intervals use the three training seeds.')
        for k,d in result['differences'].items():
            print(f"{k:14} {d['delta']:+.6f} [{d['ci95'][0]:+.6f}, {d['ci95'][1]:+.6f}]  adjusted p={d['holm']:.4g}")
