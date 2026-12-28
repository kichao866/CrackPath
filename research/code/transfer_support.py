"""Post-hoc accounting of the empty-mask convention in transfer experiments.
All 14 locked conditions and the primary setting are included. No output masks, decisions or cost settings are changed.
python code/transfer_support.py --record       # full archive, project dependencies
python code/transfer_support.py --verify       # review copy, standard library only
"""
from pathlib import Path
from collections import defaultdict
import argparse,csv,gzip,hashlib,json,math,statistics
if not __debug__:raise RuntimeError('Run without -O')
ROOT=Path(__file__).resolve().parents[1]
ST=ROOT/'results/stats'
EVIDENCE=ROOT/'results/audit/transfer_support.json'
IMAGE=ST/'transfer_support_images.csv.gz'
NAME='transfer_support'
SEEDS=[42,3407,2026]
GROUPS=['ALL','ID','S2DS']
METHODS=['bicubic','crackpath']
def rows(fn):
    with (gzip.open if fn.suffix=='.gz' else open)(fn,'rt',encoding='utf8',newline='') as f:yield from csv.DictReader(f)
def sha(f):
    with f.open('rb') as h:
        d=hashlib.sha256()
        for part in iter(lambda:h.read(2**18),b''):d.update(part)
        return d.hexdigest()
def book():
    g={}
    for r in rows(ST/'graph_seeds.csv'):
        a,s,m=r['experiment'],r['scope'],r['method']
        if (a=='repair' or a.startswith('transfer_')) and s in GROUPS and m in METHODS:
            k=(a,s,int(r['seed']),m);assert k not in g
            g[k]=r
    assert len(g)==15*3*3*2
    return g
def label(k):
    return 'main/segformer_x4_plain_real' if k=='repair' else 'transfer/'+k.removeprefix('transfer_')
def near(a,b):
    assert math.isclose(float(a),float(b),rel_tol=2.e-8,abs_tol=2.e-8),(a,b)
def estimates(graph,details):
    for (exp,seed),records in sorted(details.items()):
        assert len(records)==93
        positive=[r for r in records if int(r['area'])>0]
        blank=[r for r in records if int(r['area'])==0]
        assert len(positive)==27 and len(blank)==66
        def pair(r):return int(r['base_fp']),int(r['final_fp'])
        a=[pair(r) for r in blank]
        u=[y for x,y in a if not x and y]
        v=[x for x,y in a if x and not y]
        all0=len(blank)
        win=len(v);lose=len(u)
        for scope in GROUPS:
            raw=[graph[exp,scope,seed,m] for m in METHODS]
            ref,post=raw
            n=int(ref['n_images']);n1=n-all0
            for k,d in zip(['base','final'],raw):
                assert int(d['n_images'])==n and int(d['gt_positive'])==n1
                intact=sum(int(r[k+'_fp'])==0 for r in blank)
                near(float(d['iou']),(float(d['positive_iou'])*n1+intact)/n)
                if scope=='S2DS':
                    def iou(r):
                        tp,fp,fn=[int(r[k+'_'+s]) for s in ('tp','fp','fn')]
                        assert tp+fn==int(r['area'])
                        return tp/(tp+fp+fn) if tp+fp+fn else 1.
                    near(statistics.mean(map(iou,positive)),d['positive_iou'])
                    near(statistics.mean(map(iou,records)),d['iou'])
                    near(sum(int(r[k+'_fp']) for r in records),d['fp_total'])
            def diff(field):return float(post[field])-float(ref[field])
            blank_gain=(win-lose)/all0
            pos_gain=diff('positive_iou')
            pos_part=pos_gain*n1/n;blank_part=(win-lose)/n
            near(pos_part+blank_part,diff('iou'))
            yield dict(experiment=exp,seed=seed,scope=scope,n_images=n,n_positive=n1,n_empty=all0,
                delta_iou=diff('iou'),delta_micro_iou=diff('micro_iou'),delta_positive_iou=pos_gain,
                delta_correct_blank=blank_gain,positive_part=pos_part,blank_part=blank_part,
                prior_flagged=sum(x>0 for x,y in a),final_flagged=sum(y>0 for x,y in a),newly_flagged=lose,
                cleared=win,still_flagged=sum(x>0 and y>0 for x,y in a),still_clear=sum(x==y==0 for x,y in a),
                new_pixels=sum(u),cleared_pixels=sum(v),new_1_to_16=sum(y<=16 for y in u),
                new_17_to_128=sum(16<y<=128 for y in u),new_over_128=sum(y>128 for y in u),
                prior_blank_pixels=sum(x for x,y in a),final_blank_pixels=sum(y for x,y in a),
                delta_flag_rate=-blank_gain,delta_blank_fp=statistics.mean(y-x for x,y in a),
                delta_at_5pct=.95*pos_gain+.05*blank_gain,delta_at_10pct=.90*pos_gain+.10*blank_gain)
def load_details():
    info=json.loads((ROOT/'data/index/manifest.json').read_text(encoding='utf-8'))
    expected={r['id']:r['group'] for r in info if r['ds']=='S2DS' and r['split']=='test'}
    assert len(expected)==93
    out=defaultdict(list);areas={}
    for r in rows(IMAGE):
        uid=r['id'];area=int(r['area'])
        assert expected[uid]==r['group'] and 0<=area<=512*512
        assert areas.setdefault(uid,area)==area
        for k in ['base','final']:
            tp,fp,fn=[int(r[k+'_'+s]) for s in ('tp','fp','fn')]
            assert min(tp,fp,fn)>=0 and tp+fn==area and area+fp<=512**2
        out[r['experiment'],int(r['seed'])].append(r)
    assert len(out)==45 and all({r['id'] for r in a}==set(expected) for a in out.values())
    return out
def make():
    import numpy as np,pandas as pd
    from analysis_tables import load,write,intervals,compare
    from grid_stats import adjust
    graph=book()
    experiments=sorted({k[0] for k in graph})
    assert len(experiments)==15
    evidence=[];tests=[];sources={}
    for exp in experiments:
        source=Path('results')/label(exp)
        for seed in SEEDS:
            f=source/str(seed)/'images.csv.gz'
            sources[f.as_posix()]=sha(ROOT/f)
        v=load(source)
        v=v[v.method.isin(METHODS)&v.ds.ne('PaveCrack1300')].copy()
        assert set(v.ds)=={'S2DS','DeepCrack','CRACK500','SegCODEBRIM','UAV-CrackX','SZCrack'}
        assert len(v)==4502*3*2
        assert (v.tp+v.fn==v.area).all()
        assert ((v.ds=='S2DS')|(v.area>0)).all()
        iou=np.divide(v.tp.to_numpy(),(v.tp+v.fp+v.fn).to_numpy(),out=np.ones(len(v)),where=(v.tp+v.fp+v.fn).to_numpy()>0)
        np.testing.assert_allclose(iou,v.iou,atol=1.e-9,rtol=1.e-9)
        v['positive_iou']=v.iou.where(v.area>0)
        v['flag_rate']=(v.fp>0).astype(float).where(v.area==0)
        v['blank_fp']=v.fp.where(v.area==0)
        t=v[v.ds.eq('S2DS')]
        ix=['seed','id','group','area']
        parts=[t[t.method.eq(m)].set_index(ix)[['tp','fp','fn']].add_prefix(k+'_') for k,m in zip(['base','final'],METHODS)]
        tab=pd.concat(parts,axis=1,verify_integrity=True).sort_index().reset_index()
        assert len(tab)==93*3 and not tab.isna().any().any()
        for k in [f'{p}_{m}' for p in ('base','final') for m in ('tp','fp','fn')]+['area']:
            assert (tab[k].astype(int)==tab[k]).all()
            tab[k]=tab[k].astype(int)
        evidence.append(tab.assign(experiment=exp))
        for scope,w in zip(GROUPS,[v,v[v.split=='test'],t]):
            cols=['positive_iou']+(['flag_rate','blank_fp'] if scope=='S2DS' else [])
            tests.extend(compare(w,'crackpath','bicubic',exp,scope,cols))
    pd.concat(evidence,ignore_index=True).to_csv(IMAGE,index=False,compression=dict(method='gzip',compresslevel=6,mtime=1))
    t=pd.DataFrame(list(estimates(graph,load_details())))
    assert len(t)==135 and len(tests)==75
    write(t,NAME+'_seeds')
    write(intervals(t,groups=['experiment','scope']),NAME+'_summary')
    write(adjust(tests),'paired_'+NAME)
    report=verify(False)
    report['source_sha256']=sources
    report['description']='After the transfer results were available. Descriptive endpoint decomposition. Same original masks and weights. No new threshold or selection.'
    EVIDENCE.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Full inputs and paired statistics',len(sources),len(tests))
def verify(require=True):
    details=load_details()
    expected={(r['experiment'],r['scope'],r['seed']):r for r in estimates(book(),details)}
    actual={}
    for r in rows(ST/'transfer_support_seeds.csv'):
        key=(r['experiment'],r['scope'],int(r['seed']))
        z=expected.pop(key)
        assert set(z)==set(r)
        for k in z:
            if k not in ['scope','experiment']:near(z[k],r[k])
        actual[key]=z
    assert not expected and len(actual)==135
    checks=0
    for r in rows(ST/'paired_transfer_support.csv'):
        k=r['experiment'];s=r['scope'];column='delta_'+r['metric']
        d=[actual[k,s,j][column] for j in SEEDS]
        mean=statistics.mean(d);h=4.302652729696142*statistics.stdev(d)/math.sqrt(3)
        near(mean,r['delta_A_minus_B']);near(mean-h,r['delta_lo95']);near(mean+h,r['delta_hi95'])
        assert int(r['n_complete_images'])==({'S2DS':27,'ID':1388,'ALL':4436}[s] if column=='delta_positive_iou' else 66)
        checks+=1
    assert checks==75
    files=[ST/(k+'.csv') for k in ['transfer_support_seeds','transfer_support_summary','paired_transfer_support','graph_seeds']]+[ROOT/'code/transfer_support.py',IMAGE]
    meta=dict(aliases=sum(len(v) for v in details.values()),settings=15,seeds=len(actual),paired=checks,empty=66,positive=27,
              sha256={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    if require:
        prior=json.loads(EVIDENCE.read_text(encoding='utf-8'))
        for k,v in meta.items():assert prior[k]==v,k
        assert len(prior['source_sha256'])==45
    return meta
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--record',action='store_true');g.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    if a.record:make()
    print('Transfer support verified',verify()['aliases'],'S2DS pairs')
