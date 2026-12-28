"""Portable audit of the matched restoration study, all-component counts and utility sensitivity.
Usage: python code/journal_verify.py [--compact] [--main]
"""
from pathlib import Path
import sys,json,math,csv,gzip,hashlib
from collections import Counter,defaultdict
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
SEEDS=(42,3407,2026)
A='results/audit/'
T='results/stats/'
F='runs/journal/'
MAIN='results/main/segformer_x4_plain_real/'
def read(file):
    return json.loads((ROOT/file).read_text(encoding='utf-8'))
def rows(file):
    path=ROOT/file
    with (gzip.open if filename_is_gzip(file) else open)(path,'rt',encoding='utf-8-sig',newline='') as fi:
        yield from csv.DictReader(fi)
def filename_is_gzip(f):return str(f).endswith('.gz')
@lru_cache(None)
def sha(file):
    p=ROOT/file
    assert p.resolve().is_relative_to(ROOT) and p.is_file(),file
    result=hashlib.sha256()
    with p.open('rb') as f:
        while part:=f.read(4*2**20):result.update(part)
    return result.hexdigest()
def compare(x,y):assert math.isclose(float(x),float(y),abs_tol=1.e-8,rel_tol=1.e-8),(x,y)
def validate_files(files,compact):
    found=0
    for file,h in files.items():
        if not (ROOT/file).exists() and compact:
            assert (file.endswith(('.pt','.pth','.zst','.npz')) or file.startswith('results/joint_sr/')),file
            continue
        assert sha(file)==h,file
        found+=1
    return found
def components(arm,compact):
    proof=read(A+'component_check.json')
    assert proof['enumerated']==4096 and proof['random']==1000 and proof['constructed']==5 and proof['status']=='passed'
    assert proof['program']==sha(F+'topology.json')
    fields=['gt','pred','gt_holes','pred_holes','missed','extra','merged','matched','split_components',
        'unmatched_gt','unmatched_pred','component_error','hole_error','association_error','count_agrees_bad_match']
    levels={1:'_1',3:'_3'}
    results={};count=0
    for s in SEEDS:
        name=A+'component_'+arm+'_'+str(s)
        spec=read(name+'.json')
        assert spec['program']==proof['program'] and spec['seed']==s and sha(name+'.csv.gz')==spec['sha256']
        validate_files(spec['files'],compact)
        seen=set()
        for r in rows(name+'.csv.gz'):
            method=r['method'];key=(method,r['id'])
            assert method in spec['methods'] and key not in seen and int(r['seed'])==s
            seen.add(key)
            if r['ds']=='PaveCrack1300':continue
            n={k:int(r[k]) for k in fields[:4]}
            g,h=n['gt'],n['pred']
            assert int(r['tp'])<=min(int(r['area']),int(r['pred_area']))
            old=None
            for t,suffix in levels.items():
                values={k[:-2]:int(r[k]) for k in r if k.endswith(suffix)}
                paired=values['matched']
                assert 0<=paired<=min(g-values['missed'],h-values['extra'])
                assert 0<=values['split']<=values['split_excess']==values['edges']-g+values['missed']
                assert 0<=values['merged']<=values['merge_excess']==values['edges']-h+values['extra']
                if old is not None:assert old['matched']>=paired and old['edges']>=values['edges']
                old=values
                values.update(n,unmatched_gt=g-paired,unmatched_pred=h-paired,split_components=values['split'],
                    component_error=abs(g-h),hole_error=abs(n['gt_holes']-n['pred_holes']),
                    association_error=g+h-2*paired,count_agrees_bad_match=int(g==h and g>paired))
                results.setdefault((method,t,s),Counter()).update({k:values[k] for k in fields})
        assert len(seen)==spec['rows']==5801*len(spec['methods'])
        count+=len(seen)
    recomputed=0
    for r in rows(T+'component_'+arm+'_seeds.csv'):
        if r['scope']!='ALL':continue
        key=(r['method'],int(r['support']),int(r['seed']))
        if arm=='joint' and r['method'] in ('bicubic','crackpath'):continue
        q=results.pop(key)
        assert int(r['n_images'])==4502
        for f in fields:compare(q[f]/4502,r[f]);recomputed+=1
    assert not results
    return dict(component_rows=count,pooled_values=recomputed)
def event_check():
    spec=read(A+'event_cost.json')
    assert spec['plan']==sha(F+'topology.json') and spec['seed_resamples']==spec['stratified_group_draws']==10000
    assert sha(spec['group_counts'])==spec['group_sha256']
    for k,h in spec['outputs'].items():assert sha(T+k+'.csv')==h
    # Independently reproduce the per-100-image estimands from the archived primary table.
    plan=read('code/journal_plan.json')['decision']
    names=plan['comparators']+['crackpath']
    cols=['p01','p10','n01','n10','positive_paths','negative_paths']
    values=defaultdict(Counter)
    sums=defaultdict(Counter)
    for s in SEEDS:
        for r in rows(MAIN+str(s)+'/images.csv.gz'):
            if r['method'] not in names or r['split'] not in ('external','test') or r['ds']=='PaveCrack1300':continue
            k=(r['ds'],r['group'],s,r['method'])
            data={c:int(r[c]) for c in cols}
            values[k].update(data)
            for scope in ['ALL',r['ds'],'ID' if r['split']=='test' else 'OOD']:
                sums[scope,r['method']].update(data,n=1)
    assert len(values)==1536*3*len(names)
    for r in rows(spec['group_counts']):
        expected=values.pop((r['ds'],r['group'],int(r['seed']),r['method']))
        for k in cols:assert expected[k]==int(r[k])
    assert not values
    checked=0
    for r in rows(T+'event_cost.csv'):
        if r['weight']!='image':continue
        a,b=(sums[r['scope'],r[q]] for q in ('A','B'))
        assert a['n']==b['n']==3*int(r['n_images'])
        def score(row):
            return row['p01']-float(r['break_cost'])*row['p10']-float(r['false_cost'])*(row['n01']-row['n10'])
        compare((score(a)-score(b))*100/a['n'],r['net_per100'])
        assert int(r['valid_draws'])==plan['draws'] and float(r['lo95'])<=float(r['hi95'])
        checked+=1
    assert checked==9*len(plan['comparators'])*len(plan['false_costs'])*len(plan['break_costs'])
    return dict(group_totals=1536*3*len(names),event_costs=checked,draws=plan['draws'])
def joint(compact):
    proof=read(A+'joint_sr.json')
    assert proof['seal']==sha(F+'seal.json') and proof['matched_epochs']==18 and proof['mask_ids']==6327*3
    assert proof['full_mask_count']==6327*9*3 and proof['binary_union_checks']==6327*3*2
    for k,h in proof['tables'].items():assert sha(T+k+'.csv')==h
    calibration={(int(r['seed']),r['arm']):r for r in rows(T+'joint_sr_calibration.csv')}
    assert len(calibration)==6
    for s in SEEDS:
        checks=[]
        for arm in ['fixed','joint']:
            home=F+arm+'/'+str(s)+'/'
            d=read(home+'done.json')
            c=read(home+'config.json')
            assert c['lock']==sha(F+'joint.json')
            assert c['data_id']==read('runs/segformer/'+str(s)+'/config.json')['data_id']
            trace=[json.loads(z) for z in (ROOT/home/'epochs.jsonl').read_text(encoding='utf8').splitlines()]
            assert len(trace)==6
            checks.append([(v['order'],v['augmented_lr']) for v in trace])
            v=max(trace,key=lambda v:v['val_iou'])
            t=calibration[s,arm]
            assert (float(t['restorer_l2'])>0)==(arm=='joint') and float(t['segmentation_l2'])>0
            for k in ['epoch','thr','fp_cut','val_iou','val_tp','val_fp','val_fn','fp_goal','fp_matched','fp_iou']:compare(v[k],t[k])
            assert d['best_epoch']==v['epoch'] and d['best']==v['val_iou']
            if not compact:
                assert d['sha256']==sha(home+'best.pt') and d['histogram']==sha(home+'hist.npz')
                q=read('results/joint_sr/'+str(s)+'/complete.json')
                assert q['seal']==proof['seal'] and q[arm]['val_hist_check'] and q[arm]['thr']==v['thr']
        assert checks[0]==checks[1]
    return dict(fits=6,paired_epochs=18,rows=proof['full_mask_count'])
def run(compact=False,main_only=False):
    if not __debug__:raise RuntimeError('Python assertions must be enabled.')
    report={}
    for lock in ['plan','topology']+([] if main_only else ['joint','seal']):
        d=read(F+lock+'.json');report[lock+'_hashes']=validate_files(d['files'],compact)
    report.update(primary_components=components('main',compact),route_cost=event_check())
    if not main_only:report.update(end_to_end=joint(compact),joint_components=components('joint',compact))
    return report
if __name__=='__main__':print(json.dumps(run('--compact' in sys.argv,'--main' in sys.argv),indent=2))
