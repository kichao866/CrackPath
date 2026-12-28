"""Rebuild route envelopes and image-to-seed totals from the archived bits using Python 3.11."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,gzip,hashlib,json,argparse
ROOT=Path(__file__).resolve().parents[1]
LOC='results/audit/negative/'
REF='results/audit/certified/'
def sha(p):
    with (ROOT/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(k):return json.loads((ROOT/k).read_text(encoding='utf-8'))
def source(path):
    with (gzip.open if path.endswith('.gz') else open)(ROOT/path,'rt',newline='',encoding='utf-8') as f:
        yield from csv.DictReader(f)
def scopes(x):
    if x['split']=='val':return ['source_val']
    if x['split']=='dev':return ['CFD']
    if x['ds']=='PaveCrack1300':return [x['ds']]
    if x['ds'] in ('LSU','Concrete400'):return [x['ds']+'_'+x['original_split']]
    return [x['ds'],'ID' if x['split']=='test' else 'OOD','ALL']
def verify(compact=False):
    assert __debug__
    r=get(LOC+'checks.json')
    def match(items,partial=False):
        for k,value in items.items():
            if partial and not (ROOT/k).exists():continue
            assert sha(k)==value,k
    assert sha(LOC+'implementation.json')==r['seal']
    assert sha(LOC+'unit.json')==r['unit']
    u=get(LOC+'unit.json');tests=sum(q['ordered_pairs'] for q in u['exhaustive'])
    assert u['random_cases']==144 and tests==5242880
    assert u['random_infeasible']>0 and u['example']
    match(r['files']);match(r['tables'])
    match({'code/'+k:h for k,h in r['helpers'].items()})
    for k in ['design','implementation']:match(get(LOC+k+'.json')['files'])
    arms=list(get('code/certified_plan.json')['arms'])
    tab=defaultdict(Counter)
    rows=paths=forbidden=0
    for prefix in ('original','extra'):
        ids=[x for x in get('data/index/manifest.json' if prefix=='original' else 'results/audit/capture_index.json') if x['split']!='train']
        assert len(ids)==(6327 if prefix=='original' else 852)
        for seed in ('42','3407','2026'):
            name=prefix+'_'+seed
            rec=get(LOC+name+'.json')
            match(rec['sources'],compact)
            f=LOC+name+'.csv.gz'
            assert rec['seal']==r['seal'] and rec['table']==sha(f)
            assert rec['images']==len(ids) and str(rec['seed'])==seed
            for doc,raw,t in zip(ids,source(f),source(REF+name+'.csv.gz'),strict=True):
                rows+=1
                for k in ('id','ds','split','group'):assert doc[k]==raw[k]==t[k]
                x={k:int(v) for k,v in raw.items() if k not in doc}
                for k in ('base_area','extra_area','P','N','near_start','common_start','near_bound','common_bound'):
                    assert x[k]==int(t[k])
                assert x['base_area']+x['q_added']<=512*512 and 0<=x['extra_area']<=x['q_added']
                counts={k:x[k] for k in ('base_area','extra_area','q_added','cp_added','disc_added','cp_forbidden','disc_forbidden','P','N')}
                for key in ('cp','disc'):assert 0<=x[key+'_forbidden']<=x[key+'_added']
                forbidden+=x['cp_forbidden']
                gate=x['gate'];paths+=x['P']
                assert 0<=gate<(1<<x['P'])
                counts.update(images=1,eligible_distance=gate.bit_count())
                assert not x['common_q']&~x['loose']
                for tag,key in [('near','loose'),('common','common_q')]:
                    start=x[tag+'_start'];contact=int(t[tag+'_eligible'])
                    assert contact==x[tag+'_contact']
                    cap=x[key]&(~gate|contact);weak=x[key]&(~gate|int(t['common_eligible']))
                    assert cap==x[tag+'_ceiling'] and not cap&~weak
                    if tag=='near':assert weak==x['near_common_only']
                    assert not start&~cap and not start&~contact and not cap&~x[key]
                    q=x[tag+'_union_certified']
                    assert not (q&~cap or q&~x[tag+'_bound'] or start&~q)
                    counts[tag+'_lost']=x['P']-start.bit_count()
                    for kind,code in [('observed',q),('strong',x[tag+'_bound']),('q',x[key]),('common_veto',weak),('ceiling',cap)]:
                        assert 0<=code<(1<<x['P']) and not start&~code
                        counts[tag+'_'+kind]=(code^start).bit_count()
                    assert max(int(t[tag+'_'+k]) for k in arms)<=counts[tag+'_observed']<=sum(int(t[tag+'_'+k]) for k in arms)
                for which in scopes(doc):tab[seed,which].update(counts)
    assert len(tab)==45 and rows==21537
    count=0
    for x in source('results/stats/negative_seeds.csv'):
        key=x.pop('seed'),x.pop('scope')
        got={k:int(v) for k,v in x.items()}
        assert dict(tab.pop(key))==got,key
        count+=1
    assert not tab and count==45
    return dict(image_seeds=rows,positive_routes=paths,seed_records=count,exhaustive_pairs=tests,cp_additions_outside=forbidden)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--compact',action='store_true')
    print(json.dumps(verify(p.parse_args().compact)))
