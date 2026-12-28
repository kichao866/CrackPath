"""Independent stdlib replay of the six additional directional tests.
Works with the image tables, three training starts and acquisition metadata.
"""
from journal_verify import read,rows,sha,validate_files,compare
from collections import Counter,defaultdict
import sys,math
SEEDS=(42,3407,2026)
A='results/audit/'
T='results/stats/'
def compare_optional(actual,text):
    if actual is None:assert not text
    else:compare(actual,text)
def run(compact=False):
    if not __debug__:raise RuntimeError('Enable assertions.')
    proof=read(A+'capture_audit.json')
    plan=read('code/capture_plan.json')
    detail=read(A+'capture_download.json')
    screen=read(A+'capture_screen.json')
    index=read(A+'capture_index.json')
    assert proof['seal']==sha(A+'capture_seal.json')
    for file in ['capture_design.json','capture_seal.json']:
        validate_files(read(A+file)['files'],compact)
    assert screen['design']==detail['design']==sha(A+'capture_design.json')
    assert screen['index']==sha(A+'capture_index.json') and screen['archives']==sha(A+'capture_download.json')
    assert detail['lsu_pixels_rechecked']==496 and detail['hanoi_threshold']==127
    assert len(detail['Hanoi']['items'])==379 and len(detail['LSU']['rows'])==496
    assert detail['Hanoi']['md5']=='39c0943e512c47c58ba0c27d2fe8d023'
    assert all(r['split']=='test' for r in detail['LSU']['rows'])
    assert len({r['id'] for r in index})==len({r['rgb_sha256'] for r in index})==len(index)==screen['kept']==875-len(screen['excluded'])
    assert screen['previous']==14078
    assert {r['id'] for r in index}.isdisjoint(screen['excluded'])
    assert set(r['split'] for r in index)=={'external'}
    for k,v in proof['tables'].items():assert sha(T+k+'.csv')==v
    fact={(r['experiment'],r['scope'],r['method'],int(r['seed'])):r for r in rows(T+'capture_seeds.csv')}
    assert len(fact)==proof['seed_rows']
    cohort={r['id']:'LSU_test' if r['ds']=='LSU' else r['ds']+'_'+r['original_split'] for r in index}
    freq=Counter(cohort.values())
    outcomes={}
    nrows=0;cells=0
    for stage,report in proof['stages'].items():
        methods=report['methods']
        assert len(methods)==(24 if stage=='acquisition' else 9)
        for s in SEEDS:
            file='results/'+stage+'/'+str(s)+'/'
            if not compact:
                assert sha(file+'complete.json')==report['input_sha'][str(s)]
                assert read(file+'complete.json')['seal']==proof['seal']
            grouped=defaultdict(Counter)
            seen=set()
            for r in rows(file+'images.csv.gz'):
                uid=r['id'];name=r['method']
                assert name in methods and (uid,name) not in seen and uid in cohort
                seen.add((uid,name))
                d=cohort[uid]
                if stage=='capture_full':assert d=='LSU_test';d='LSU_whole'
                c=grouped[d,name]
                c['n']+=1
                for v in ['tp','fp','fn','tn']:c[v]+=int(r[v])
                for metric,prefix in [('connected','p'),('false_link','n')]:
                    z=[int(r[prefix+i]) for i in ['00','01','10','11']]
                    num=sum(z)
                    if num:
                        val=(z[1]+z[3])/num
                        compare(val,r[metric])
                        c[metric]+=val;c[metric+'_n']+=1
                    else:assert not r[metric]
            assert len(seen)==len(methods)*report['images']
            nrows+=len(seen)
            for (d,name),c in grouped.items():
                ref=fact[stage,d,name,s]
                assert int(ref['n_images'])==c['n']==freq['LSU_test' if d=='LSU_whole' else d]
                vals={'micro_iou':c['tp']/(c['tp']+c['fp']+c['fn'])}
                for metric in ['connected','false_link']:
                    vals[metric]=c[metric]/c[metric+'_n'] if c[metric+'_n'] else None
                for metric,val in vals.items():
                    compare_optional(val,ref[metric]);cells+=1
                outcomes[d,name,s]=vals
    directions=Counter()
    cases=set()
    for row in rows(T+'capture_directions.csv'):
        d,a,b=row['scope'],row['A'],row['B']
        assert d in plan['primary_checks'] and a=='crackpath' and b in ['bicubic','union']
        cases.add((d,a,b))
        changes=[]
        for metric in ['micro_iou','connected','false_link']:
            diffs=[]
            for s in SEEDS:
                x=outcomes[d,a,s][metric];y=outcomes[d,b,s][metric]
                v=x-y if x is not None and y is not None else None
                compare_optional(v,row[metric+'_s'+str(s)])
                diffs.append(v)
            mean=sum(diffs)/3 if None not in diffs else None
            compare_optional(mean,row['delta_'+metric]);changes.append(mean)
        flag='undefined' if None in changes else 'pass' if changes[0]>0 and changes[1]>=0 and changes[2]<=0 else 'fail'
        assert flag==row['direction'],(d,a,b,flag)
        directions[flag]+=1
    assert len(cases)==sum(directions.values())==6 and dict(directions)==proof['directions']
    whole=proof['whole_checks']
    assert whole['replayed_projection']==3*whole['whole_seed_frames']==9*freq['LSU_test']
    assert whole['tiles']<=whole['selected_50']*2<=whole['tiles']+whole['whole_seed_frames']
    return dict(retained=len(index),excluded=len(screen['excluded']),cohort_counts=dict(freq),rows=nrows,cohort_averages=cells,
        tiles=whole['tiles'],selected50=whole['selected_50'],directions=dict(directions))
if __name__=='__main__':print(run('--compact' in sys.argv))
