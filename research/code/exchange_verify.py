"""Portable reconstruction of selected margins, sign decisions, eligibility and directional checks."""
from journal_verify import rows,read,sha,validate_files,compare
from collections import defaultdict,Counter
import math,sys,statistics
F='results/audit/exchange/'
T='results/stats/'
SEEDS=[42,3407,2026]
def scope(r,cohorts):
    if r['id'] in cohorts:return [cohorts[r['id']]]
    if r['split']=='val':return ['source_val']
    if r['split']=='dev':return ['CFD']
    if r['ds']=='PaveCrack1300':return [r['ds']]
    return [r['ds'],'ALL','ID' if r['split']=='test' else 'OOD']
def conditional(x,y):return x/y if y else None
def check_metrics(x,v):
    if x is None:assert not v
    else:compare(x,v)
def load_plans(f,names):
    seen={}
    for r in rows(f+'decisions.csv.gz'):
        n=int(r['n_nodes']);total=1<<n
        assert 0<=n<=14 and total==int(r['enumerated']) and r['id'] not in seen
        a,b,c=[[int(x) for x in r[name].split()] for name in ('signed','gain','prob')]
        assert len(a)==len(b)==len(c)==n
        assert all(abs(i)>=max(abs(j),abs(k),1000) and i%1000==0 for i,j,k in zip(a,b,c))
        assert int(r['both_count'])<=int(r['estimated_count'])<total
        assert int(r['both_count'])<int(r['partition_count'])<=total
        p={}
        for m in names[3:]:
            bits=int(r['bits_'+m])
            assert 0<=bits<total
            signed,net,naive=[sum(x[i] for i in range(n) if bits>>i&1) for x in (a,b,c)]
            relation=int(r[m+'_relation'])
            assert net==int(r[m+'_B']) and signed==int(r[m+'_D'])
            if m not in ['no_partition','crackpath']:assert relation==1
            if bits and m not in ('no_balance','crackpath'):
                assert (naive if m=='probability' else net)>abs(signed)
            if m=='no_balance' and bits:assert net>0
            if m=='filter':
                cp,good,margin,_=p['crackpath']
                assert bits==(cp if good and margin>0 else 0)
            p[m]=bits,relation,net-abs(signed),signed//1000
        assert (p['exchange'][0]!=0)==(int(r['both_count'])>0)
        assert (p['no_partition'][0]!=0)==(int(r['estimated_count'])>0)
        assert p['exchange'][2]>=max(p['filter'][2],p['rerank'][2])
        assert p['no_partition'][2]>=p['exchange'][2]
        seen[r['id']]=p
    return seen
def run(compact=False):
    assert __debug__
    proof=read(F+'proof.json')
    for k in ['design','algorithm','extra']:validate_files(read(F+k+'.json')['files'],compact)
    validate_files(proof['files'],compact)
    cfg=read('code/exchange_plan.json');names=list(cfg['methods'])
    cohorts={r['id']:r['ds']+'_'+r['original_split'] for r in read('results/audit/capture_index.json')}
    checks=0;counts=defaultdict(Counter)
    for root in ['results/exchange/','results/acquisition/exchange/']:
        for s in SEEDS:
            path=root+str(s)+'/'
            meta=read(path+'complete.json')
            assert not meta['trial'] and meta['methods']==names and meta['seed']==s
            assert meta['seal']==sha(F+('extra' if meta['extra'] else 'algorithm')+'.json')
            plans=load_plans(path,names)
            assert len(plans)==meta['images']
            stream=iter(rows(path+'images.csv.gz'))
            for uid,decisions in plans.items():
                for name in names:
                    r=next(stream)
                    assert r['id']==uid and r['method']==name
                    tp,fp,fn=[int(r[k]) for k in ('tp','fp','fn')]
                    val=tp/(tp+fp+fn) if tp+fp+fn else 1.
                    compare(val,r['iou'])
                    if name=='bicubic':pre_tp,pre_fp=tp,fp
                    changed=int(r['path_key']!='bicubic')
                    if name in decisions:
                        bits,relation,margin,shift=decisions[name]
                        assert bool(bits)==bool(changed) and shift==tp+fp-pre_tp-pre_fp
                    pass_counts=tp>=pre_tp and fp<=pre_fp
                    routes=int(r['p10'])==int(r['n01'])==0
                    for label in scope(r,cohorts):
                        cnt=counts[s,label,name]
                        cnt['n']+=1;cnt['tp']+=tp;cnt['fp']+=fp;cnt['fn']+=fn
                        cnt['iou']+=val;cnt['changed']+=changed
                        cnt['count_violations']+=int(not pass_counts)
                        cnt['route_violations']+=int(not routes)
                        cnt['nontrivial']+=int(changed and pass_counts and routes)
                        for key,prefix in [('connected','p'),('false_link','n')]:
                            z=[int(r[prefix+v]) for v in ['00','01','10','11']]
                            if sum(z):
                                cnt[key]+=(z[1]+z[3])/sum(z);cnt[key+'_n']+=1
                    checks+=1
            assert next(stream,None) is None
    reconstructed={}
    for r in rows(T+'exchange_seeds.csv'):
        key=int(r['seed']),r['scope'],r['method']
        c=counts.pop(key)
        assert int(r['n_images'])==c['n'] and c['n']>0
        for k in ['nontrivial','changed','route_violations','count_violations']:assert int(r[k])==c[k]
        values={k:conditional(c[k],c[k+'_n']) for k in ('connected','false_link')}
        values.update(micro_iou=conditional(c['tp'],c['tp']+c['fp']+c['fn']),iou=c['iou']/c['n'],fp=c['fp']/c['n'],
            fn=c['fn']/c['n'],improving=c['nontrivial']/c['n'])
        for k,v in values.items():check_metrics(v,r[k])
        reconstructed[key]=values
    assert not counts and len(reconstructed)==450
    seen=set();judgments=Counter()
    for r in rows(T+'exchange_directions.csv'):
        d,a,b=r['scope'],r['A'],r['B']
        assert (d,b) not in seen and d in cfg['cohorts'] and a=='exchange' and b in ['bicubic','crackpath']
        seen.add((d,b));delta={}
        for k in ['micro_iou','connected','false_link','iou','fp','fn','improving']:
            z=[(reconstructed[s,d,a][k],reconstructed[s,d,b][k]) for s in SEEDS]
            delta[k]=None if any(v is None for pair in z for v in pair) else statistics.mean(x-y for x,y in z)
            check_metrics(delta[k],r[k])
        if any(delta[k] is None for k in ['micro_iou','connected','false_link']):flag='inconclusive'
        else:flag='pass' if delta['micro_iou']>0 and delta['connected']>=0 and delta['false_link']<=0 else 'fail'
        assert flag==r['status'];judgments[flag]+=1
    assert len(seen)==14 and checks==sum(proof['rows'].values())==(6327+len(cohorts))*3*len(names)
    return dict(outcomes=checks,seed_rows=len(reconstructed),directions=dict(judgments),sha=sha(F+'proof.json'))
if __name__=='__main__':print(run('--compact' in sys.argv))
