"""Portable audit of image, label, shift and direction summaries. No original photographs required."""
from journal_verify import read,sha,compare,validate_files,rows,SEEDS
from collections import Counter,defaultdict
import sys
STORE='results/audit/optical/'
T='results/stats/optical'
def optional(z,v):
    if z is None:assert v=='',v
    else:compare(z,v)
def ratio(a,b):return a/b if b else None
def scopes(t,r,k):
    uid=t['id']
    positive=int(r['both'])+int(r['coarse_only' if k=='coarser' else 'dense_only'])>0
    yield 'cohort','all'
    yield 'cohort','positive' if positive else 'blank'
    yield 'pair',t['pair']
    yield 'group',t['group']
    if t['tight']:yield 'cohort','tight'
    if int(r['both']) or (int(r['coarse_only']) and int(r['dense_only'])):yield 'cohort','positive_both'
def run(compact=False):
    if not __debug__:raise ValueError('Enable assertions')
    for f in ('plan','geometry_code','before_scoring'):
        validate_files(read(STORE+f+'.json')['files'],compact)
    plan=read('code/optical_plan.json');geo=read(STORE+'geometry.json')
    check=read(STORE+'geometry_check.json');summary=read(STORE+'summary.json');audit=read(STORE+'replay.json')
    assert check['source']==sha(STORE+'geometry.json') and check['checker']==sha('code/optical_checks.py')
    assert summary['seal']==sha(STORE+'before_scoring.json')==audit['seal']
    assert geo['geometry_lock']==sha(STORE+'geometry_code.json')
    windows=geo['images'];N=len(windows)
    assert N==check['sample_size']==summary['windows']==geo['selected_windows']
    assert len({t[k] for k in ('coarse','dense') for t in windows})==2*geo['pairs']==2*check['cardinality']
    assert sum(t['tight'] for t in windows)==geo['tight']
    src={t['id']+'_'+k:(t,k) for t in windows for k in plan['labels']}
    assert len(src)==2*N
    for k,h in summary['tables'].items():assert sha('results/stats/'+k+'.csv')==h
    methods=plan['methods'];snapshots={};evaluated=0;nshifts=0;replayed=0;npath=0
    stats={(x['reference'],x['level'],x['scope'],x['method'],int(x['seed'])):x for x in rows(T+'_seeds.csv')}
    shifts={(x['reference'],x['scope'],x['method'],int(x['dx']),int(x['dy']),int(x['seed'])):x for x in rows(T+'_shift_seeds.csv')}
    agree={(x['reference'],x['level'],x['scope']):x for x in rows(T+'_annotations.csv')}
    assert len(stats)==summary['rows']
    for s in SEEDS:
        folder='results/optical/'+str(s)+'/'
        proof=audit['details'][str(s)]
        assert proof['proof']==sha(STORE+'integrity/'+str(s)+'.json')
        assert proof['replay']==sha(STORE+'recomputed/'+str(s)+'.json')
        assert proof['exact'] and proof['images']==2*N
        for file,h in proof['signature']['raw'].items():
            if compact and file in ('masks.zst','paths.csv.gz','mask_index.csv.gz'):continue
            assert sha(folder+file)==h
        assert sha(folder+'complete.json')==summary['folders'][str(s)]
        meta=read(folder+'complete.json')
        assert not meta['trial'] and meta['seal']==summary['seal'] and meta['methods']==methods
        assert meta['labels']==plan['labels'] and meta['seed']==s
        assert meta['image_method_rows']==proof['rows']==len(src)*len(methods)
        npath+=proof['paths']
        dec={r['id']:r for r in rows(folder+'decisions.csv.gz')}
        assert dec.keys()==src.keys()
        seen=set();overlap=defaultdict(Counter);g=defaultdict(Counter)
        for uid,r in dec.items():
            t,k=src[uid];v=t['id']
            assert r['source']==v and r['group']==t['group'] and r['reference']==k
            assert r['pair']==t['pair'] and int(r['tight'])==int(t['tight'])
            compare(r['scale'],t['measured_scale'])
            labels=(int(r['both']),int(r['coarse_only']),int(r['dense_only']))
            sig=(r['lr_sha256'],r['dense_sha256'],*labels)
            assert snapshots.setdefault(v,sig)==sig
            if s==SEEDS[0]:
                for level,key in scopes(t,r,k):
                    x=overlap[k,level,key];x['n']+=1
                    for q,val in zip(['tp','fp','fn'],labels):x[q]+=val
                    a,b,c=labels
                    x['both_blank']+=int(not (a+b+c))
                    x['both_positive']+=int(a>0 or (b>0 and c>0))
                    x['dense_positive_only']+=int(a+b==0 and c>0)
                    x['coarse_positive_only']+=int(a+c==0 and b>0)
        for key,c in overlap.items():
            q=agree.pop(key)
            for term,val in c.items():assert int(q[term])==val
            optional(ratio(c['tp'],c['tp']+c['fp']+c['fn']),q['micro_iou'])
        for r in rows(folder+'images.csv.gz'):
            uid,m=r['id'],r['method']
            assert m in methods and (uid,m) not in seen
            seen.add((uid,m));t,k=src[uid]
            z=dec[uid]
            assert int(r['tp'])+int(r['fn'])==int(z['both'])+int(z['coarse_only' if k=='coarser' else 'dense_only'])
            for level,key in scopes(t,z,k):
                x=g[k,level,key,m,s];x['n']+=1
                for q in ('tp','fp','fn'):x[q]+=int(r[q])
                for tag,prefix in [('connected','p'),('false_link','n')]:
                    counts=[int(r[prefix+v]) for v in ('00','01','10','11')]
                    a=ratio(counts[1]+counts[3],sum(counts))
                    optional(a,r[tag])
                    if a is not None:x[tag]+=a;x[tag+'_num']+=1
        assert len(seen)==proof['rows'];evaluated+=len(seen)
        for key,x in g.items():
            y=stats[key]
            assert x['n']==int(y['n_images'])
            optional(ratio(x['tp'],x['tp']+x['fp']+x['fn']),y['micro_iou'])
            for tag in ['connected','false_link']:optional(ratio(x[tag],x[tag+'_num']),y[tag])
            replayed+=1
        table=defaultdict(Counter);present=set()
        for r in rows(folder+'shifts.csv.gz'):
            uid,m=r['id'],r['method'];t,k=src[uid]
            dx,dy=int(r['dx']),int(r['dy'])
            assert m in methods+['other_label'] and abs(dx)+abs(dy) in (0,4) and dx*dy==0
            assert (uid,m,dx,dy) not in present
            present.add((uid,m,dx,dy));nshifts+=1
            for level,key in scopes(t,dec[uid],k):
                if level!='cohort':continue
                x=table[k,key,m,dx,dy,s];x['n']+=1
                for q in ('tp','fp','fn'):x[q]+=int(r[q])
        assert len(present)==proof['shifted_rows']==len(src)*5*(len(methods)+1)
        for key,x in table.items():
            y=shifts.pop(key)
            assert x['n']==int(y['n_images'])
            for q in ('tp','fp','fn'):assert x[q]==int(y[q])
            optional(ratio(x['tp'],x['tp']+x['fp']+x['fn']),y['micro_iou'])
    assert replayed==len(stats) and not shifts and not agree
    assert evaluated==audit['rows'] and nshifts==audit['shifted_rows'] and npath==audit['paths']
    contrasts=0
    for r in rows(T+'_delta_seeds.csv'):
        k=(r['reference'],r['level'],r['scope']);s=int(r['seed'])
        a,b=[stats[(*k,r[q],s)] for q in ('A','B')]
        for q in ('micro_iou','connected','false_link','iou','cldice','new_break','fp','fn'):
            u,v=a[q],b[q]
            if not u or not v:assert not r[q]
            else:assert abs(float(r[q])-(float(u)-float(v)))<2e-8*max(1.,abs(float(u)),abs(float(v)))
        contrasts+=1
    assert contrasts*len(methods)==8*len(stats)
    return dict(frame_pairs=geo['pairs'],windows=N,tight=geo['tight'],eligible=geo['eligible_windows'],
        paired_rows=evaluated,shifted_rows=nshifts,paths=npath,seed_cells=replayed,contrasts=contrasts)
if __name__=='__main__':print(run('--compact' in sys.argv))
