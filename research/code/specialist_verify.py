"""Small independent transfer audit. Reconstruct effect signs from per-frame integer counts with the standard library."""
from journal_verify import ROOT,read,sha,rows,SEEDS,compare
from collections import defaultdict,Counter
import sys,gzip,csv,math
A='results/audit/specialist/'
P='results/specialist/'
T='results/stats/'
PLAN=read('code/specialist_plan.json')
MODELS=PLAN['models']
KEY=('bicubic','union','crackpath')
COUNTS=A+'paired_counts.csv.gz'
FIELDS='model seed id method tp fp fn p routes n negative'.split()
def subset(source,model,s):
    for t in source:
        if t['method'] not in KEY or t['split'] not in ('test','external') or t['ds']=='PaveCrack1300':continue
        yield (model,s,t['id'],t['method'],int(t['tp']),int(t['fp']),int(t['fn']),
            int(t['p01'])+int(t['p11']),int(t['positive_paths']),int(t['n01'])+int(t['n11']),int(t['negative_paths']))
def all_counts():
    for model in MODELS:
        for s in SEEDS:
            yield from subset(rows(P+model+'/'+str(s)+'/images.csv.gz'),model,s)
def generate_counts():
    p=ROOT/COUNTS
    if p.is_file():return
    tmp=p.with_suffix('.part')
    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=6,newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(FIELDS)
        writer.writerows(all_counts())
    tmp.replace(p)
def files(name,compact):
    for path,h in read(A+name+'.json')['files'].items():
        if compact and (path.startswith(('vendor/','cache/','results/segmentation/')) or path.endswith(('.pt','.pth'))):continue
        assert sha(path)==h,path
def verify_raw(compact):
    files('design',compact);files('program',compact)
    proof=read(A+'summary.json')
    for table,h in proof['tables'].items():assert sha(T+table+'.csv')==h
    assert sha(COUNTS)==proof['counts_sha256']
    parity={(r['model'],int(r['seed'])):r for r in rows(T+'specialist_parity.csv')}
    assert len(parity)==len(MODELS)*len(SEEDS)==12
    for m in MODELS:
        for s in SEEDS:
            q=m+'_'+str(s);files(q,compact)
            fp=P+m+'/'+str(s)+'/'
            old=parity[m,s];meta=read(fp+'complete.json')
            assert meta['seal']==sha(A+q+'.json') and not meta['trial']
            assert meta['seed']==s and meta['model']==m
            assert meta['images']==6327 and meta['image_method_rows']==6327*len(PLAN['methods'])
            assert meta['methods']==PLAN['methods']
            assert sha(fp+'complete.json')==proof['input_sha256'][q]==old['sha256']
            assert int(old['mismatched_images'])==meta['initial_images_changed']
            assert int(old['mismatched_pixels'])==meta['initial_pixels_changed']
            if not compact:
                vals=[int(r['initial_differences']) for r in rows(fp+'decisions.csv.gz')]
                assert len(vals)==6327 and sum(vals)==meta['initial_pixels_changed'] and sum(z>0 for z in vals)==meta['initial_images_changed']
    for k in ('pixels','images'):
        assert sum(int(r['mismatched_'+k]) for r in parity.values())==proof['parity_'+k]
    if not compact:
        for r,rec in zip(all_counts(),rows(COUNTS),strict=True):
            assert list(map(str,r))==[rec[f] for f in FIELDS]
    return proof
def run(compact=False):
    if not __debug__:raise RuntimeError('Assertions required')
    proof=verify_raw(compact)
    idx={r['id']:('ID' if r['split']=='test' else 'OOD') for r in read('data/index/manifest.json') if r['split'] in ('test','external') and r['ds']!='PaveCrack1300'}
    assert len(idx)==4502
    agg=defaultdict(Counter);seen=set()
    for r in rows(COUNTS):
        m=r['model'];s=int(r['seed']);k=r['method'];uid=r['id']
        assert m in MODELS and s in SEEDS and k in KEY and uid in idx
        key=(s,m,k,uid);assert key not in seen
        seen.add(key)
        tp,fp,fn,p,np,n,nn=[int(r[c]) for c in FIELDS[4:]]
        assert 0<=p<=np and 0<=n<=nn and 0<=tp+fp+fn<=512**2
        for scope in (idx[uid],'ALL'):
            t=agg[m,scope,k,s]
            t['tp']+=tp;t['union']+=tp+fp+fn;t['count']+=1
            t['iou']+=tp/(tp+fp+fn) if tp+fp+fn else 1.
            if np:t['connected']+=p/np;t['co']+=1
            if nn:t['false_link']+=n/nn;t['fl']+=1
    assert len(seen)==len(idx)*len(MODELS)*len(KEY)*3
    metrics=['iou','connected','false_link','micro_iou']
    stats={}
    for r in rows(T+'specialist_seeds.csv'):
        k=(r['model'],r['scope'],r['method'],int(r['seed']))
        if r['subset']!='all' or k not in agg:continue
        x=agg[k]
        assert x['count']==int(r['n_images'])
        v=dict(iou=x['iou']/x['count'],connected=x['connected']/x['co'],false_link=x['false_link']/x['fl'],micro_iou=x['tp']/x['union'])
        for f in metrics:compare(v[f],r[f])
        assert k not in stats
        stats[k]=v
    assert len(stats)==len(agg)==108
    signs=Counter();total=0
    for r in rows(T+'specialist_directions.csv'):
        delta={}
        for k in metrics:
            z=[]
            for s in SEEDS:
                a,b=[stats[r['model'],r['scope'],r[u],s][k] for u in ('A','B')]
                z.append(a-b);compare(z[-1],r[k+'_'+str(s)])
            delta[k]=sum(z)/3
            compare(delta[k],r['delta_'+k])
        direction='pass' if delta['iou']>0 and delta['connected']>=0 and delta['false_link']<=0 else 'fail'
        assert r['direction']==direction
        if r['scope']=='ALL':signs[direction]+=1
        total+=1
    assert signs==proof['main_signs'] and total==24
    return dict(transfers=12,main_counts=len(seen),main_directions=dict(signs),raw_rows=6327*len(PLAN['methods'])*12,
        parity_checks=6327*12,changed_images=proof['parity_images'],changed_pixels=proof['parity_pixels'])
if __name__=='__main__':print(run('--compact' in sys.argv))
