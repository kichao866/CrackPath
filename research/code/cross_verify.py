"""Independent check of the grouped split, supervision provenance, training, quota decisions and contrasts.
The compact mode needs just the nested archive and NumPy. --signs repeats all random draws.
"""
from journal_verify import ROOT,SEEDS,read,sha,rows
from background_verify import same
from integral_verify import partition
from itertools import product
from collections import Counter,defaultdict
import math,sys,hashlib,json
import numpy as np
A='results/audit/cross/'
S='results/stats/cross_'
B='runs/cross/'
PLAN=read('code/cross_plan.json')
ARMS=PLAN['arms'];MODES=PLAN['targets'];METRICS=PLAN['metrics'];STAGES=PLAN['training']['stages']
KEYS=[a+'_'+m for a in ARMS for m in MODES]
STYLES=['graph','independent','half']
ORDER=['bicubic','union','crackpath']+[a+'_'+w for a in KEYS for w in STYLES]
CONTRASTS={}
for left,right in (('held','seen'),('held','full'),('seen','full')):
    for v in MODES:
        for act in STYLES:
            suf='_'+v+'_'+act
            CONTRASTS[left+'_vs_'+right+suf]={left+suf:1,right+suf:-1}
for p in ARMS:
    for a in STYLES:
        CONTRASTS['context_vs_isolated_'+p+'_'+a]={p+'_context_'+a:1,p+'_isolated_'+a:-1}
for v in MODES:
    CONTRASTS['interaction_'+v]={k+'_'+v+'_'+g:(1 if (k=='held')==(g=='graph') else -1)
                for k in ('held','seen') for g in STYLES[:2]}
for k in KEYS:
    for b in ORDER[:3]:
        CONTRASTS[k+'_graph_vs_'+b]={k+'_graph':1,b:-1}
def verify_files(files,compact):
    for f,h in files.items():
        if compact and not (ROOT/f).exists():
            assert f.endswith(('.pt','.pth','.bin','.npz','.zst','.csv.gz')) or (f.startswith('weights/') and f.endswith('config.json')) or f.endswith('cost_ms.json'),f
            assert not f.endswith(('facts.npz','decisions.csv.gz')),f
        else:assert h==sha(f),f
def lookup(table,key):
    data=list(rows(S+table+'.csv'))
    out={tuple(r[x] for x in key.split()):r for r in data}
    assert len(out)==len(data)
    return out
def starts(s,arm,mode,records,compact):
    root=f'runs/cross/data/{s}/'
    fp=f'runs/cross/heads/{s}/{arm}/{mode}/'
    cfg=read(fp+'config.json')
    assert (cfg['seed'],cfg['arm'],cfg['mode'],cfg['trial'])==(s,arm,mode,False)
    assert cfg['source']==sha(root+arm+'/done.json') and cfg['validation']==sha(root+'validation/done.json') and cfg['fit']==PLAN['training']
    assert cfg['graph_parameters']==260972 and cfg['budget_parameters']==30585
    info=read(fp+'done.json')
    assert info['lock']==cfg['lock']==sha(A+'fit.json')
    verify_files({fp+k:h for k,h in info['files'].items()},compact)
    steps=[json.loads(x) for x in (ROOT/(fp+'records.jsonl')).read_text().splitlines()]
    assert len(steps)==36
    for j,(stage,summary) in enumerate(zip(STAGES,info['stages'],strict=True)):
        rng=np.random.default_rng(s+12347*j);digest=hashlib.sha256()
        n=PLAN['training']['epochs'][j];rate=PLAN['training']['rates'][j]
        assert (stage,n)==(summary['stage'],summary['epochs'])
        seq=[x for x in steps if x['stage']==stage]
        assert len(seq)==n
        score=float('inf');winner=None
        for ep,e in enumerate(seq,1):
            digest.update(rng.permutation(2431).astype('<i4').tobytes())
            row=records.pop((str(s),arm,mode,stage,str(ep)))
            assert ep==e['epoch'] and e['steps']==152 and e['order']==digest.hexdigest()==row['order']
            same(e['lr'],rate*(.12+.88*.5*(1+math.cos(math.pi*(ep-1)/n))))
            assert ('half_actual' in e)==(j!=0) and math.isfinite(e['train_loss'])
            key=e['val_loss']-(0 if j==1 else 3.5*e['mean_actual'])-2.*e.get('half_actual',0.)
            same(e['key'],key)
            if key<score:winner=ep;score=key
            assert winner==e['best_epoch'] and int(row['selected'])==int(summary['selected']==ep)
            for k,val in e.items():
                if k not in ('order','stage'):same(val,row[k])
        assert winner==summary['selected'] and summary['order']==digest.hexdigest()
        same(score,summary['key'])
    return tuple(cfg['starts'])

def facts(path):
    with np.load(ROOT/(path+'facts.npz'),allow_pickle=False) as f:return dict(f)
def validate_folds(compact):
    meta=read(A+'splits.json')
    idx=meta['fold']
    manifest=read('data/index/manifest.json')
    train=[r for r in manifest if r['split']=='train']
    val=[r for r in manifest if r['split']=='val']
    assert len(idx)==len(train)==2431 and len(val)==408
    assert set(idx)=={r['id'] for r in train}
    groups={}
    for v in train:
        k=idx[v['id']]
        assert groups.setdefault(v['group'],k)==k
    assert not groups.keys()&{r['group'] for r in manifest if r['split']!='train'}
    assert [sum(x==k for x in idx.values()) for k in range(3)]==meta['sizes']==[811,811,809]
    assert [sum(x==k for x in groups.values()) for k in range(3)]==meta['groups']==[241,241,240]
    for ds,sizes in meta['domains'].items():
        assert [sum(r['ds']==ds and idx[r['id']]==k for r in train) for k in range(3)]==sizes
    for k,s in product(range(3),SEEDS):
        path=B+f'source{k}/{s}/'
        q=read(path+'config.json');d=read(path+'done.json')
        assert q['base_seal']==sha(A+'base.json') and q['split_hash']==sha(A+'splits.json')
        assert q['seed']==s and q['fold_excluded']==k and q['model']=='segformer' and not q['init'] and not q['smoke']
        assert (q['input'],q['view'],q['optimizer'],q['encoder_lr'],q['decoder_lr'],q['precision'],q['batch_size'],q['accumulation'])==(512,'bicubic','AdamW',.00006,.0006,'AMP-bfloat16',4,4)
        assert d['n_train']==q['ntrain']==len(train)-meta['sizes'][k] and d['n_val']==q['nval']==408
        records=[(v['id'],v['rgb_sha256'],v['binary_sha256']) for v in train+val if idx.get(v['id'])!=k]
        assert hashlib.sha256(json.dumps(records).encode()).hexdigest()==q['data_id']
        hist=[json.loads(x) for x in (ROOT/path/'epochs.jsonl').read_text().splitlines()]
        assert len(hist)==d['epochs']==q['epochs']==16
        best=max(hist,key=lambda x:x['val_iou'])
        assert best['epoch']==d['best_epoch'] and best['val_iou']==d['best']
        for j,line in enumerate(hist,1):
            assert j==line['epoch'] and 13<=line['thr']<=243
            same(line['val_iou'],line['val_tp']/(line['val_tp']+line['val_fp']+line['val_fn']))
    return idx,train,val
def check_opportunity(d,mask,rec):
    x={k:v[mask] for k,v in d.items()}
    assert len(x['id'])==int(rec['images'])
    assert np.all((x['n']>=0)&(x['n']<=14)) and np.all(x['maxgain']>=0)
    for name,key in [('nodes','n'),('edges','e'),('sets','s'),('positive','positive'),('negative','negative')]:
        assert int(rec[name])==x[key].sum()
    for name,key,i in [('base_u','before',0),('base_iou','before',1),('restored_u','after',0),('restored_iou','after',1)]:
        same(rec[name],x[key][:,i].astype(float).mean())
    same(rec['possible'],(x['maxgain']>0).mean());same(rec['maxgain'],x['maxgain'].astype(float).mean())
    for typ,q in zip('pn',x['states'].sum(0),strict=True):
        for j,v in enumerate(q):assert int(rec[typ+format(j,'02b')])==v
        for j,field in enumerate(('repair_rate','break_rate') if typ=='p' else ('false_rate','removal_rate'),1):
            same(rec[field],float(q[j])/q.sum() if q.sum() else None)
def training(opp,compact):
    idx,train,val=validate_folds(compact)
    records=lookup('training','seed arm mode stage epoch')
    assert len(records)==648
    total=Counter(folds=3,scene_groups=722,source_networks=9,source_epochs=144,heads=18,head_epochs=648)
    locks=read(A+'labels.json')['files']
    for s in SEEDS:
        cost=None
        for k in ARMS+['validation']:
            isval=k=='validation';split='val' if isval else 'train'
            root=B+f'data/{s}/{k}/'
            record=read(root+'done.json');d=facts(root)
            assert record['lock']==sha(A+'labels.json') and record['seed']==s and not record['trial'] and record['arm']==k
            verify_files({root+f:h for f,h in record['files'].items()},compact)
            items=val if isval else train
            assert d['id'].tolist()==[v['id'] for v in items]
            if k in ['full','validation']:
                expected=read(A+'design.json')['files'][f'runs/graph_data/{s}/{split}.npz']
                assert record['original']==expected and (d['source']==-1).all()
            else:
                folds=np.array([idx[i] for i in d['id']])
                assert np.all(d['source']==(folds+int(k=='seen'))%3)
                for j in range(3):
                    net=record['networks'][str(j)]
                    path=B+f'source{j}/{s}/'
                    assert net['root']==path[:-1] and net['model']==locks[path+'best.pt']
                    ep=read(path+'done.json')['best_epoch'];assert net['epoch']==ep
                    logs=(ROOT/path/'epochs.jsonl').read_text().splitlines()
                    thr=json.loads(logs[ep-1])['thr']
                    assert net['threshold']==thr and (d['thr'][d['source']==j]==thr).all()
            if not isval:
                if cost is not None:assert np.array_equal(cost,d['cost'])
                else:cost=d['cost']
            summary=record['summary']
            assert int(np.sum(1<<d['n'].astype('i8')))==summary['subsets'] and summary['states']==d['states'].sum()
            assert d['s'].sum()==summary['library'] and summary['images']==len(items)
            total.update(examples=len(items),subsets=summary['subsets'],states=summary['states'],checks=summary['direct_checks'])
            check_opportunity(d,slice(None),opp.pop(('validation' if isval else 'training',str(s),k)))
            if not compact:
                with np.load(ROOT/(root+split+'.npz')) as z:
                    for col in ('id','n','e','s'):assert np.array_equal(z[col],d[col])
                    assert np.array_equal(d['states'],z['state_counts']) and np.array_equal(d['cost'],z['labels'][:,5])
                    a=z['path_table']
                    assert len(a)==d['states'].sum()
                    count=np.zeros_like(d['states'])
                    np.add.at(count,(a[:,0].astype(int),a[:,5].astype(int),a[:,6].astype(int)),1)
                    assert np.array_equal(count,d['states'])
                    u=z['rewards'][:,:,0]
                    best=np.where(np.arange(u.shape[1])<d['s'][:,None],u,-np.inf).max(1)
                    assert np.array_equal(best-u[:,0],d['maxgain'])
                    if k in ('full','validation'):
                        with np.load(ROOT/f'runs/graph_data/{s}/{split}.npz') as src:
                            for field in src.files:assert src[field].tobytes()==z[field].tobytes()
        assert len({starts(s,a,m,records,compact) for a,m in product(ARMS,MODES)})==1
    assert not records
    return dict(total)
def reversals(z,results,check):
    k,m=z.shape;assert m==282
    valid=np.any(np.isfinite(z),axis=0)
    exact=k<=16;n=2**k if exact else 19999
    extreme=np.array([int(r['extreme']) for r in results])
    assert all(int(r['exact'])==int(exact) and int(r['swaps'])==n for r in results)
    assert np.all((extreme>=0)&(extreme<=n))
    if check:
        rng=np.random.default_rng(172932);digest=hashlib.sha256()
        value=np.nan_to_num(z)
        reference=np.abs(value.sum(0))-1.e-11*np.maximum(1.,np.abs(value).sum(0))
        actual=np.zeros(m,np.int64)
        for lo in range(0,n,1024):
            num=min(1024,n-lo)
            if exact:b=((np.arange(lo,lo+num)[:,None]&(1<<np.arange(k)))>0).astype(np.int8)
            else:b=rng.integers(0,2,size=(num,k),dtype=np.int8)
            digest.update(np.packbits(b,bitorder='little').tobytes())
            samples=2.*(b.astype('float64')@value)-value.sum(0)
            actual+=(np.abs(samples)>=reference).sum(axis=0)
        assert all(r['bitstream']==digest.hexdigest() for r in results)
        assert np.array_equal(actual,extreme),(np.where(actual!=extreme),k)
    p=(extreme+int(not exact))/(n+int(not exact))
    p[~valid]=1.
    peak=0.
    for j,i in enumerate(np.argsort(p)):
        peak=max(peak,min(1.,(m-j)*p[i]))
        same(p[i] if valid[i] else None,results[i]['p_two_sided'])
        same(peak if valid[i] else None,results[i]['p_holm'])
def raw(root,x,i,compact):
    items=list(rows(root+'decisions.csv.gz'))
    ids=x['id'];v=x['values'][:,i]
    assert [r['id'] for r in items]==ids.tolist()
    assert [r['group'] for r in items]==x['group'].tolist()
    rec=read(root+'complete.json')
    assert rec['methods']==ORDER and rec['images']==len(ids) and rec['mask_checks']==4*len(ids)
    assert not rec['trial'] and rec['seal']==sha(A+'seal.json') and rec['seed']==SEEDS[i]
    blocks=defaultdict(list)
    for j,r in enumerate(items):
        blocks[r['stratum']].append(j)
        for k in ['crackpath']+[a+'_'+b for a,b in product(KEYS,STYLES[:2])]:
            assert 0<=int(r['bits_'+k])<1<<int(r['n'])
    dec={}
    for k in KEYS:
        keep=np.zeros(len(ids),bool)
        for indices in blocks.values():
            order=sorted(indices,key=lambda h:(-float(items[h]['rank_'+k]),items[h]['id']))
            keep[order[:(len(order)+1)//2]]=True
            assert [int(items[j]['order_'+k]) for j in order]==list(range(len(order)))
        assert np.array_equal([int(q['selected_'+k]) for q in items],keep)
        expected=np.where(keep[:,None],v[:,ORDER.index(k+'_graph')],v[:,0])
        assert np.array_equal(expected,v[:,ORDER.index(k+'_half')],equal_nan=True)
        dec[k]=keep
    if not compact:
        it=rows(root+'images.csv.gz')
        for j,uid in enumerate(ids):
            for h,k in enumerate(ORDER):
                r=next(it)
                assert r['id']==uid and r['method']==k
                for n,name in enumerate(METRICS):same(r[name],v[j,h,n])
        assert next(it,None) is None
    return dec
def evaluate(x,scope,keep,cell,summary,effects,decisions,retest):
    y=x['values'][keep]
    assert y.shape==(int(keep.sum()),3,21,6)
    groups,index=np.unique(x['group'][keep],return_inverse=True)
    ok=np.isfinite(y[:,0,0,:])
    count=ok.sum(0);sums=np.nansum(y,axis=0)
    means=np.divide(sums,count,where=count>0,out=np.full_like(sums,np.nan))
    out={}
    for j,m in enumerate(ORDER):
        v=summary.pop((scope,m));assert int(v['seed_count'])==3
        freq=np.array([0. if m=='bicubic' else 1. if not m.endswith('_half') else z[m[:-5]][keep].mean() for z in decisions])
        values=np.column_stack([means[:,j],freq])
        out[m]={}
        # Each seed row holds all seven checked columns. Consume the row once per
        # method, then compare each column without discarding the other six.
        triplet=[cell.pop((scope,m,str(s))) for s in SEEDS]
        for z in triplet:
            assert int(z['n_images'])==len(y) and int(z['n_groups'])==len(groups)
        for k,name in enumerate(METRICS+['restored_fraction']):
            obs=values[:,k];mu=obs.mean();sd=obs.std(ddof=1)
            out[m][name]=mu
            h=4.302652729696142*sd/math.sqrt(3)
            for suffix,r in zip(('mean','sd','lo95','hi95'),(mu,sd,mu-h,mu+h)):same(v[name+'_'+suffix],r)
            assert int(v[name+'_n'])==int(np.isfinite(obs).sum())
            for i,z in enumerate(triplet):same(z[name],obs[i])
    rows0=[];columns=[]
    for typ,coefs in CONTRASTS.items():
        dif=sum(y[:,:,ORDER.index(name)]*c for name,c in coefs.items())
        for k,name in enumerate(METRICS):
            t=effects.pop((scope,typ,name))
            valid=ok[:,k]
            d=dif[valid,:,k]
            g=index[valid]
            n=np.bincount(g,minlength=len(groups))
            u=np.bincount(g,weights=d.mean(1),minlength=len(groups))
            m=np.divide(u,n,out=np.full(len(groups),np.nan),where=n>0)
            assert (len(groups),np.count_nonzero(n),len(g))==(int(t['groups_drawn']),int(t['groups']),int(t['images']))
            if len(d):
                w=d.mean(0);sd=w.std(ddof=1);mu=w.mean()
                h=4.302652729696142*sd/math.sqrt(3)
                for s,v in zip(SEEDS,w):same(t['seed_'+str(s)],v)
                for col,v in zip(('delta','sd','lo95','hi95','scene_delta'),(mu,sd,mu-h,mu+h,m[n>0].mean())):same(t[col],v)
            else:assert not t['delta']
            rows0.append(t);columns.append(m)
    reversals(np.stack(columns,axis=1),rows0,retest)
    return out

def run(compact=False,retest=False,write=False):
    dates=[]
    for k in ['design','base','labels','fit','seal']:
        data=read(A+k+'.json')
        dates.append(data['time_utc']);verify_files(data['files'],compact)
    assert sorted(dates)==dates
    meta=read(A+'analysis.json')
    assert meta['seal']==sha(A+'seal.json') and meta['methods']==ORDER and meta['fields']==METRICS
    assert meta['contrasts']==CONTRASTS and len(CONTRASTS)==47
    verify_files(meta['sources'],compact);verify_files(meta['matrices'],False);verify_files(meta['tables'],False)
    opp=lookup('opportunity','scope seed source')
    assert len(opp)==57
    counts=training(opp,compact)
    cells=lookup('seeds','scope method seed')
    summary=lookup('summary','scope method')
    tests=lookup('effects','scope contrast metric')
    assert (len(cells),len(summary),len(tests))==(945,315,4230)
    out={};total=0
    for flag in [False,True]:
        file='extra' if flag else 'original'
        with np.load(ROOT/(A+file+'.npz')) as z:x=dict(z)
        w=x['values']
        assert w.shape==((852 if flag else 6327),3,21,6)
        assert np.all(np.isfinite(w)==np.isfinite(w[:,:1,:1]))
        total+=len(w)*3
        sections=partition(flag,x)
        prefix='results/'+('acquisition/' if flag else '')+'cross/'
        decisions=[]
        for i,s in enumerate(SEEDS):
            root=prefix+str(s)+'/'
            decisions.append(raw(root,x,i,compact))
            f=facts(root)
            assert np.array_equal(f['id'],x['id'])
            for label,sel in sections.items():check_opportunity(f,sel,opp.pop((label,str(s),'deployment')))
        for label,sel in sections.items():
            mask=np.zeros(len(w),bool);mask[sel]=True
            out[label]=evaluate(x,label,mask,cells,summary,tests,decisions,retest)
    assert total==21537 and not any([tests,cells,summary,opp])
    checks=list(rows(S+'checks.csv'))
    assert len(checks)==6
    for r in checks:
        block=out[r['scope']];mode=r['mode']
        dif={k:block['held_'+mode+'_graph'][k]-block['seen_'+mode+'_graph'][k] for k in METRICS}
        for k,z in dif.items():same(r[k],z)
        ok=dif['iou']>0 and dif['utility']>0 and dif['connected']>=0 and dif['false_link']<=0
        assert (r['passes']=='True')==ok
        def gain(a):return block[a+'_'+mode+'_graph']['utility']-block[a+'_'+mode+'_independent']['utility']
        same(r['held_gain'],gain('held'));same(r['seen_gain'],gain('seen'))
        same(r['net_gain'],gain('held')-gain('seen'))
        assert (r['interaction']=='True')==(gain('held')>max(0,gain('seen')))
    counts.update(seed_cells=945,summary_cells=315,contrasts=4230,opportunity=57,raw_rows=total*21,allocations=total*6,controls=total*4)
    record=dict(results=counts,analysis=sha(A+'analysis.json'),helper=sha('code/cross_verify.py'))
    if write:
        assert retest and not compact
        p=ROOT/(A+'verified.json');tmp=p.with_suffix('.part')
        tmp.write_text(json.dumps(record,indent=2),encoding='utf8');tmp.replace(p)
    else:assert record==read(A+'verified.json')
    return counts
if __name__=='__main__':
    if '--sources' in sys.argv:
        ids,train,val=validate_folds('--compact' in sys.argv);print(len(ids),len(train),len(val))
    elif '--training' in sys.argv:
        print(training(lookup('opportunity','scope seed source'),'--compact' in sys.argv))
    else:print(run('--compact' in sys.argv,'--signs' in sys.argv,'--write' in sys.argv))
