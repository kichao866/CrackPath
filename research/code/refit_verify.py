"""Matched refitting audit, with a portable NumPy verification of paired estimates and tests.
Full tree: python code/refit_verify.py --signs
Smaller ZIP: python code/refit_verify.py --compact [--signs]
"""
from journal_verify import ROOT,SEEDS,read,sha,rows
from background_verify import same,subsets
from collections import Counter
import numpy as np
import math,json,sys,hashlib
A='results/audit/refit/'
S='results/stats/refit_'
PLAN=read('code/refit_plan.json')
ARMS=PLAN['pairs'];METHODS=PLAN['masks'];METRICS=PLAN['metrics']
STAGES=PLAN['fit']['stages']
ORDER=[arm+'/'+name for arm in ARMS for name in METHODS]
CONTRASTS={}
for a in ARMS:
    for u,v in PLAN['comparisons']:CONTRASTS[a+'_'+u+'_vs_'+v]={a+'/'+u:1,a+'/'+v:-1}
for m in PLAN['cross']:CONTRASTS['joint_vs_fixed_'+m]={'joint/'+m:1,'fixed/'+m:-1}
for u,v in [('isolated','transfer'),('context','isolated')]:
    CONTRASTS['interaction_'+u+'_vs_'+v]={'joint/'+u:1,'joint/'+v:-1,'fixed/'+u:-1,'fixed/'+v:1}
def verify_files(f,compact):
    for k,h in f.items():
        if compact and not (ROOT/k).exists():
            assert k.endswith(('.npz','.pt','.zst','.gz')),k
        else:assert h==sha(k),k
def lookup(table,key):
    data=list(rows(S+table+'.csv'))
    out={tuple(r[x] for x in key.split()):r for r in data}
    assert len(out)==len(data)
    return out
def starts(s,arm,mode,records,compact):
    root=f'runs/refit/{s}/{arm}/'
    fp=root+mode+'/'
    cfg=read(fp+'config.json')
    assert (cfg['seed'],cfg['arm'],cfg['mode'],cfg['trial'])==(s,arm,mode,False)
    assert cfg['source']==sha(root+'pairs/done.json') and cfg['fit']==PLAN['fit']
    assert cfg['graph_parameters']==260972 and cfg['budget_parameters']==30585
    info=read(fp+'done.json')
    assert info['lock']==cfg['lock']==sha(A+'fit.json')
    verify_files({fp+k:h for k,h in info['files'].items()},compact)
    steps=[json.loads(x) for x in (ROOT/(fp+'records.jsonl')).read_text().splitlines()]
    assert len(steps)==36
    for j,(stage,summary) in enumerate(zip(STAGES,info['stages'],strict=True)):
        rng=np.random.default_rng(s+12347*j);digest=hashlib.sha256()
        n=PLAN['fit']['epochs'][j];rate=PLAN['fit']['rates'][j]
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
def training(compact):
    manifest=read('data/index/manifest.json')
    ids={split:[r['id'] for r in manifest if r['split']==split] for split in ('train','val')}
    trace=lookup('training','seed arm mode stage epoch')
    assert len(trace)==432 and len(ids['train'])==2431 and len(ids['val'])==408
    tally=Counter()
    for s in SEEDS:
        control=set()
        for arm in ARMS:
            root=f'runs/refit/{s}/{arm}/'
            q=root+'pairs/'
            t=read(q+'done.json');timing=read(q+'cost.json')
            assert (t['seed'],t['arm'],t['trial'])==(s,arm,False)
            assert t['lock']==timing['lock']==sha(A+'labels.json') and timing['phase']=='train'
            assert set(timing['ms'])==set(ids['train']+ids['val']) and min(timing['ms'].values())>0
            verify_files({q+k:h for k,h in t['files'].items()},compact)
            for split,u in ids.items():
                total=t['summary'][split]
                assert total['images']==len(u) and sum(map(sum,total['counts']))==total['states']
                tally['subsets_'+split]+=total['subsets'];tally['paths_'+split]+=total['states']
                if not compact:
                    with np.load(ROOT/(q+split+'.npz')) as d:
                        assert u==d['id'].tolist() and total['subsets']==int(np.sum(1<<d['n'].astype('int64')))
                        assert d['state_counts'].sum(0).tolist()==total['counts']
                        assert np.all(np.isfinite(d['alpha'])) and np.all(np.isfinite(d['beta']))
                        assert int(d['n'].sum())==total['nodes'] and int(d['e'].sum())==total['edges']
                        assert total['library']==int(d['s'].sum())
                        p=d['path_table'];assert p.shape==(total['states'],9)
                        a,b,c=p[:,[0,5,6]].T.astype(np.int64)
                        counts=np.zeros((len(u),2,4),int)
                        np.add.at(counts,(a,b,c),1)
                        assert np.array_equal(counts,d['state_counts'])
                        np.testing.assert_allclose(d['labels'][:,5],[timing['ms'][uid] for uid in u],rtol=1.e-6)
            for mode in PLAN['modes']:control.add(starts(s,arm,mode,trace,compact))
            f=root+'completion/'
            rec=read(f+'done.json')
            assert rec['lock']==sha(A+'completion.json') and rec['settings']==PLAN['completion_fit']
            assert (rec['seed'],rec['arm'],rec['trial'],rec['rows'],rec['trees'],rec['features'])==(s,arm,False,2431,128,364)
            assert rec['local']==read(root+'context/done.json')['files']['joint.pt']
            verify_files({f+k:h for k,h in rec['files'].items()},compact)
            for k,w in dict(max_depth=10,min_samples_leaf=16,n_estimators=128,max_features=.5,random_state=s).items():assert rec['parameters'][k]==w
            if not compact:
                from refit_replay import infer
                with np.load(ROOT/(f+'training.npz')) as d:
                    assert ids['train']==d['id'].tolist()
                    u=d['outcomes']
                    z=u[:,1:]-u[:,0,None]
                    z[:,2]-=z[:,0]+z[:,1]
                    np.testing.assert_allclose(z,d['targets'],atol=1.e-13)
                    np.testing.assert_allclose(infer(f+'forest.npz',d['features']),d['predicted'],rtol=2.e-13,atol=2.e-13)
        assert len(control)==1
    assert not trace
    return dict(tally)
def reversals(z,results,check):
    k,m=z.shape;assert m==270
    valid=np.any(np.isfinite(z),axis=0)
    exact=k<=16;n=2**k if exact else 19999
    extreme=np.array([int(r['extreme']) for r in results])
    assert all(int(r['exact'])==int(exact) and int(r['swaps'])==n for r in results)
    assert np.all((extreme>=0)&(extreme<=n))
    if check:
        rng=np.random.default_rng(113197);digest=hashlib.sha256()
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
def verify_raw(x,s,arm,prefix,kind,compact):
    f=prefix+'refit/'+arm+'/'+str(s)+'/'
    u=read(f+'complete.json')
    assert u['prior']==sha(prefix+str(s)+'/complete.json') and u['seal']==sha(A+'seal.json')
    assert u['images']==len(x['id']) and u['image_method_rows']==16*u['images'] and u['methods']==METHODS
    assert (u['arm'],u['seed'],u['trial'],u['acquisition'])==(arm,s,False,kind=='extra')
    if compact:return None
    src=x['values'][:,SEEDS.index(s),ARMS.index(arm)*16:ARMS.index(arm)*16+16,:]
    for count,r in enumerate(rows(f+'images.csv.gz'),1):
        i,j=divmod(count-1,16)
        for field in ('id','ds','group','split'):assert r[field]==x[field][i]
        assert r['method']==METHODS[j]
        for h,name in enumerate(METRICS):same(r[name],src[i,j,h])
    assert count==u['image_method_rows']
    q=list(rows(f+'decisions.csv.gz'))
    assert [v['id'] for v in q]==x['id'].tolist()
    return q
def selection(record,indices,table,scope,arm,s,valid):
    obs=table.pop((scope,arm,str(s)))
    assert int(obs['images'])==int(indices.sum())==int(valid)
    if record is not None:
        d=[record[i] for i in np.flatnonzero(indices)]
        for key in 'all_add all_remove tail_add tail_remove chosen_add chosen_remove selected_context selected_isolated'.split():
            assert sum(int(r[key]) for r in d)==int(obs[key])
        for tag in 'residual_pair residual_linear endpoint_gate'.split():
            counts=Counter(int(r['decision_'+tag]) for r in d)
            for j in range(8):assert int(obs[tag+'_'+str(j)])==counts[j]
    for k in 'residual_pair residual_linear endpoint_gate'.split():
        assert sum(int(obs[k+'_'+str(j)]) for j in range(8))==valid
    return {k:int(obs['selected_'+k])/valid for k in ('isolated','context')}
def evaluate(x,scope,keep,cell,summary,effects,counters,decisions,retest):
    y=x['values'][keep]
    assert y.shape==(int(keep.sum()),3,32,6)
    groups,index=np.unique(x['group'][keep],return_inverse=True)
    ok=np.isfinite(y[:,0,0,:])
    count=ok.sum(0);sums=np.nansum(y,axis=0)
    means=np.divide(sums,count,where=count>0,out=np.full_like(sums,np.nan))
    restored={(arm,s):selection(decisions[arm,s],keep,counters,scope,arm,s,len(y)) for arm in ARMS for s in SEEDS}
    out={}
    for j,item in enumerate(ORDER):
        a,m=item.split('/')
        v=summary.pop((scope,a,m));assert int(v['seed_count'])==3
        freq=np.array([0. if m=='bicubic' else 1. if not m.endswith('50') else restored[a,s]['isolated' if m=='isolated50' else 'context'] for s in SEEDS])
        values=np.column_stack([means[:,j],freq])
        out[a,m]={}
        for k,name in enumerate(METRICS+['restored_fraction']):
            obs=values[:,k];mu=obs.mean();sd=obs.std(ddof=1)
            out[a,m][name]=mu
            h=4.302652729696142*sd/math.sqrt(3)
            for suffix,r in zip(('mean','sd','lo95','hi95'),(mu,sd,mu-h,mu+h)):same(v[name+'_'+suffix],r)
            assert int(v[name+'_n'])==int(np.isfinite(obs).sum())
            for i,s in enumerate(SEEDS):
                z=cell[scope,a,m,str(s)]
                assert int(z['n_images'])==len(y) and int(z['n_groups'])==len(groups)
                same(z[name],obs[i])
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
def run(compact=False,retest=False):
    locks=['design','labels','fit','completion','seal']
    dates=[]
    for step in locks:
        stamp=read(A+step+'.json')
        dates.append(stamp['time_utc'])
        verify_files(stamp['files'],compact)
    assert sorted(dates)==dates
    info=read(A+'analysis.json')
    assert info['seal']==sha(A+'seal.json') and info['helper']==sha('code/refit_verify.py')
    assert info['weights']==CONTRASTS and info['metrics']==METRICS and info['methods']==ORDER
    verify_files(info['sources'],compact);verify_files(info['projections'],False);verify_files(info['tables'],False)
    train=training(compact)
    cells=lookup('seeds','scope arm method seed')
    summary=lookup('summary','scope arm method')
    effects=lookup('effects','scope contrast metric')
    counters=lookup('selection','scope arm seed')
    assert (len(cells),len(summary),len(effects),len(counters))==(1440,480,4050,90)
    proof=read(A+'replay.json')
    assert proof['program']==sha('code/refit_replay.py') and proof['seal']==info['seal'] and len(proof['items'])==12
    proofs={k['folder']:k for k in proof['items']}
    estimates={};images=0;ops=0
    for kind,root,n in [('original','results/joint_sr/',6327),('extra','results/acquisition/',852)]:
        with np.load(ROOT/(A+kind+'.npz')) as d:x={k:d[k] for k in d}
        v=x['values']
        assert v.shape==(n,3,32,6) and len(set(x['id']))==n
        assert np.array_equal(np.isfinite(v),np.broadcast_to(np.isfinite(v[:,:1,:1]),v.shape))
        assert np.array_equal(v[:,:,0],v[:,:,16],equal_nan=True)
        decisions={}
        for arm in ARMS:
            for s in SEEDS:
                f=root+f'refit/{arm}/{s}/'
                decisions[arm,s]=verify_raw(x,s,arm,root,kind,compact)
                pr=proofs.pop(f)
                assert pr['images']==n and pr['controls']==n*4 and pr['gains']==n*7 and pr['outputs']==n*16
                for field,name in [('features','forest_inputs.npz'),('decisions','decisions.csv.gz'),('masks','masks.zst')]:
                    assert info['sources'][f+name]==pr[field]
                paths=read(A+'seal.json')['files']
                assert pr['forest']==paths[f'runs/refit/{s}/{arm}/completion/forest.npz']
                assert pr['control']==paths[root+str(s)+'/mask_index.csv.gz']
                images+=n;ops+=pr['operations']
        for name,keep in subsets(x,kind):
            assert name not in estimates
            estimates[name]=evaluate(x,name,keep,cells,summary,effects,counters,decisions,retest)
    assert len(estimates)==15 and not summary and not effects and not counters and not proofs
    checks=list(rows(S+'direction.csv'))
    assert [r['scope'] for r in checks]==['ALL','Concrete400_validation','LSU_test']
    for r in checks:
        m=estimates[r['scope']]
        def diff(x,y,z):return m['joint',x][z]-m['joint',y][z]
        for tag,metric in [('iou','iou'),('u','utility'),('w','false_link')]:
            for k in (['post'] if tag=='w' else ['post','transfer']):same(r['refit_vs_'+k+'_'+tag],diff('isolated',k,metric))
        same(r['context_delta'],diff('context','isolated','utility'))
        same(r['gate_delta'],diff('endpoint_gate','union','utility'))
        same(r['gate_risk'],diff('endpoint_gate','union','false_link'))
        flag=all(float(r['refit_vs_transfer_'+k])>0 and float(r['refit_vs_post_'+k])>=0 for k in ('iou','u'))
        assert int(r['refit'])==int(flag and float(r['refit_vs_post_w'])<=0)
        assert int(r['context'])==int(float(r['context_delta'])>0)
        assert int(r['completion'])==int(float(r['gate_delta'])>0 and float(r['gate_risk'])<=0)
    return dict(models=12,forests=6,epochs=432,stages=36,contrasts=4050,seed_cells=1440,scopes=15,raw_rows=images*16,
           decisions=images,operations=ops,directions={r['scope']:[int(r[k]) for k in ['refit','context','completion']] for r in checks},**train)
if __name__=='__main__':
    if '--training' in sys.argv:print(training('--compact' in sys.argv))
    else:
        result=run('--compact' in sys.argv,'--signs' in sys.argv)
        value=dict(results=result,analysis=sha(A+'analysis.json'),replay=sha(A+'replay.json'))
        path=ROOT/(A+'validated.json')
        if '--write' in sys.argv:
            assert '--compact' not in sys.argv and '--signs' in sys.argv
            if not path.exists():path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
        if path.exists():assert value==read(A+'validated.json')
        print(result)
