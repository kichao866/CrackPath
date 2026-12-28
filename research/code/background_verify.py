"""Background supervision audit. Only NumPy is required beyond the standard library.
The review ZIP uses aligned per-image cubes. The full check cross-matches every cube cell to its raw row.
"""
from journal_verify import ROOT,rows,read,sha,validate_files,SEEDS
from pathlib import Path
import sys,hashlib,math,json
import numpy as np
A='results/audit/background/'
B='runs/background/'
S='results/stats/background_'
MAIN='results/main/segformer_x4_plain_real/'
def same(x,y):
    if x is None or x=='':assert y is None or y=='' or np.isnan(float(y));return
    if y is None or y=='':assert np.isnan(float(x));return
    assert math.isclose(float(x),float(y),rel_tol=1.e-8,abs_tol=1.e-8),(x,y)
def unpack(k):
    with np.load(ROOT/(A+k+'.npz')) as d:
        return {key:d[key] for key in d}
def training(cfg,compact):
    traces=list(rows(S+'training.csv'))
    assert len(traces)==162
    totals=0
    for s in SEEDS:
        data=read(A+str(s)+'.json')
        totals+=data['subsets']
        assert data['design']==sha(A+'design.json') and data['images']==2431 and data['seed']==s
        assert data['script']==sha('code/background_labels.py') and data['algebra']==sha('code/background_algebra.py')
        if not compact:
            assert data['targets']==sha(A+str(s)+'.npz')
            labels=unpack(str(s))
            with np.load(ROOT/f'runs/graph_data/{s}/train.npz') as d:
                for key in ['id','n','e','s']:assert np.array_equal(d[key],labels[key])
                valid=np.arange(14)[None,:]<d['n'][:,None]
                np.testing.assert_allclose(labels['node'][:,0][valid],(d['rewards'][:,1:15,0]-d['rewards'][:,:1,0])[valid],atol=2.e-7)
                np.testing.assert_allclose(labels['edge'][:,0],d['inter'],atol=4.e-7)
            assert int(np.sum(1<<labels['n']))==data['subsets']
        control=set();results=set()
        for k,p in cfg['arms'].items():
            prefix=B+f'{s}/{k}/'
            c=read(prefix+'config.json');d=read(prefix+'done.json')
            assert (c['seed'],c['arm'],c['training'],c['lock'],c['p'])==(s,k,cfg['training'],sha(A+'fit.json'),p)
            assert c['initial']==d['initial'] and c['parameters']==d['parameters']
            control.add((d['initial'],d['sample_order'],d['parameters']))
            results.add(d['state'])
            if not compact:assert d['weights']==sha(prefix+'final.pt')
            assert d['curve']==sha(prefix+'epochs.jsonl')
            log=[json.loads(q) for q in (ROOT/(prefix+'epochs.jsonl')).read_text().splitlines()]
            assert len(log)==18 and d['epoch']==18
            public=[v for v in traces if v['arm']==k and int(v['seed'])==s]
            assert len(public)==len(log)
            for step,(e,row) in enumerate(zip(log,public),1):
                assert step==e['epoch'] and e['steps']==152
                assert math.isclose(e['train_loss'],e['node']+.65*e['edge']+.27*e['state']+e['impact'],rel_tol=3.e-6)
                expect=.000072+(.0006-.000072)*(.5+.5*math.cos(math.pi*(step-1)/18))
                same(expect,e['lr'])
                for f,val in e.items():same(val,row[f])
        assert len(control)==1 and len(results)==3
    return totals
def raw_check(cube,root,methods,compact):
    w=cube['values']
    assert w.shape==(len(cube['id']),3,11,5) and len(set(cube['id']))==len(cube['id'])
    assert np.array_equal(np.isfinite(w),np.broadcast_to(np.isfinite(w[:,:1,:1]),w.shape))
    for pos,s in enumerate(SEEDS):
        pref=root+str(s)+'/'
        u=read(pref+'complete.json')
        assert u['seal']==sha(A+'seal.json') and u['methods']==methods and not u['trial']
        assert u['source']==sha((MAIN if root=='results/background/' else 'results/acquisition/')+str(s)+'/complete.json')
        if compact:continue
        num=0
        for num,r in enumerate(rows(pref+'images.csv.gz'),1):
            j,k=divmod(num-1,len(methods))
            for fld in ('id','ds','split','group'):assert r[fld]==cube[fld][j]
            assert r['method']==methods[k]
            for h,key in enumerate(['utility','iou','connected','false_link']):same(r[key],w[j,pos,k,h])
            keep=100*(int(r['p01'])-int(r['p10'])-int(r['n01'])+int(r['n10']))
            same(keep,w[j,pos,k,4])
        assert num==u['image_method_rows']==len(w)*11
def subsets(x,name):
    if name=='original':
        valid=np.isin(x['split'],['test','external'])
        test=valid&(x['ds']!='PaveCrack1300')
        yield 'source_val',x['split']=='val'
        yield 'CFD',x['split']=='dev'
        for k in set(x['ds'][valid]):yield k,valid&(x['ds']==k)
        yield 'ID',test&(x['split']=='test')
        yield 'OOD',test&(x['split']=='external')
        yield 'ALL',test
    else:
        rows=read('results/audit/capture_index.json')
        assert [r['id'] for r in rows]==x['id'].tolist()
        domains=np.array([r['ds']+'_'+r['original_split'] for r in rows])
        for k in set(domains):yield k,domains==k
def test_signs(r,values,valid):
    g=len(values)
    m=len(r)
    seed=np.random.default_rng(113197)
    exact=g<=16
    expected=np.nansum(values,axis=0)
    count=np.zeros(m,dtype=np.int64)
    total=2**g if exact else 19999
    digest=hashlib.sha256()
    for j in range(0,total,1024):
        n=min(1024,total-j)
        if exact:bits=((np.arange(j,j+n)[:,None]&(1<<np.arange(g)))!=0).astype('int8')
        else:bits=seed.integers(0,2,size=(n,g),dtype=np.int8)
        digest.update(np.packbits(bits,bitorder='little').tobytes())
        samples=2*(bits.astype('float64')@np.nan_to_num(values))-expected
        count+=np.sum(abs(samples)>=abs(expected)-1.e-12,axis=0)
    correct=0 if exact else 1
    prob=(count+correct)/(total+correct)
    adj=0.
    for i in range(m):
        obs=r[i]
        assert (int(obs['extreme']),int(obs['swaps']),int(obs['exact']))==(count[i],total,int(exact))
        assert digest.hexdigest()==obs['bitstream']
    for rank,i in enumerate(np.argsort(prob)):
        adj=max(adj,min(1.,(m-rank)*prob[i]))
        same(prob[i] if valid[i] else None,r[i]['p_two_sided'])
        same(adj if valid[i] else None,r[i]['p_holm'])
def confirm(label,x,keep,cfg,methods,cell,summary,contrasts,retest):
    y=x['values'][keep]
    groups,index=np.unique(x['group'][keep],return_inverse=True)
    flags=np.isfinite(y[:,0,0,:])
    sums=np.nansum(y,axis=0)
    mean=np.divide(sums,flags.sum(0),out=np.full_like(sums,np.nan),where=flags.sum(0)>0)
    metric=cfg['metrics']
    for j,k in enumerate(methods):
        v=summary.pop((label,k))
        assert int(v['seed_count'])==3
        for i,key in enumerate(metric):
            a=mean[:,j,i]
            same(v[key+'_mean'],a.mean());same(v[key+'_sd'],a.std(ddof=1))
            q=a.std(ddof=1)*4.302652729696142/math.sqrt(3)
            same(v[key+'_lo95'],a.mean()-q);same(v[key+'_hi95'],a.mean()+q)
        for i,s in enumerate(SEEDS):
            z=cell.pop((label,k,str(s)))
            assert int(z['n_images'])==len(y) and int(z['n_groups'])==len(groups)
            for name,v in zip(metric,mean[i,j]):same(z[name],v)
    allrows=[];effects=[];valid=[]
    for typ,coef in cfg['contrasts'].items():
        d=sum(y[:,:,methods.index(k),:]*c for k,c in coef.items())
        for j,k in enumerate(metric):
            t=contrasts[(label,typ,k)]
            active=flags[:,j]
            g=index[active]
            z=d[active,:,j]
            u=np.bincount(g,weights=z.mean(axis=1),minlength=len(groups))
            n=np.bincount(g,minlength=len(groups))
            a=np.divide(u,n,out=np.full(len(groups),np.nan),where=n>0)
            assert (len(groups),int((n>0).sum()),len(z))==(int(t['groups_drawn']),int(t['groups']),int(t['images']))
            if len(z):
                mu=z.mean(0);h=mu.std(ddof=1)*4.302652729696142/math.sqrt(3)
                for s,v in zip(SEEDS,mu):same(t['seed_'+str(s)],v)
                for key,value in [('delta',mu.mean()),('sd',mu.std(ddof=1)),('lo95',mu.mean()-h),('hi95',mu.mean()+h),('scene_delta',a[n>0].mean())]:
                    same(t[key],value)
            else:assert not t['delta'] and not t['p_holm']
            effects.append(a);allrows.append(t);valid.append(bool(len(z)))
    if retest:test_signs(allrows,np.stack(effects,axis=1),valid)
def run(compact=False,retest=False):
    cfg=read('code/background_plan.json')
    for name in ('design','fit','seal'):validate_files(read(A+name+'.json')['files'],compact)
    v=read(A+'verification.json')
    assert v['seal']==sha(A+'seal.json')
    validate_files({**v['tables'],**v['paired_cubes']},False)
    for key,h in v['programs'].items():assert sha('code/'+key)==h
    for key,h in v['sources'].items():
        if not compact or (ROOT/key).exists():assert sha(key)==h
    subsets_count=training(cfg,compact)
    methods=cfg['controls']+cfg['raw']
    def lookup(file,cols):
        tab=list(rows(S+file+'.csv'))
        m={tuple(k[a] for a in cols.split()):k for k in tab}
        assert len(m)==len(tab)
        return m
    seeds=lookup('seeds','scope method seed')
    summary=lookup('summary','scope method')
    effects=lookup('effects','scope contrast metric')
    assert (len(seeds),len(summary),len(effects))==(495,165,825)
    seen=set()
    for k,raw,count in [('original','results/background/',6327),('extra','results/acquisition/background/',852)]:
        x=unpack(k)
        assert len(x['id'])==count
        raw_check(x,raw,methods,compact)
        for label,select in subsets(x,k):
            assert label not in seen
            seen.add(label)
            confirm(label,x,select,cfg,methods,seeds,summary,effects,retest)
    assert not seeds and not summary and len(seen)==15
    decisions=list(rows(S+'direction.csv'))
    assert [z['scope'] for z in decisions]==['Concrete400_validation','LSU_test']
    for z in decisions:
        scope=z['scope']
        passed=True
        for key,which,metric in [('primary','quarter_gain','utility'),('edge_delta','quarter_edge_delta','utility')]+[(q,'quarter_gain',q) for q in ('iou','connected','false_link')]:
            r=effects[scope,which,metric]['delta'];same(z[key],r)
            passed=passed and bool(r) and (float(r)>0 if metric=='utility' else float(r)<=0 if metric=='false_link' else float(r)>=0)
        assert int(z['passed'])==int(passed)
    cert=read(A+'replay.json')
    assert cert['program']==sha('code/background_replay.py') and len(cert['items'])==6
    for j in cert['items']:
        pref=j['folder']+'/'
        assert v['sources'][pref+'polynomials.npz']==j['polynomials']
        assert v['sources'][pref+'decisions.csv.gz']==j['decisions']
        assert j['pair_winners']==j['linear_winners']==3*j['images']
    return dict(models=9,epochs=162,training_subsets=subsets_count,scopes=15,seed_cells=495,contrasts=825,
        decisions=sum(j['pair_winners']+j['linear_winners'] for j in cert['items']),
        raw_rows=sum(j['images'] for j in cert['items'])*11,new_sources_passing=sum(int(z['passed']) for z in decisions))
if __name__=='__main__':
    result=run('--compact' in sys.argv,'--signs' in sys.argv)
    stamp=ROOT/(A+'validated.json')
    entry=dict(results=result,replay=sha(A+'replay.json'),verification=sha(A+'verification.json'))
    if '--write' in sys.argv:
        assert '--signs' in sys.argv and '--compact' not in sys.argv
        if not stamp.exists():stamp.write_text(json.dumps(entry,indent=2)+'\n',encoding='utf8')
    if stamp.exists():assert read(A+'validated.json')==entry
    print(result)
