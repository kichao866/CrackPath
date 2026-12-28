"""Geometry filter audit. Requires NumPy. Full mode cross-checks masks' summaries against the route flags."""
from journal_verify import ROOT,rows,read,sha,validate_files,SEEDS
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
A='results/audit/certified/'
S='results/stats/certified_'
MAIN='results/main/segformer_x4_plain_real/'
PLAN=read('code/certified_plan.json')
ARMS=list(PLAN['arms'])
BASE=PLAN['controls']
METHODS=BASE+ARMS
METRICS=['iou','connected','common_c','false_link','common_w','fp','fn','utility']
CONTRASTS={k+'-vs-bicubic':{k:1,'bicubic':-1} for k in ARMS}
for k in ARMS[1:]+['crackpath','union']:CONTRASTS['protect_cp-vs-'+k]={'protect_cp':1,k:-1}
def same(x,y):
    if x is None or x=='':assert y is None or y=='' or np.isnan(float(y));return
    if y is None or y=='':assert np.isnan(float(x));return
    assert math.isclose(float(x),float(y),rel_tol=1.e-8,abs_tol=1.e-8),(x,y)
def unpack(k):
    with np.load(ROOT/(A+k+'.npz')) as d:
        return {key:d[key] for key in d}
def raw_check(cube,root,compact):
    w=cube['values']
    assert w.shape==(len(cube['id']),3,14,8) and len(set(cube['id']))==len(cube['id'])
    assert np.array_equal(np.isfinite(w),np.broadcast_to(np.isfinite(w[:,:1,:1]),w.shape))
    for pos,s in enumerate(SEEDS):
        pref=root+str(s)+'/'
        u=read(pref+'complete.json')
        assert u['seal']==sha(A+'seal.json') and u['methods']==METHODS and not u['trial']
        assert u['source']==sha((MAIN if root=='results/certified/' else 'results/acquisition/')+str(s)+'/complete.json')
        assert u['image_method_rows']==14*len(w)
        if compact:continue
        assert u['routes']==sha(pref+'routes.npz')
        with np.load(ROOT/(pref+'routes.npz')) as f:
            assert f['id'].tolist()==cube['id'].tolist() and f['method'].tolist()==METHODS
            states=f['state']
        assert states.shape==(len(w),14,5)
        for count,r in enumerate(rows(pref+'images.csv.gz'),1):
            i,k=divmod(count-1,14)
            for col in ('id','ds','split','group'):assert r[col]==cube[col][i]
            assert r['method']==METHODS[k]
            n,b,loose,c,bad=map(int,states[i,k])
            a,v,l0,d,f=map(int,states[i,0])
            P,N=int(r['positive_paths']),int(r['negative_paths'])
            assert max(n,loose,c)<1<<P and max(b,bad)<1<<N
            if METHODS[k] in ARMS:
                assert not (a&~n or l0&~loose or d&~c or v!=b or f!=bad)
            for name,left,right in [('p',a,n),('n',v,b)]:
                assert left.bit_count()==int(r[name+'10'])+int(r[name+'11'])
                assert right.bit_count()==int(r[name+'01'])+int(r[name+'11'])
                assert (left&right).bit_count()==int(r[name+'11'])
            for j,key in enumerate(METRICS):
                if key=='common_c':value=c.bit_count()/P if P else None
                elif key=='common_w':value=bad.bit_count()/N if N else None
                else:value=r[key]
                same(value,w[i,pos,k,j])
        assert count==u['image_method_rows']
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
    seed=np.random.default_rng(281571)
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
        count+=np.sum(abs(samples)>=abs(expected)-1.e-11*np.maximum(1.,np.nansum(np.abs(values),axis=0)),axis=0)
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
def verify_envelope(cubes):
    rec=read(A+'replay.json')
    assert rec['program']==sha('code/certified_replay.py') and len(rec['items'])==6
    assert rec['unit']['cases']==105
    validate_files(rec['tables'],False)
    cells={(int(t['seed']),t['scope']):t for t in rows('results/stats/envelope_seeds.csv')}
    assert len(cells)==45
    replayed=0
    for item in rec['items']:
        s=item['seed'];raw=item['folder']+'/'
        key='extra' if 'acquisition' in raw else 'original'
        x=cubes[key]
        assert item['seal']==sha(A+'envelope_seal.json')
        assert sha(item['results'])==item['sha256']
        for field,path in [('masks','masks.zst'),('decisions','decisions.csv.gz'),('routes','routes.npz')]:
            if (ROOT/(raw+path)).exists():assert item[field]==sha(raw+path)
        if (ROOT/item['source']/'masks.zst').exists():assert item['source_hash']==sha(item['source']+'/masks.zst')
        tab=list(rows(item['results']))
        assert item['cases']==len(tab) and [z['id'] for z in tab]==x['id'].tolist()
        assert item['replayed']==8*len(tab)
        replayed+=item['replayed']
        for z in tab:
            assert 0<=int(z['extra_tp'])<=min(int(z['extra_area']),int(z['base_fn']))
            for tag in ('near_','common_'):
                bits,end,allowed=[int(z[tag+k]) for k in ('start','eligible','bound')]
                assert 0<=bits<1<<int(z['P']) and not (bits&~allowed or allowed&~end)
                assert int(z[tag+'lost'])==int(z['P'])-bits.bit_count()
                assert int(z[tag+'candidate'])==(end&~bits).bit_count()
                n=(allowed&~bits).bit_count()
                assert int(z[tag+'available'])==n
                for k in ARMS:assert 0<=int(z[tag+k])<=n
        for name,keep in subsets(x,key):
            row=cells.pop((s,name))
            sel=[x for x,b in zip(tab,keep,strict=True) if b]
            assert int(row['images'])==len(sel) and int(row['groups'])==len(set(a['group'] for a in sel))
            for nm in ['base_area','extra_area','extra_tp','base_fn','P','N']+[a+b for a in ('near_','common_') for b in ['lost','candidate','available',*ARMS]]:
                assert int(row[nm])==sum(int(v[nm]) for v in sel)
    assert not cells and replayed==172296
    return replayed
def run(compact=False,retest=False):
    for name in ('design','seal','envelope_plan','envelope_seal'):validate_files(read(A+name+'.json')['files'],compact)
    v=read(A+'verification.json')
    assert v['seal']==sha(A+'seal.json')
    validate_files({**v['tables'],**v['paired_cubes']},False)
    for key,h in v['programs'].items():assert sha('code/'+key)==h
    for key,h in v['sources'].items():
        if not compact or (ROOT/key).exists():assert sha(key)==h
    cfg=dict(metrics=METRICS,contrasts=CONTRASTS)
    def lookup(file,cols):
        tab=list(rows(S+file+'.csv'))
        out={tuple(k[a] for a in cols.split()):k for k in tab}
        assert len(out)==len(tab)
        return out
    seeds=lookup('seeds','scope method seed')
    summary=lookup('summary','scope method')
    effects=lookup('effects','scope contrast metric')
    assert (len(seeds),len(summary),len(effects))==(630,210,2040)
    item=list(rows(S+'direction.csv'))
    assert [d['scope'] for d in item]==['Concrete400_validation','LSU_test']
    for r in item:
        a=[seeds[r['scope'],'protect_cp',str(s)] for s in SEEDS]
        b=[seeds[r['scope'],'bicubic',str(s)] for s in SEEDS]
        diff=np.mean([float(t['micro_iou']) for t in a])-np.mean([float(t['micro_iou']) for t in b])
        same(r['delta_micro'],diff)
        assert int(r['repairs'])==sum(int(t['p01']) for t in a)
        assert int(r['common_repairs'])==sum(int(t['common_c_gain']) for t in a)
        assert int(r['violations'])==0
        assert int(r['passed'])==int(diff>0 and min(int(r['repairs']),int(r['common_repairs']))>0)
    for (scope,method,seed),t in seeds.items():
        if method in ARMS:
            for m in ['p10','n01','n10','common_c_loss','common_w_gain','common_w_loss']:assert int(t[m])==0
            for k in ('add','remove'):assert 0<=int(t['accept_'+k])<=int(t['request_'+k])
    seen=set();cubes={}
    for k,raw,count in [('original','results/certified/',6327),('extra','results/acquisition/certified/',852)]:
        x=cubes[k]=unpack(k)
        assert len(x['id'])==count
        raw_check(x,raw,compact)
        for label,select in subsets(x,k):
            assert label not in seen
            seen.add(label)
            confirm(label,x,select,cfg,METHODS,seeds,summary,effects,retest)
    assert not seeds and not summary and len(seen)==15
    total=verify_envelope(cubes)
    unit=read(A+'unit.json')
    assert unit['masks']==728 and unit['added'] and unit['removed']
    return dict(images=21537,guarded_masks=total,raw_rows=301518,scopes=15,seed_cells=630,contrasts=2040,
                new_sources_passing=sum(int(z['passed']) for z in item),violations=0)
if __name__=='__main__':
    result=run('--compact' in sys.argv,'--signs' in sys.argv)
    stamp=ROOT/(A+'validated.json')
    entry=dict(results=result,replay=sha(A+'replay.json'),verification=sha(A+'verification.json'))
    if '--write' in sys.argv:
        assert '--signs' in sys.argv and '--compact' not in sys.argv
        if not stamp.exists():stamp.write_text(json.dumps(entry,indent=2)+'\n',encoding='utf8')
    if stamp.exists():assert read(A+'validated.json')==entry
    print(result)
