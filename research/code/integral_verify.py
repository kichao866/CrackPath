"""Audit the training record, 255 thresholds, repeated switches and paired directions.
Requires Python 3.11+ and NumPy. --signs regenerates every group sign reversal.
--compact accepts the absence of the bulky prediction archives and neural weights.
"""
from journal_verify import read,rows,ROOT,sha,SEEDS
import numpy as np
import json,sys,math,hashlib,collections
D='results/audit/integral/'
T='results/stats/integral_'
PLAN=read('code/integral_plan.json')
A=PLAN['arms']
MET=PLAN['metrics']
NAMES=['bicubic']+[h+'_'+a for a in A for h in PLAN['methods']]
CURVES=['bicubic']+['sr_'+a for a in A]
PAIRS=[(p+'_'+a,p+'_'+b) for p in PLAN['methods'] for a,b in PLAN['contrasts']]
for arm in A:PAIRS+= [('sr_'+arm,'bicubic'),('transfer_'+arm,'sr_'+arm),('transfer_'+arm,'union_'+arm)]
def close(x,y,tol=1.e-8):
    a=float(x) if x!='' and x is not None else np.nan
    b=float(y) if y!='' and y is not None else np.nan
    assert (math.isnan(a) and math.isnan(b)) or math.isclose(a,b,rel_tol=tol,abs_tol=tol),(a,b)
def paths(s,k):
    return ('runs/journal/joint/' if k=='pixel' else 'runs/integral/'+k+'/')+str(s)+'/'
def read_epochs(s,k):return [json.loads(z) for z in (ROOT/(paths(s,k)+'epochs.jsonl')).read_text(encoding='utf8').splitlines()]
def check_train(keys,compact=False):
    totals=collections.Counter()
    for arm,s in keys:
        entry=paths(s,arm)
        log=read_epochs(s,arm)
        before=read_epochs(s,'pixel')
        complete=read(entry+'done.json')
        setup=read(entry+'config.json')
        assert setup['lock']==sha(D+'fit.json') and setup['seed']==s and setup['arm']==arm
        assert setup['training']==PLAN['schedule'] and setup['ntrain']==2431 and setup['nval']==408
        assert complete['epochs']==len(log)==6
        assert complete['best']==max(u['val_iou'] for u in log)
        assert complete['best_epoch']==next(i['epoch'] for i in log if i['val_iou']==complete['best'])
        for k,z in [('best.pt','sha256'),('training.npz','training'),('hist.npz','histogram')]:
            if compact and k=='best.pt' and not (ROOT/(entry+k)).exists():continue
            assert complete[z]==sha(entry+k)
        with np.load(ROOT/(entry+'training.npz')) as t:
            order=t['order']
            assert order.shape==(6,2431) and np.all(np.sort(order)==np.arange(2431))
            for j,info in enumerate(log):
                assert all(info[k]==before[j][k] for k in ['epoch','order','augmented_lr','lr'])
                assert info['order']==hashlib.sha256(order[j].astype('<i4').tobytes()).hexdigest()
                close(t['auxiliary'][j],info['structure_loss'])
                close(info['train_loss'],info['seg_loss']+.5*info['restoration_loss']+.1*info['structure_loss'],2.e-5)
            if arm!='skeleton':
                z=t['area'].astype('f8')
                prior=t['pre']
                count=t['classes'].astype('i4')
                r=t['moves']
                p,n=count[:,:,0,None],count[:,:,1,None]
                valid=np.arange(36)<(p+n);positive=np.arange(36)<p
                assert p.max()<=24 and n.max()<=12 and z.shape==(6,2431,36)
                assert np.array_equal(z==-1,~valid) and np.all((z[valid]>=0)&(z[valid]<=1))
                assert np.array_equal(r%2==1,valid) and not r[~valid].any()
                if arm=='centre':assert not (r>1).any()
                if arm=='transition':
                    assert np.array_equal(prior>=0,valid) and prior.max()<=1
                    factors=np.where(prior==positive,4/3,2/3)
                else:
                    assert np.all(prior==-1)
                    factors=1.
                err=np.where(positive,1-z,z)
                values=np.where(valid,factors*err/np.maximum(1,np.where(positive,p,n)),0.).sum(-1)*.5
                np.testing.assert_allclose(values,t['loss'],rtol=2.e-6,atol=2.e-6)
                np.testing.assert_allclose(values.mean(-1),t['auxiliary'],rtol=2.e-5,atol=2.e-5)
                totals['route_train_observations']+=int(valid.sum())
                totals['training_jumps']+=int(r.sum())
            totals.update(tuned_models=1,tuned_epochs=6)
    return dict(totals)
def levels(path,ids,w,seed,compact):
    m=read(path+'complete.json')
    assert m['images']==len(ids) and m['methods']==NAMES and m['seal']==sha(D+'seal.json')
    assert not m['trial'] and m['seed']==seed
    assert m['trajectories']==sha(path+'levels.npz')
    with np.load(ROOT/(path+'levels.npz')) as v:
        assert v['method'].tolist()==CURVES and v['id'].tolist()==ids
        packed=v['state']
    assert packed.shape==(len(ids),6,36,32)
    labels=(packed[:,0,:,0]&1).astype('int32')
    count=np.column_stack([labels[:,:24].sum(1),labels[:,24:].sum(1)])
    assert np.all(labels[:,:24]==(np.arange(24)<count[:,0,None])) and np.all(labels[:,24:]==(np.arange(12)<count[:,1,None]))
    curves=np.empty((len(ids),6,2,256),dtype='u1')
    jumps=np.empty((len(ids),6,6),dtype='<u2')
    for i in range(0,len(ids),64):
        span=slice(i,i+64)
        state=np.unpackbits(packed[span],axis=-1,bitorder='little')
        assert np.all(state[:,:,:,0]==labels[span,None,:]) and not np.any(state>labels[span,None,:,None])
        for t,at in enumerate([slice(0,24),slice(24,36)]):
            current=state[:,:,at]
            curves[span,:,t]=current.sum(2)
            diff=np.diff(current[:,:,:,255:0:-1].astype('i1'),axis=-1,prepend=np.int8(0))
            jumps[span,:,t]=np.any(diff<0,axis=-1).sum(2)
            jumps[span,:,t+2]=(diff<0).sum((2,3))
            jumps[span,:,t+4]=(diff>0).sum((2,3))
    for j,label in enumerate(CURVES):
        arm=A[j-1] if j else 'bicubic'
        for name,field in [(label,'thr')]+([('fp_'+arm,'fp')] if j else []):
            cut=m['branches'][arm][field]
            if j:
                rec=read_epochs(seed,arm)
                assert cut==max(rec,key=lambda t:t['val_iou'])['thr' if field=='thr' else 'fp_cut']
            for z,metric in enumerate(['connected','false_link']):
                mc=curves[:,j,z,cut]/np.where(count[:,z]>0,count[:,z],np.nan)
                np.testing.assert_allclose(mc,w[:,NAMES.index(name),MET.index(metric)],atol=1.e-8,rtol=1.e-8,equal_nan=True)
    if not compact:
        tab=rows(path+'images.csv.gz')
        for i,uid in enumerate(ids):
            for k,name in enumerate(NAMES):
                x=next(tab)
                assert uid==x['id'] and x['method']==name
                for z,col in enumerate(MET):close(x[col],w[i,k,z])
        assert next(tab,None) is None
    return count,curves,jumps
def partition(extra,v):
    groups=collections.defaultdict(list)
    if extra:labels={r['id']:r['ds']+'_'+r['original_split'] for r in read('results/audit/capture_index.json')}
    for i,(uid,name,split) in enumerate(zip(v['id'],v['ds'],v['split'],strict=True)):
        if extra:groups[labels[uid]].append(i)
        elif split=='val':groups['source_val'].append(i)
        elif split=='dev':groups['CFD'].append(i)
        else:
            groups[str(name)].append(i)
            if name!='PaveCrack1300':
                groups['ID' if split=='test' else 'OOD'].append(i)
                groups['ALL'].append(i)
    assert len(groups)==(3 if extra else 12)
    return groups
def calibration(src,sel,label,s,u,hist):
    n,curves,jumps=[x[sel] for x in src]
    totals=curves.sum(0)
    for j,name in enumerate(CURVES):
        obs=u.pop((label,s,name))
        due=hist.pop((label,s,name))
        assert len(due)==256 and all(i==t[0] for i,t in enumerate(due))
        assert np.array_equal(totals[j],np.asarray(due,dtype='i8')[:,1:].T)
        x=curves[:,j,0,1:].sum(1,dtype='i8');y=curves[:,j,1,1:].sum(1,dtype='i8')
        top=n[:,0];wrong=n[:,1]
        a=(255*top-x)/(255*np.maximum(1,top));b=y/(255*np.maximum(1,wrong))
        close(obs['balanced_error'],np.mean(a+b)/2)
        close(obs['mean_missed'],a[top>0].mean() if top.any() else np.nan)
        close(obs['mean_false'],b[wrong>0].mean() if wrong.any() else np.nan)
        for k,z in zip(['nonmonotone_pos','nonmonotone_neg','falls_pos','falls_neg','rises_pos','rises_neg'],jumps[:,j].sum(0)):assert int(obs[k])==z
        assert int(obs['irregular_frames'])==np.count_nonzero(jumps[:,j,:2].sum(1))
        assert int(obs['positive_n'])==top.sum() and int(obs['negative_n'])==wrong.sum()
    return n.sum()
def effects(label,groups,w,tests,mark,signcheck):
    c=collections.defaultdict(list)
    for i,t in enumerate(groups):c[t].append(i)
    ordered=[c[key] for key in sorted(c)]
    x=np.stack([w[:,:,NAMES.index(a)]-w[:,:,NAMES.index(b)] for a,b in PAIRS],axis=2).reshape(len(w),3,-1)
    ok=np.isfinite(x[:,0])
    assert (ok[:,None,:]==np.isfinite(x)).all()
    v=np.nan_to_num(x).mean(1)
    count=ok.sum(0)
    means=[np.where(ok[q],v[q],0.).sum(0)/np.maximum(1,ok[q].sum(0)) for q in ordered]
    size=np.array([ok[q].any(0) for q in ordered]).sum(0)
    val=np.array(means);k=len(c)
    n=(1<<k) if k<=16 else 19999
    j=0;family=[]
    if signcheck or k<=16:
        rng=np.random.default_rng(335117)
        h=hashlib.sha256()
        z=np.abs(val.sum(0))-1.e-11*np.maximum(1.,np.abs(val).sum(0))
        extreme=np.zeros(val.shape[1],int)
        for start in range(0,n,1024):
            batch=min(n-start,1024)
            if k<=16:sample=((np.arange(start,start+batch)[:,None]>>np.arange(k))&1).astype(np.int8)
            else:sample=rng.integers(0,2,(batch,k),dtype='i1')
            h.update(np.packbits(sample,bitorder='little').tobytes())
            extreme+=(np.abs((2.*sample-1.)@val)>=z).sum(0)
        assert h.hexdigest()==mark['signs'][label]
    for a,b in PAIRS:
        for col in MET:
            rec=tests.pop((label,a,b,col))
            assert int(rec['flips'])==n and int(rec['n_images'])==count[j] and int(rec['n_groups'])==size[j]
            if signcheck or k<=16:assert int(rec['extreme'])==extreme[j],(label,a,b,col)
            if count[j]:
                d=x[ok[:,j],:,j].mean(0)
                mu=d.mean();sd=d.std(ddof=1);r=4.302652729696142*sd/math.sqrt(3)
                for name,t in zip(['delta','sd','lo95','hi95','scene_delta'],[mu,sd,mu-r,mu+r,val[:,j].sum()/size[j]]):close(rec[name],t)
                for i,s in enumerate(SEEDS):close(rec['seed_'+str(s)],d[i])
                add=int(k>16);p=(int(rec['extreme'])+add)/(n+add)
                close(p,rec['p_two'])
            else:
                assert not (rec['delta'] or rec['p_two'] or rec['p_holm'])
                p=1.
            family.append((p,rec['p_holm']))
            j+=1
    assert j==282
    running=0.
    for i,(p,value) in enumerate(sorted(family)):
        running=max(running,min(1.,p*(len(family)-i)))
        if value:close(value,running)
    return 282
def analysis(compact,signcheck):
    proof=read(D+'analysis.json')
    assert proof['seal']==sha(D+'seal.json') and proof['methods']==NAMES and proof['fields']==MET
    for key in ('design','fit','seal'):
        for f,h in read(D+key+'.json')['files'].items():
            if compact and not (ROOT/f).exists():
                assert f.endswith(('.pt','.pth','.npz','.zst','.csv.gz')),f
                continue
            assert sha(f)==h,f
    for key in ('sources','matrices','tables'):
        for f,h in proof[key].items():
            if compact and not (ROOT/f).exists():
                assert key=='sources' and f.endswith('.csv.gz')
                continue
            assert sha(f)==h,f
    seeddata={(r['scope'],int(r['seed']),r['method']):r for r in rows(T+'seeds.csv')}
    area={(r['scope'],int(r['seed']),r['method']):r for r in rows(T+'trajectory.csv')}
    trajectory=dict(area)
    tests={(r['scope'],r['A'],r['B'],r['metric']):r for r in rows(T+'effects.csv')}
    hist=collections.defaultdict(list)
    for v in rows(T+'levels.csv'):
        hist[v['scope'],int(v['seed']),v['method']].append([int(v[k]) for k in ['threshold','pass_pos','pass_neg']])
    assert (len(seeddata),len(area),len(tests),len(hist))==(945,270,4230,270)
    n=0;paths_seen=0
    for extra in [False,True]:
        label='extra' if extra else 'original'
        with np.load(ROOT/(D+label+'.npz')) as f:u=dict(f)
        w=u['values']
        assert w.shape==((852 if extra else 6327),3,21,6)
        ids=u['id'].tolist();indices=partition(extra,u)
        prefix='results/'+('acquisition' if extra else 'joint_sr')+'/integral/'
        for i,s in enumerate(SEEDS):
            source=levels(prefix+str(s)+'/',ids,w[:,i],s,compact)
            paths_seen+=int(source[0].sum())
            for tag,ix in indices.items():
                calibration(source,ix,tag,s,area,hist)
                for j,k in enumerate(NAMES):
                    row=seeddata[tag,s,k]
                    assert int(row['n_images'])==len(ix) and int(row['n_groups'])==len(set(u['group'][ix]))
                    for z,key in enumerate(MET):
                        val=w[ix,i,j,z]
                        close(row[key],np.nanmean(val) if np.isfinite(val).any() else np.nan)
        for tag,ix in indices.items():
            n+=effects(tag,u['group'][ix],w[ix],tests,proof,signcheck)
    assert not (hist or tests or area)
    checks=list(rows(T+'checks.csv'))
    assert len(checks)==6
    for r in checks:
        scope=r['scope'];a=r['method']
        assert a in ('sr_nearest','sr_transition') and scope in ('ALL','Concrete400_validation','LSU_test')
        def diff(tbl,k):
            return np.mean([float(tbl[scope,s,a][k])-float(tbl[scope,s,'sr_pixel'][k]) for s in SEEDS])
        for key in MET:close(r[key],diff(seeddata,key))
        e=diff(trajectory,'balanced_error');close(e,r['balanced_error'])
        goal=diff(seeddata,'iou')>0 and diff(seeddata,'utility')>0 and diff(seeddata,'connected')>=0 and diff(seeddata,'false_link')<=0 and e<0
        assert (r['passtest']=='True')==goal
    return dict(seed_cells=945,contrasts=n,trajectory_cells=270,levels=69120,raw_rows=452277,route_instances=paths_seen,probability_maps=129222)
def verify(compact=False,signcheck=False,write=False):
    tests=read(D+'test.json')
    assert tests['event_labels']==15360 and tests['exact']==1696 and tests['gradients']>=21
    result=check_train([(a,s) for s in SEEDS for a in A[1:]],compact)
    result.update(analysis(compact,signcheck))
    record=dict(results=result,analysis=sha(D+'analysis.json'),test=sha(D+'test.json'),helper=sha('code/integral_verify.py'))
    if write:
        assert not compact and signcheck
        path=ROOT/(D+'verified.json');tmp=path.with_suffix('.part')
        tmp.write_text(json.dumps(record,indent=2),encoding='utf8');tmp.replace(path)
    else:assert read(D+'verified.json')==record
    return result
if __name__=='__main__':
    if '--training' in sys.argv:
        keys=[(a,s) for a in A[1:] for s in SEEDS if (ROOT/(paths(s,a)+'done.json')).exists()]
        print(check_train(keys,'--compact' in sys.argv))
    else:print(verify('--compact' in sys.argv,'--signs' in sys.argv,'--write' in sys.argv))
