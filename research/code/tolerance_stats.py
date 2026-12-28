"""Measurement sensitivity. Re-evaluate the same routes, never re-run model selection."""
from tolerance import decision,DIR,METHODS,MAX,N,main_folder,read_json,write_json,Path,np,pd,hashlib,time,SEEDS
from analysis_tables import intervals,write,pair_frame,scopes,formal_pvalues,multipletests
import sys,os
CFG=read_json('code/tolerance_plan.json')
METRICS=CFG['endpoints']
CELLS=[k+st for k in ('p','n') for st in ['00','01','10','11']]
def trace(seed,trial=False):
    d=Path('tmp/tolerance') if trial else DIR
    path=d/(str(seed)+'.npz')
    info=read_json(path.with_suffix('.json'))
    assert info['seed']==seed and info['exact']
    assert info['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False) as ar:val={k:ar[k] for k in ar.files}
    assert val['methods'].tolist()==METHODS
    return val
def extract(q,seed,settings):
    pos,neg,same,coverage,on=decision(q,**settings)
    output={};idx=np.arange(len(pos));old=on[:,0:1]
    for k,valid in [('p',pos),('n',neg)]:
        for i in range(4):
            output[k+format(i,'02b')]=(valid[:,None,:]&(old==bool(i//2))&(on==bool(i%2))).sum(-1)
    def fraction(prefix,a,b):
        n=sum(output[prefix+s] for s in a)
        d=sum(output[prefix+s] for s in b)
        return np.divide(n,d,out=np.full(d.shape,np.nan),where=d>0)
    for metric,name,a,b in [('connected','p','01 11','00 01 10 11'),('false_link','n','01 11','00 01 10 11'),
        ('new_break','p','10','10 11'),('recovered','p','01','00 01'),('new_false','n','01','00 01'),('false_removed','n','10','10 11')]:
        output[metric]=fraction(name,a.split(),b.split())
    # Counts of near, collapsed and large-separation events, limited to active negative pairs.
    close=(q['length']<=8)[:,None,:]
    collapsed=(q['raw'][:,:,:,2]&4)>0
    for k,condition in [('close',close),('same_pixel',collapsed),('far',~close)]:
        output['false_'+k]=(neg[:,None,:]&condition&on).sum(-1)
        output['new_false_'+k]=(neg[:,None,:]&condition&on&~old).sum(-1)
    assert not np.any((output['false_close']+output['false_far'])!=(output['n01']+output['n11']))
    df=pd.DataFrame({k:np.repeat(q[k],N) for k in ['id','group','ds','split']})
    df['method']=np.tile(q['methods'],len(pos));df['seed']=seed
    return pd.concat([df,pd.DataFrame({k:a.ravel() for k,a in output.items()})],axis=1)
def check(y,seed):
    full=pd.read_csv(main_folder(seed)/'images.csv.gz',usecols=['id','method']+CELLS+METRICS)
    test=y.merge(full,on=['id','method'],validate='one_to_one')
    assert len(test)==len(y)
    for key in CELLS+METRICS:
        np.testing.assert_allclose(test[key+'_x'].values,test[key+'_y'].values,equal_nan=True,atol=1.e-9,rtol=1.e-9,err_msg=key)
def summary(x,setting):
    results=[]
    for scope,g in scopes(x):
        cols=['method','seed']
        table=g.groupby(cols,sort=False)
        a=table[METRICS].mean()
        n=table[METRICS].count().add_prefix('n_')
        z=table[CELLS+['false_close','false_far','false_same_pixel','new_false_close','new_false_far','new_false_same_pixel']].sum()
        z['positive']=z.p00+z.p01+z.p10+z.p11
        z['negative']=z.n00+z.n01+z.n10+z.n11
        z['n_images']=table.size()
        z['n_groups']=table.group.nunique()
        z['micro_connected']=(z.p01+z.p11)/z.positive.replace(0,np.nan)
        z['micro_false_link']=(z.n01+z.n11)/z.negative.replace(0,np.nan)
        z['collapsed_fraction']=z.false_same_pixel/(z.n01+z.n11).replace(0,np.nan)
        z['collapsed_new_fraction']=z.new_false_same_pixel/z.n01.replace(0,np.nan)
        z['close_new_fraction']=z.new_false_close/z.n01.replace(0,np.nan)
        frame=pd.concat([a,n,z],axis=1).reset_index()
        frame.insert(0,'scope',scope);frame.insert(0,'setting',setting)
        results.append(frame)
    return results
def stamp():
    path=DIR/'started.json'
    info={f:hashlib.sha256((Path('code')/f).read_bytes()).hexdigest() for f in ['tolerance.py','tolerance_plan.json']}
    if not path.exists():
        from datetime import datetime,timezone
        path.parent.mkdir(parents=True,exist_ok=True)
        write_json(path,dict(time=datetime.now(timezone.utc).isoformat(),source=info))
    else:assert read_json(path)['source']==info
def main(trial=False):
    t=time.monotonic()
    series=SEEDS[:1] if trial else SEEDS
    runs={s:trace(s,trial) for s in series}
    result=[];comparisons=[]
    for name,d in CFG['settings'].items():
        values={s:extract(q,s,dict(CFG['base'],**d)) for s,q in runs.items()}
        if name=='default':
            for s,y in values.items():check(y,s)
        frame=pd.concat(values.values(),ignore_index=True)
        result.extend(summary(frame,name))
        if not trial:comparisons.extend(pair_frame(frame,'crackpath',CFG['comparators'],name,METRICS))
        print(name,len(frame),len(comparisons),round(time.monotonic()-t,1),flush=True)
    out=pd.concat(result,ignore_index=True)
    if trial:
        assert out.shape[0]==16*16
        return
    tests=formal_pvalues(comparisons)
    tests['p_holm_all_settings']=np.nan
    use=tests[(tests.scope=='ALL')&tests.p_paired_group_wilcoxon.notna()]
    tests.loc[use.index,'p_holm_all_settings']=multipletests(use.p_paired_group_wilcoxon,method='holm')[1]
    assert len(out)==3*10*16*16 and not out.duplicated(['scope','method','seed','setting']).any()
    cur=intervals(out,['setting','scope','method'])
    write(out,'tolerance_seeds');write(cur,'tolerance_summary');write(tests,'paired_tolerance')
    print(cur[(cur.scope=='ALL')&(cur.method=='crackpath')][['setting','connected_mean','false_link_mean','negative_mean']].round(6).to_string(index=False))
if __name__=='__main__':
    if '--stamp' in sys.argv:stamp()
    else:main('--trial' in sys.argv)
