"""Reconstruct laser endpoint tables, joint directions, eligible bounds and paired tests.
Pure Python + NumPy. Use --compact for the reduced review bundle and --signs for all draws.
"""
from journal_verify import ROOT,SEEDS,read,sha,rows
from collections import defaultdict,Counter
from functools import lru_cache
import sys,math,hashlib,json
import numpy as np
AUD='results/audit/laser/'
S='results/stats/laser_'
PLAN=read('code/laser_plan.json')
SENSORS=PLAN['sensors']
MET=PLAN['metrics']
METHODS=PLAN['methods']
BAD='sample_000800'
T2=4.30265272975
def val(v):return float(v) if v not in [None,''] else math.nan
def eq(x,y):
    x=val(x);y=val(y)
    assert math.isnan(x) and math.isnan(y) or math.isclose(x,y,abs_tol=1e-8,rel_tol=1e-8),(x,y)
def div(x,n):return x/n if n else math.nan
def avg(values):
    good=[q for q in values if math.isfinite(q)]
    return div(math.fsum(good),len(good))
def rel(row,**expected):
    for k,v in expected.items():
        try:eq(row[k],v)
        except Exception as e:raise ValueError((k,row.get('sensor'),row.get('grid'),row.get('method'),row.get(k),v)) from e
def table(key,names):
    block=list(rows(S+key+'.csv'))
    lines={tuple(t[q] for q in names.split()):t for t in block}
    assert len(block)==len(lines)
    return lines
def note(data):
    v=np.asarray([val(x) for x in data],float)
    v=v[np.isfinite(v)]
    sd=v.std(ddof=1) if len(v)==3 else np.nan
    mu=v.mean() if len(v) else np.nan
    return mu,sd,mu-T2*sd/math.sqrt(3),mu+T2*sd/math.sqrt(3),len(v)
def means():
    for k,j in [('seeds','mean'),('routes','routes_mean'),('vectors','vectors_mean'),('width','width_mean')]:
        names='sensor grid method'+(' source bin interval' if k=='width' else '')
        data=table(k,names+' seed');target=table(j,names)
        assert len(data)==len(target)*3
        for ix,row in target.items():
            sources=[data[(*ix,str(s))] for s in SEEDS]
            for field in sources[0]:
                if field in names.split()+['seed']:continue
                vals=[e[field] for e in sources]
                summary=note(vals)
                for code,q in zip(['mean','sd','lo95','hi95','n'],summary,strict=True):
                    if code!='n' and summary[-1] not in (0,3):continue
                    eq(row[field+'_'+code],q)
@lru_cache(2)
def stream(n):
    w=(1<<n) if n<=16 else 19999
    if n<=16:m=np.array([[(i>>j)&1 for j in range(n)] for i in range(w)],dtype='int8')
    else:
        g=np.random.Generator(np.random.PCG64(657901))
        m=g.integers(2,size=(w,n),dtype='int8')
    h=hashlib.sha256(np.packbits(m.ravel(),bitorder='little').tobytes()).hexdigest()
    return 2*m.astype('float64')-1,h
def family(sens,grid,labels,series,out,draw):
    prob=[]
    for (tag,metric),items in series.items():
        row=out.pop((sens,grid,tag,metric))
        groups=defaultdict(list)
        eligible=[]
        for label,d in zip(labels,items,strict=True):
            if not all(map(math.isfinite,d)):continue
            groups[label].append(avg(d));eligible.append(d)
        n=len(groups);swaps=(1<<n) if n<=16 else 19999
        rel(row,groups=n,images=len(eligible),exact=int(n<=16),swaps=swaps,family_size=len(series))
        if not n:
            assert not row['delta'] and not row['p_holm']
            prob.append((1.,None));continue
        ab=np.array([avg(groups[u]) for u in sorted(groups)])
        seeds=[avg(col) for col in zip(*eligible,strict=True)]
        for s,z in zip(SEEDS,seeds,strict=True):eq(row['seed_'+str(s)],z)
        m,r,lo,hi,_=note(seeds)
        rel(row,delta=m,sd=r,lo95=lo,hi95=hi,scene_delta=avg(ab))
        count=int(row['extreme'])
        p=(count+int(n>16))/(swaps+int(n>16))
        if draw:
            matrix,h=stream(n);assert h==row['bitstream']
            simulated=np.abs(matrix@ab)
            assert count==int((simulated>=abs(ab.sum())-1e-11*max(1.,abs(ab).sum())).sum())
        eq(row['p_two_sided'],p)
        prob.append((p,row))
    stop=0.
    for i,(p,r) in enumerate(sorted(prob,key=lambda v:v[0])):
        stop=max(stop,min(1.,p*(len(prob)-i)))
        if r:eq(r['p_holm'],stop)
def check_vectors(z,subset,ds,names,s,tables):
    ids=np.asarray([u for u,i in enumerate(z['index']) if i in subset])
    index=z['index'][ids].tolist()
    pick=np.isin(z['trace'][:,0],index)
    data=z['trace'][pick].astype('int64')
    gp=data[:,0];length=data[:,4]
    start=data[:,2];end=data[:,3];yi,xi=np.divmod(start,512);yj,xj=np.divmod(end,512)
    valid=(yi-yj)**2+(xi-xj)**2>=9
    bounds=valid & (data[:,6]!=0) & (10*data[:,7]>=7*length)
    assert np.array_equal(valid,data[:,5]) and np.array_equal(bounds,data[:,8])
    assert z['width'].tolist()==['width_mm_rangeimg','width_mm']
    assert not (z['hits']>z['total'][:,None,None,:,:]).any() and not (z['hits'][:,:,0]>z['hits'][:,:,1]).any()
    assert np.all(z['width_joint'].sum(2)==z['total'][:,0]) and np.all(z['width_joint'].sum(1)==z['total'][:,1])
    joints=z['width_joint'][ids].sum(0)
    for j,k in np.ndindex(5,5):eq(tables['joint'][ds,str(j),str(k)]['instances'],joints[j,k])
    assert joints.sum()==length.sum()
    results={}
    branches=z['routes'][pick]
    assert (branches[:,:,1]<=length[:,None]).all()
    eligible=valid[:,None]&(branches[:,:,0]!=0)&(10*branches[:,:,1]>=7*length[:,None])
    assert np.array_equal(eligible,branches[:,:,2]) and np.all(eligible[:,0]<=bounds)
    old=eligible[:,0]
    for u,name in enumerate(names):
        ix=(ds,'native',str(s),name)
        flags=eligible[:,u]
        count=np.bincount(gp[valid],minlength=len(z['id']))
        hit=np.bincount(gp[flags],minlength=len(z['id']))
        change=[div(hit[i],count[i]) for i in index]
        rel(tables['vectors'][ix],images=len(index),branches=len(gp),vertices=length.sum(),
            eligible=valid.sum(),excluded=(~valid).sum(),passed=flags.sum(),pooled=div(flags.sum(),valid.sum()),
            frame=avg(change),repaired=(flags&~old).sum(),broken=(old&~flags).sum(),bound=(bounds&~old).sum(),
            no_same_label=(valid&(data[:,6]==0)).sum(),insufficient_support=(valid&(data[:,6]!=0)&~bounds).sum())
        if name=='rooted':assert np.all((old<=flags)&(flags<=bounds))
        res=dict(branch=change)
        for h,w in enumerate(z['width'].tolist()):
            for j in range(5):
                num=z['total'][ids,h,j]
                r=tables['width'][(*ix,w,str(j))]
                rel(r,vertices=num.sum(),frames=(num>0).sum())
                for a,key in enumerate(['exact','supported']):
                    hits=z['hits'][ids,u,a,h,j]
                    ratios=[div(k,m) for k,m in zip(hits,num,strict=True)]
                    eq(r[key+'_hits'],hits.sum());eq(r[key+'_pooled'],div(hits.sum(),num.sum()));eq(r[key+'_frame'],avg(ratios))
                    if j:res[w+'_'+str(j)+'_'+key]=ratios
        results[name]=res
    return index,results

def inventory(z,subset,names,data,ds,grid,s,tables):
    summary={};counters={}
    for i in subset:
        uid=str(z['id'][i]);p,n,e,l,b=map(int,z['flags'][i])
        assert e<1<<p and l<1<<p and b&~(e&l)==0
        p0,n0,c0,w0=map(int,z['states'][i,0])
        assert not (p0&e&~b)
        for j,name in enumerate(names):
            m=data[uid,name]
            a,t,c,w=map(int,z['states'][i,j])
            assert a<1<<p and t<1<<n and c<1<<p and w<1<<n
            def pop(v):return int(v).bit_count()
            if name=='rooted':assert p0&~a==0 and n0==t and not a&e&~b
            counts=dict(P=p,N=n,excluded=p-pop(e),included=pop(e),
                eligible_missed=pop(e&~p0),no_same_label=pop(e&~p0&~l),
                insufficient_support=pop(e&~p0&l&~b),bound=pop(b&~p0),
                repaired=pop(a&~p0),repaired_included=pop(a&e&~p0),repaired_excluded=pop(a&~e&~p0),
                broken=pop(p0&~a),new_false=pop(t&~n0),removed=pop(n0&~t),
                common_repaired=pop(c&~c0),common_broken=pop(c0&~c),
                common_new_false=pop(w&~w0),common_removed=pop(w0&~w))
            rel(m,p01=counts['repaired'],p10=counts['broken'],p11=pop(p0&a),p00=p-pop(p0|a),
                 n01=counts['new_false'],n10=counts['removed'],n11=pop(n0&t),n00=n-pop(n0|t),
                 positive_paths=p,negative_paths=n,connected=div(pop(a),p),false_link=div(pop(t),n))
            tp,fp,fn,tn=(int(m[k]) for k in ['tp','fp','fn','tn'])
            assert tp+fp+fn+tn==int(m['height_px'])*int(m['width_px'])
            rel(m,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                utility=.45*val(m['dice'])+.15*val(m['iou'])+.25*float(m['connected'] or 0)
                      +.15*float(m['covered'] or 0)-.2*float(m['false_link'] or 0))
            counters.setdefault(name,Counter()).update(counts)
            a0=summary.setdefault(name,defaultdict(list))
            for k in MET+['tp','tn','dice','precision','recall','apls','cldice','boundary_f1','new_break','length_error','longest_gap']:
                a0[k].append(val(m[k]))
            a0['commonC'].append(div(pop(c),p));a0['commonW'].append(div(pop(w),n))
            a0['cc'].append(pop(c));a0['cw'].append(pop(w))
    for name in names:
        ix=(ds,grid,str(s),name)
        r=tables['seeds'][ix];metrics=summary[name]
        for k,v in metrics.items():
            if k in r:eq(r[k],avg(v))
        tp,fp,fn=[sum(metrics[k]) for k in ('tp','fp','fn')]
        rel(r,micro_iou=div(tp,tp+fp+fn),micro_dice=div(2*tp,2*tp+fp+fn),n_images=len(subset),fp_total=fp,fn_total=fn)
        totals=counters[name]
        rel(tables['routes'][ix],**totals,common_C=div(sum(metrics['cc']),totals['P']),common_W=div(sum(metrics['cw']),totals['N']),
            common_C_frame=avg(metrics['commonC']),common_W_frame=avg(metrics['commonW']))
    return summary
def unpack(folder):
    with np.load(ROOT/folder,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def proof(trial,compact,draw):
    global S
    if trial:S='tmp/laser/trial_stats/laser_'
    listing=read('tmp/laser/trial.json' if trial else AUD+'index.json')
    uid=[r['id'] for r in listing];assert len(set(uid))==len(uid)
    if not trial:
        for k in ['design','screen','annotation_amendment','seal','frozen']:
            for f,digest in read(AUD+k+'.json')['files'].items():
                if compact and not (ROOT/f).is_file():
                    assert f.endswith(('.pt','.pth')) or f.startswith(('data/index/','runs/crackpath2/','results/audit/')),f
                else:assert digest==sha(f),f
        sig=sha(AUD+'frozen.json')
        a=read(AUD+'analysis.json');assert a['frozen']==sig
        for name,k in a['sizes'].items():
            path=S+name+'.csv'
            assert sha(path)==a['sha256'][name] and k==sum(1 for _ in rows(path))
        reg=read(AUD+'registration.json')
        assert len(listing)==reg['retained'] and len(set(v['group'] for v in listing))==reg['registered_groups']
        assert len(set(v['source_group'] for v in listing))==reg['distinct']
        assert len(set(v['rgb_sha256'] for v in listing))==len(uid)
        assert not reg['excluded'] and not reg['atomic_exclusions']
        replay=read(AUD+'replay.json');geom=read(AUD+'geometry.json')
        assert replay['frozen']==geom['frozen']==sig
    means()
    tables={k:table(k,'sensor grid seed method'+(' source bin' if k=='width' else '')) for k in ['seeds','routes','vectors','width']}
    tables['joint']=table('width_pairs','sensor range_bin map_bin')
    effects=table('effects','sensor grid contrast metric')
    summary=table('mean','sensor grid method')
    expected=table('directions','sensor grid comparison')
    limits=table('limits','sensor reference')
    ids={k:sorted((i for i,r in enumerate(listing) if r['ds']==k),key=lambda u:listing[u]['sample']) for k in SENSORS}
    def refs(indices):return [(listing[q]['sample'],listing[q]['group']) for q in indices]
    assert refs(ids[SENSORS[1]])==refs(ids[SENSORS[2]])
    if not trial:
        ids['3DCrack-without-800']=[i for i in ids['3DCrack'] if listing[i]['sample']!=BAD]
        assert list(map(len,ids.values()))==[250,103,103,249]
    images=tiles=records=0
    vector=[];vi=None
    for grid,names in METHODS.items():
        panel=defaultdict(list)
        for s in SEEDS:
            folder=(f'tmp/laser/rehearsal/{grid}/42/' if trial else f'results/laser/{grid}/{s}/')
            cfg=read(folder+'complete.json')
            assert cfg['trial']==trial and cfg['images']==len(listing) and cfg['methods']==names
            if not trial:
                assert cfg['frozen']==sig and cfg['seed']==s
                key=f'{grid}_{s}'
                r=replay['details'][key];g=geom['details'][key]
                assert r['proof']==sha(AUD+'integrity/'+key+'.json') and r['replay']==sha(AUD+'recomputed/'+key+'.json')
                assert r['images']==g['images']==len(uid) and r['rows']==g['masks']==cfg['image_method_rows']
                assert cfg['tiles']==g['tiles']
                h=read(AUD+'integrity/'+key+'.json')['sha256']
                for f,digest in h.items():
                    if compact and f in ('mask_index.csv.gz','paths.csv.gz','masks.zst','tiles.csv.gz'):continue
                    assert sha(folder+f)==digest
            data={(r['id'],r['method']):r for r in rows(folder+'images.csv.gz')}
            assert len(data)==len(uid)*len(names)
            saved=list(rows(folder+'decisions.csv.gz'))
            assert len(saved)==len(uid)
            for d,r in zip(saved,listing,strict=True):
                assert all(d[k]==r[k] for k in ('id','ds','sample','group'))
                assert int(d['selected50'])==(int(d['tiles'])+1)//2
                assert int(d['tiles'])==(1 if grid=='standard' else (30 if r['ds']=='3DCrack' else 45))
            assert cfg['tiles']==sum(int(d['tiles']) for d in saved)
            images+=len(uid);tiles+=cfg['tiles'];records+=len(data)
            z=unpack(folder+'links.npz')
            assert z['id'].tolist()==uid and z['methods'].tolist()==names
            if grid=='native':
                trace=unpack(folder+'vectors.npz')
                assert trace['id'].tolist()==uid and trace['methods'].tolist()==names
            for ds,indices in ids.items():
                panel[ds].append(inventory(z,indices,names,data,ds,grid,s,tables))
                if grid=='native' and ds.startswith('3DCrack'):
                    active,vec=check_vectors(trace,indices,ds,names,s,tables)
                    if ds=='3DCrack':
                        if vi is not None:assert vi==active
                        vi=active;vector.append(vec)

        def cube(ds,m,k):return np.array([v[m][k] for v in panel[ds]]).T
        for ds in SENSORS:
            tests={}
            for a,b in PLAN['common']+(PLAN['native_extra'] if grid=='native' else []):
                for k in MET:tests[(a+'_vs_'+b,k)]=cube(ds,a,k)-cube(ds,b,k)
            family(ds,grid,[listing[i]['group'] for i in ids[ds]],tests,effects,draw)
            if grid=='standard':continue
            def get(m,key):return val(summary[ds,grid,m][key+'_mean'])
            for b in ['bicubic','union']:
                d={k:get('crackpath',k)-get(b,k) for k in ['micro_iou','connected','false_link']}
                yes=all(map(math.isfinite,d.values()))
                success=yes and d['micro_iou']>0 and d['connected']>=0 and d['false_link']<=0
                rel(expected.pop((ds,grid,'crackpath_vs_'+b)),**d,defined=int(yes),passes=int(success))
            for q in ['raster']+(['CVM'] if ds=='3DCrack' else []):
                line=limits.pop((ds,q));is_vec=q=='CVM'
                t=tables['vectors' if is_vec else 'routes']
                def total(k):return sum(int(t[ds,grid,str(s),'rooted'][k]) for s in SEEDS)
                n=total('bound');f=total('repaired' if is_vec else 'repaired_included')
                rel(line,bound=n,repaired=f,nonzero=int(f>0),attained=int(n==f),zero_bound=int(n==0),
                    outside=0 if is_vec else total('repaired_excluded'),excluded=total('excluded'),
                    common_new_false=None if is_vec else total('common_new_false'))
        paired={}
        for k in MET:
            def ir(m):return cube(SENSORS[2],m,k)-cube(SENSORS[1],m,k)
            for m in names:paired['range_minus_intensity_'+m,k]=ir(m)
            paired['range_minus_intensity_interaction',k]=ir('crackpath')-ir('bicubic')
        family('IR-pair',grid,[listing[i]['group'] for i in ids[SENSORS[2]]],paired,effects,draw)
    contrasts={}
    for a,b in PLAN['vector_pairs']:
        for key in vector[0][a]:
            contrasts[a+'_vs_'+b,key]=np.array([np.asarray(x[a][key])-np.asarray(x[b][key]) for x in vector]).T
    family('3DCrack-CVM','native',[listing[i]['group'] for i in vi],contrasts,effects,draw)
    assert not effects and not limits and not expected and len(contrasts)==51
    record=dict(image_grids=images,tiles=tiles,method_rows=records,branch_images=len(vi),comparisons=471,vector_comparisons=51)
    if not trial:
        assert replay['images']==geom['images']==images and records==replay['rows']==geom['masks']
        assert geom['tiles']==tiles
        record.update(frozen=sig,analysis=sha(AUD+'analysis.json'),geometry=sha(AUD+'geometry.json'),
            replay=sha(AUD+'replay.json'),branches=geom['branches'],vertices=geom['vertices'],paths=replay['paths'])
        if '--write' in sys.argv:
            assert draw and not compact
            file=ROOT/AUD/'verified.json'
            tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2));tmp.replace(file)
        else:assert record==read(AUD+'verified.json')
    print('Verified laser audit',record,'signs',draw,flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('Run with assertions')
    proof('--trial' in sys.argv,'--compact' in sys.argv,'--signs' in sys.argv)
