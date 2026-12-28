"""One independent public checkpoint and paired, fixed-system, group sign reversals.
Do not treat the author checkpoint as three newly trained models.
"""
from common import *
from journal_lock import sha
from capture_lock import INDEX,seal
from analysis_tables import aggregate,write
from csbsr_public import AUD,RAW,PLAN,METHODS,lock
from statsmodels.stats.multitest import multipletests
import pandas as pd,sys
X=['iou','connected','false_link']
Y=['iou','micro_iou','dice','cldice','precision','recall','boundary_f1','apls','connected','false_link','fp','fn','utility','longest_gap','length_error']
C=['crackpath','sr_joint']
controls=PLAN['controls']
def randomize(g):
    # Rows=groups, columns=comparisons. Use a common paired sign stream on all outcomes.
    active=np.isfinite(g)
    n=active.sum(0)
    q=np.nan_to_num(g)
    sums=q.sum(0)
    k=len(q)
    total=(1<<k) if k<=16 else 99999
    r=np.random.default_rng(45703)
    count=np.zeros(len(sums),np.int64)
    digest=hashlib.sha256()
    for start in range(0,total,2000):
        m=min(2000,total-start)
        if k<=16:
            indices=np.arange(start,start+m)
            signs=((indices[:,None]>>np.arange(k))&1).astype('int8')
        else:signs=r.integers(0,2,size=(m,k),dtype=np.int8)
        digest.update(np.packbits(signs,bitorder='little').tobytes())
        draws=(signs*2-1).astype(np.float64)@q
        count+=(np.abs(draws)>=np.abs(sums)-1.e-12).sum(0)
    correction=int(k>16)
    p=(count+correction)/(total+correction)
    p[n==0]=1.
    adj=multipletests(p,method='holm')[1]
    stats=[]
    for i,num in enumerate(n):
        stats.append(dict(scene_groups=int(num),scene_delta=sums[i]/num if num else np.nan,swaps=total,exact=int(k<=16),
            as_extreme=count[i],p_two_sided=p[i] if num else np.nan,p_holm=adj[i] if num else np.nan))
    return stats,digest.hexdigest()
def one(g):
    e=aggregate(g)
    x={k:e[k] for k in Y}
    x.update(n_images=len(g),groups=g.group.nunique(),connected_n=g.connected.notna().sum(),link_n=g.false_link.notna().sum(),
        positive=(g.area>0).sum(),missed=((g.area>0)&(g.tp==0)).sum(),negative=(g.area==0).sum(),
        flag=((g.area==0)&(g.fp>0)).sum(),tp_total=g.tp.sum(),fp_total=g.fp.sum(),fn_total=g.fn.sum())
    return x
def cells(audits):
    index=read_json(INDEX)
    inputs=[(0,RAW,lock(),METHODS)]+[(s,Path('results/acquisition')/str(s),seal(),controls) for s in SEEDS]
    data={}
    for s,d,stamp,keep in inputs:
        info=read_json(d/'complete.json')
        assert not info['trial'] and info['seal']==stamp and info['images']==len(index)
        f=d/'images.csv.gz'
        audits[str(f)]=sha(f)
        v=pd.read_csv(f)
        v=v[v.method.isin(keep)]
        assert len(v)==len(index)*len(keep)
        for method in keep:
            g=v[v.method==method].set_index('id')
            assert g.index.is_unique and list(g.index)==[r['id'] for r in index]
            assert list(g.group)==[r['group'] for r in index]
            data[method,s]=g
    anchor=data[METHODS[0],0]
    for g in data.values():
        for k in ['area','group','positive_paths','negative_paths']:
            assert anchor[k].equals(g[k])
    for label in PLAN['scopes']:
        ids=[r['id'] for r in index if ('LSU_test' if r['ds']=='LSU' else 'Concrete400_'+r['original_split'])==label]
        yield label,{k:v.loc[ids] for k,v in data.items()}
def main():
    audits={};scores=[];contrasts=[];tests=[];groups=[];hashes={}
    for label,data in cells(audits):
        arr={k:one(v) for k,v in data.items()}
        scores.extend(dict(scope=label,method=m,origin='public' if s==0 else 'local',checkpoint=s if s else 'author',**row) for (m,s),row in arr.items())
        for b in METHODS:
            for a in controls:
                for s in SEEDS:
                    contrasts.append(dict(scope=label,A=a,B=b,local_seed=s,**{k:arr[a,s][k]-arr[b,0][k] for k in Y}))
        z=[];descr=[]
        group=data[METHODS[0],0].group
        labels=np.array(sorted(group.unique()))
        for a in C:
            mean=sum(data[a,s][X] for s in SEEDS)/len(SEEDS)
            for b in METHODS:
                diff=mean-data[b,0][X]
                grouped=diff.groupby(group).mean().reindex(labels)
                for m in X:
                    info=dict(scope=label,A=a,B=b,metric=m)
                    descr.append(dict(**info,n_images=diff[m].notna().sum(),image_delta=diff[m].mean()))
                    z.append(grouped[m].to_numpy(float))
                    for name,value in zip(labels,z[-1]):groups.append(dict(**info,group=name,delta=value))
        v,h=randomize(np.column_stack(z));hashes[label]=h
        tests.extend(dict(**x,**y) for x,y in zip(descr,v,strict=True))
    tables={}
    for name,rows in {'systems':scores,'contrasts':contrasts,'flips':tests,'groups':groups}.items():
        key='csbsr_'+name
        write(pd.DataFrame(rows),key)
        tables[key]=sha('results/stats/'+key+'.csv')
    assert (len(scores),len(contrasts),len(tests))==(66,216,72)
    write_json(AUD/'verification.json',dict(tables=tables,sources=audits,swaps=hashes,seal=sha(AUD/'seal.json')))
    x=pd.DataFrame(scores)
    print(x[x.method.isin(METHODS+C)].groupby(['scope','method'])[Y[:2]+X[1:]].mean().round(6).to_string())
def check():
    v,_=randomize(np.array([[.3,1,1,np.nan],[.5,-1,np.nan,np.nan],[.1,0,2,np.nan]]))
    assert v[0]['p_two_sided']==.25 and v[1]['p_two_sided']==1 and v[2]['p_two_sided']==.5 and v[3]['scene_groups']==0
    g=np.ones((80,1));v,h=randomize(g)
    assert v[0]['p_two_sided']==.00001 and h==randomize(-g)[1]
    print('sign checks passed')
if __name__=='__main__':
    if '--test' in sys.argv:check()
    else:main()
