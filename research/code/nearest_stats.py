"""Reconstruct every conditional ceiling. No assumption of independence between seeds."""
from negative_verify import ROOT,get,LOC,source,scopes
from relay import reveal
import csv,sys
from collections import Counter
D=LOC+'nearest/'
REPORT='results/stats/nearest_limits.csv'
SEEDS=(42,3407,2026)
LIMITS=(0,1,16,64,256,1024,4096,16384,29241)
def cases():
    for panel in ['original','extra']:
        data=[d for d in get('data/index/manifest.json' if panel=='original' else 'results/audit/capture_index.json') if d['split']!='train']
        endpoints=reveal(LOC+'relay_'+panel+'.csv.gz')
        for s in SEEDS:
            for u,v in zip(data,source(LOC+panel+'_'+str(s)+'.csv.gz'),strict=True):
                k=u['id'];assert k==v['id']
                n=int(v['P']);edges=endpoints.get(k,[])
                assert n==len(edges)
                distances=[(i//512-j//512)**2+(i%512-j%512)**2 for i,j in edges]
                assert all(d>=9 for d in distances)
                prior=int(v['near_contact']);start=int(v['near_start'])
                assert 0<=start<=prior<1<<n and not start&~prior
                indices=[i for i in range(n) if (prior^start)>>i&1]
                yield panel,s,u,v,indices,distances,edges
def build(write=False):
    series={};src=source(D+'routes.csv.gz');ix=offset=nr=0
    for panel,s,u,v,ids,ds,_ in cases():
        matched=int(v['near_start']);old=int(v['P'])-matched.bit_count()
        feasible=int(v['near_union_certified'])&~matched
        a=Counter(images=1,positive=int(v['P']),missed=old,candidates=len(ids),images_with_cases=int(bool(ids)),
                  filtered=feasible.bit_count(),no_small_island=0,cp_add_limit=0,cp_component_limit=0,
                  combined_cp=0,original_components=0,initial_area_as_additions=0,area_only_cp=0,area_only_zero=0)
        a.update({'add_'+str(k):0 for k in LIMITS})
        for j in ids:
            row=next(src)
            assert row['panel']==panel and row['id']==u['id']
            t={k:int(w) for k,w in row.items() if k not in ('panel','id')}
            assert (t['seed'],t['case'],t['offset'],t['route'])==(s,ix,offset,j)
            n=t['samples'];req=(7*n+9)//10;cost=t['price'];count=t['final_components']
            assert ds[j]==t['distance2'] and count-cost==t['anchored_components']==int(ds[j]>=36)
            assert 0<=t['area_price']<=cost<=29241
            assert t['need']==req and t['covered']<req<=n and 0<=t['covered']<=t['closed']<=n
            assert (t['closed']>=req)==(cost==0)==(t['area_price']==0)
            assert cost==0 or not feasible>>j&1
            assert t['cp_added']==int(v['cp_added']) and t['baseline_area']==int(v['base_area'])
            assert t['components_a']>0
            a['no_small_island']+=int(cost==0)
            a['cp_add_limit']+=int(cost<=t['cp_added'])
            a['cp_component_limit']+=int(count<=t['components_cp'])
            a['combined_cp']+=int(cost<=t['cp_added'] and count<=t['components_cp'])
            a['original_components']+=int(count<=t['components_a'])
            a['initial_area_as_additions']+=int(cost<=t['baseline_area'])
            a['area_only_cp']+=int(t['area_price']<=t['cp_added'])
            a['area_only_zero']+=int(t['area_price']==0)
            for k in LIMITS:a['add_'+str(k)]+=int(cost<=k)
            offset+=n;nr+=1
        if ids:ix+=1
        assert a['filtered']<=a['no_small_island']==a['add_0']<=a['cp_add_limit']<=a['area_only_cp']<=a['candidates']==a['add_29241']
        assert a['combined_cp']<=min(a['cp_add_limit'],a['cp_component_limit'])
        for scope in scopes(u):series.setdefault((scope,s),Counter()).update(a)
    assert next(src,None) is None and len(series)==45
    def totals(where):
        z=sum((v for (k,s),v in series.items() if k in where),Counter())
        return {k:z[k] for k in a}
    main=totals({'ALL'})
    both=totals({'ALL','source_val','CFD','PaveCrack1300','Concrete400_train','Concrete400_validation','LSU_test'})
    assert main['positive']==258729 and main['missed']==193606 and main['candidates']==1022 and main['filtered']==15
    assert both['positive']==427623 and both['missed']==303978 and both['filtered']==58
    assert (nr,ix)==(both['candidates'],both['images_with_cases'])
    file=ROOT/REPORT
    if write:
        with file.open('x',encoding='utf8',newline='') as stream:
            writer=csv.writer(stream,lineterminator='\n')
            writer.writerow(['scope','seed',*a])
            for (tag,s),r in sorted(series.items()):writer.writerow([tag,s,*[r[k] for k in a]])
    for r in source(REPORT):
        pair=r.pop('scope'),int(r.pop('seed'))
        assert {k:int(w) for k,w in r.items()}==dict(series.pop(pair))
    assert not series
    return REPORT,dict(six=main,all=both,samples=offset)
if __name__=='__main__':print(build()[1])
