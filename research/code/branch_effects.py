"""Within-image factorial effects for post-restoration specialization and candidate-risk supervision.
The interaction is a difference of differences, not half of it. Same learned policy budget per cell.
"""
from common import *
from branch_stats import TEST,allocate
from paired_endpoints import ENDPOINTS,pack
from analysis_tables import scopes,write,intervals,formal_pvalues,TABLE
import pandas as pd
def run():
    store={};output=[];paired=[]
    cols=['id','ds','split','group','seed']
    for seed in SEEDS:
        for q,d in allocate(TEST/str(seed)):
            if q in (50,100):store.setdefault(q,[]).append(d.assign(seed=seed)[cols+['method']+ENDPOINTS])
    for q,parts in store.items():
        d=pd.concat(parts,ignore_index=True)
        a,b,c,e=[d[d.method==method].set_index(cols)[ENDPOINTS].sort_index() for method in
               ('shared_standard','shared_guard','specialized_standard','specialized_guard')]
        assert a.index.is_unique and a.index.equals(b.index) and a.index.equals(c.index) and a.index.equals(e.index)
        for name,high,low in [('specialized',(c+e)*.5,(a+b)*.5),('guard',(b+e)*.5,(a+c)*.5),('interaction',e-c,b-a)]:
            x=pd.concat([high.reset_index().assign(method=name+'_high'),low.reset_index().assign(method=name+'_low')],ignore_index=True)
            paired.extend(pack(x,'branch_2x2_'+str(q),name+'_high',[name+'_low'],ENDPOINTS))
            for label,frame in scopes((high-low).reset_index()):
                for seed,g in frame.groupby('seed'):
                    output.append(dict(seed=seed,budget=q,scope=label,effect=name,**g[ENDPOINTS].mean().to_dict()))
    out=pd.DataFrame(output)
    tests=formal_pvalues(paired)
    check=pd.read_csv(TABLE/'paired_branch.csv')
    check=check[check.A=='guard_effect_specialized'].copy()
    check['experiment']=check.experiment.str.replace('post_branch_','branch_2x2_')
    join=check.merge(tests[tests.A=='interaction_high'],on=['experiment','scope','metric'],validate='one_to_one')
    assert len(join)==len(check)>0
    np.testing.assert_allclose(join.delta_A_minus_B_x,join.delta_A_minus_B_y,atol=1e-8,rtol=1e-8)
    write(out,'branch_effects_seeds')
    write(intervals(out,['budget','scope','effect']),'branch_effects_summary')
    write(tests,'paired_branch_effects')
    print('branch 2x2',len(out),len(tests),len(join))
if __name__=='__main__':run()
