"""Separate search failures from errors in the learned score for the published 14-node proposal sets."""
from common import *
from analysis_tables import load,write,intervals,formal_pvalues,pair_frame,from_df,scopes,summarise
from exhaustive_review import audit
import pandas as pd
DEST=Path('results/exhaustive')
def summary(r,seed,scope):
    cp=r.utility_crackpath;ind=r.utility_independent;ex=r.utility_exact_multi
    alt=r.utility_ideal_full;changed=r.adjusted_plan==1
    search=(r.score_gap>1.e-7)
    return dict(scope=scope,seed=seed,images=len(r),eligible=(r.n>0).sum(),subsets=r.subsets.sum(),mean_subsets=r.subsets.mean(),
         library_fraction=r.s.sum()/r.subsets.sum(),positive_plans=(r.positive_plans.sum()/r.subsets.sum()),
         harmful_plans=r.negative_plans.sum()/r.subsets.sum(),improvable=(alt>r.base_u+1.e-5).mean(),
         picked_true_best=r.agreement_with_best.mean(),actual_percentile=r.actual_centile.mean(),search_error=search.mean(),
         exact_changed=(r.bits_crackpath!=r.bits_exact_multi).mean(),pair_search_error=(r.pair_score_gap>1.e-7).mean(),
         mean_score_shortfall=r.score_gap.mean(),mean_utility_effect_of_exact=(ex-cp).mean(),
         exact_help_fraction=(ex>cp+1.e-5).mean(),exact_harm_fraction=(ex<cp-1.e-5).mean(),
         full_regret=(alt-cp).mean(),remaining_regret=(alt-ex).mean(),loss_from_library=r.candidate_gap.mean(),
         gain_actual=(cp-r.base_u).mean(),gain_ideal=(alt-r.base_u).mean(),
         different=changed.mean(),different_independent=int(changed.sum()),changed_pair=r.reordered_multi.mean(),
         beats_independent=(cp>ind+1.e-5).mean(),worse_than_independent=(cp<ind-1.e-5).mean(),
         drop_on_switched=(cp[changed]-ind[changed]).mean(),expected_switch=r.estimate_vs_independent.mean(),
         true_switch=(cp-ind).mean(),true_linear=r.selection_linear.mean(),true_pair=r.selection_pair.mean(),true_other=r.selection_other.mean())
def activations(data):
    i=data['n']
    counts=np.select([i==0,i<=4,i<=9,i<=13],['0','1–4','5–9','10–13'],'14')
    delta=data.utility_crackpath-data.utility_independent
    treatment=np.select([data.adjusted_plan==0,delta>1.e-5,delta< -1.e-5],['unchanged','helpful','harmful'],'tie')
    for name,m in [('nodes',counts),('switch',treatment)]:
        for label,g in data.groupby(m):yield name,label,g
def diagnostics(trial=False):
    info={};data=[];slices=[]
    for s in ((3407,) if trial else SEEDS):
        root=(Path('tmp/subsets') if trial else DEST)/str(s)
        info[str(s)]=audit(root,Path('results/operations')/str(s))
        d=pd.read_csv(root/'decisions.csv.gz')
        d['split']=np.where(d.ds.isin(DOMAINS),'test','external')
        assert read_json(root/'complete.json')['all_subsets']==info[str(s)]['enumerated']
        for scope,g in scopes(d):
            out=summary(g,s,scope)
            np.testing.assert_allclose(out['true_switch'],out['true_linear']+out['true_pair']+out['true_other'],atol=1.e-11)
            np.testing.assert_allclose(out['full_regret'],out['remaining_regret']+out['mean_utility_effect_of_exact'],atol=1.e-11)
            data.append(out)
            if scope=='ALL':
                for key,label,sub in activations(g):slices.append(dict(condition=key,level=label,**summary(sub,s,scope)))
    t=pd.DataFrame(data)
    print(t[t.scope=='ALL'][['seed','images','subsets','search_error','gain_actual','gain_ideal','true_switch','true_linear','true_pair','true_other']].round(7).to_string(index=False))
    if trial:return
    write_json('results/audit/exhaustive.json',info)
    write(t,'search_seeds');write(intervals(t,['scope']),'search_summary')
    w=pd.DataFrame(slices);write(w,'search_slices_seeds');write(intervals(w,['scope','condition','level']),'search_slices_summary')
    frame=load(DEST)
    summarise(list(from_df(frame,'exhaustive')),'exhaustive')
    tests=[]
    for a,b in [('exact_pair','pair'),('exact_multi','crackpath'),('exact_multi','independent')]:
        tests.extend(pair_frame(frame,a,[b],'exhaustive_predicted'))
    write(formal_pvalues(tests),'paired_exhaustive')
if __name__=='__main__':
    import sys
    diagnostics('--trial' in sys.argv)
