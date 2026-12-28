"""Feasibility outcomes, count denominators and matched contrasts. Uses only earlier frozen test elements."""
from common import *
from frontier_lock import AUD,seal,PLAN,sha
from frontier_read import METHODS,ORACLES
from analysis_tables import intervals,scopes,ratio,compare,write,TABLE
from statsmodels.stats.multitest import multipletests
import pandas as pd,sys
def read_data(folder=AUD):
    x=pd.concat([pd.read_csv(folder/f'{s}.csv.gz',float_precision='round_trip') for s in SEEDS],ignore_index=True)
    assert x.set_index(['id','seed','method']).index.is_unique
    assert tuple(x.method.unique())==METHODS
    x['subsets']=1<<x.n.to_numpy()
    x['connected']=x.positive.map(lambda a:int(a).bit_count())/x.P.replace(0,np.nan)
    x['false_link']=x.negative.map(lambda a:int(a).bit_count())/x.N.replace(0,np.nan)
    x['support']=(x.bits>0).astype(int)
    x['hidden']=(x.net_ok>x.route_ok).astype(int)
    return x
def whole(g):
    s=g.select_dtypes(include='number').sum()
    columns='tp fp fn P N repairs removed broken added net_ok route_ok pixel_ok joint_ok support hidden'.split()
    out={k:int(s[k]) for k in columns}
    out.update(images=len(g),groups=g.group.nunique(),iou=g.iou.mean(),micro_iou=ratio(s.tp,s.tp+s.fp+s.fn),
        positive_images=int((g.P>0).sum()),negative_images=int((g.N>0).sum()),connected=g.connected.mean(),false_link=g.false_link.mean(),
        repairs_per100=100*g.repairs.mean(),added_per100=100*g.added.mean(),broken_per100=100*g.broken.mean(),
        removed_per100=100*g.removed.mean(),edits=g.edits.mean(),joint_share=g.joint_ok.mean(),
        nontrivial_joint=int((g.joint_ok*g.support).sum()),subset_total=int(s.subsets))
    if g.method.iloc[0] in ORACLES:
        out.update(eligible=int(s.eligible),any_nonempty=int((g.eligible>1).sum()),fraction=s.eligible/s.subsets,mean_fraction=(g.eligible/g.subsets).mean())
    return out
def explain(t):
    def ratio0(x,y):return ratio(x.sum(),y.sum())
    t={m:g.sort_values('id').reset_index(drop=True) for m,g in t.groupby('method',sort=False)}
    X=t['bicubic'];O=t['unrestricted'];Y=t['joint'];Z=t['repairs'];A=t['crackpath'];V=t['veto']
    for m,g in t.items():assert X.id.equals(g.id)
    full=O.iou-X.iou;allowed=Y.iou-X.iou
    assert min(full)>=0 and min(allowed)>=0
    out=dict(images=len(Y),groups=Y.group.nunique(),nonempty_plan=int((Y.n>0).sum()),subsets=int(Y.subsets.sum()),
            free_improve=int((full>0).sum()),joint_improve=int((allowed>0).sum()),possible_repair=int((Z.repairs>0).sum()),
            headroom=full.mean(),joint_gain=allowed.mean(),joint_share=ratio0(allowed,full),
            line_gain=(t['route'].iou-X.iou).mean(),route_share=ratio0(t['route'].iou-X.iou,full),
            pixels_gain=(t['pixel'].iou-X.iou).mean(),pixels_share=ratio0(t['pixel'].iou-X.iou,full),
            deploy_changes=int((A.bits>0).sum()),deploy_acceptable=int(((A.bits>0)&(A.joint_ok==1)).sum()),
            deploy_positive=int((A.iou>X.iou).sum()),veto_improve=int((V.iou>X.iou).sum()),
            veto_gain=(V.iou-X.iou).mean(),veto_share=ratio0(V.iou-X.iou,allowed),
            hidden_net=int((t['net'].route_ok==0).sum()),silent_violations=int(A.hidden.sum()),
            repairs_at_iou=int(Y.repairs.sum()),available_repairs=int(Z.repairs.sum()),
            iou_cost_repair_priority=(Y.iou-Z.iou).mean())
    for method in ['veto','singleton','sequence','all_orders']:
        g=t[method]
        diff=Y.iou-g.iou
        assert min(diff)>=0
        out.update({method+'_cost':diff.mean(),method+'_price':ratio0(diff,allowed),
            method+'_suboptimal':int((diff>0).sum()),method+'_no_gain':int(((diff>0)&(g.iou==X.iou)).sum())})
    return out
def compute(x):
    scores=[];mechanisms=[];paired=[]
    for pop,rows in [('all',x),('positive',x[x.area>0]),('both',x[(x.P>0)&(x.N>0)])]:
        for scope,part in scopes(rows):
            for seed,g in part.groupby('seed',sort=False):
                desc=dict(seed=seed,population=pop,scope=scope)
                for m,v in g.groupby('method',sort=False):scores.append(dict(**desc,method=m,**whole(v)))
                mechanisms.append(dict(**desc,**explain(g)))
            for a,b in PLAN['contrasts']:
                paired.extend(compare(part,a,b,pop,scope,['iou','repairs','added','broken','removed']))
    q=pd.DataFrame(paired)
    q['population']=q['experiment']
    q['experiment']='frontier_'+q.population+'_'+q.metric
    q['p_holm']=np.nan
    for _,block in q.groupby(['experiment','scope','metric']):
        q.loc[block.index,'p_holm']=multipletests(block.p_paired_group_wilcoxon.to_numpy(),method='holm')[1]
    assert q.p_holm.notna().all()
    v=pd.DataFrame(scores);z=pd.DataFrame(mechanisms)
    return dict(frontier_seeds=v,frontier_summary=intervals(v,['population','scope','method']),
        frontier_mechanism_seeds=z,frontier_mechanism_summary=intervals(z,['population','scope']),paired_frontier=q)
def run(trial=False):
    if trial:
        tmp=pd.read_csv('tmp/frontier/3407.csv.gz')
        # Exercise the whole interface on a tiny fixture. No outputs are written as data.
        x=pd.concat([tmp.assign(seed=s) for s in SEEDS],ignore_index=True)
        x['subsets']=1<<x.n.to_numpy()
        for k,src,d in [('connected','positive','P'),('false_link','negative','N')]:x[k]=x[src].map(lambda a:int(a).bit_count())/x[d].replace(0,np.nan)
        x['support']=(x.bits>0).astype(int);x['hidden']=(x.net_ok>x.route_ok).astype(int)
        print('fixture rows',{k:len(v) for k,v in compute(x).items()});return
    sig=seal()
    tables=compute(read_data())
    files=[AUD/k for k in ['plan.json','seal.json','unit.json']]
    images=sets=masks=routes=0
    for s in SEEDS:
        files.extend(AUD/(str(s)+k) for k in ('.csv.gz','.json','.npz'))
        d=read_json(AUD/(str(s)+'.json'))
        assert d['seal']==sig and d['sha']==sha(AUD/(str(s)+'.csv.gz')) and d['obs']==sha(AUD/(str(s)+'.npz'))
        images+=d['images'];sets+=d['subsets'];masks+=d['native_masks'];routes+=d['route_decisions']
    assert images==17403 and sets==232288281
    for key,data in tables.items():
        path=TABLE/(key+'.csv')
        data.to_csv(path,index=False,float_format='%.15g')
        files.append(path)
    output=dict(images=images,subsets=sets,native_masks=masks,route_decisions=routes,files={str(k):sha(k) for k in files},tables={k:len(v) for k,v in tables.items()})
    write_json(AUD/'checks.json',output)
    print(output['tables'],masks,routes)
if __name__=='__main__':run('--trial' in sys.argv)
