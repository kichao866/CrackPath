"""Continuous interaction head and a deterministic four-way description of non-additivity.
Interaction sign is defined on counterfactual returns, not on paired areas alone.
"""
from common import *
from learn import *
from policy import adjust_node,adjust_edge,score_candidates
import csv,gzip
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix,f1_score
from protocol import RUN_ROOT
import pandas as pd
EPS=1.e-5
LABELS=['near_zero','synergy','redundancy','conflict']
def classify(a,b,z):
    # z is non-additivity. Redundancy means positive singletons with diminishing
    # returns, where joint execution still attains the better singleton.
    weaker=np.minimum(a,b);pair=a+b+z
    red=(z< -EPS)&(weaker>EPS)&(pair+EPS>=np.maximum(a,b))
    return np.select([np.abs(z)<=EPS,z>EPS,red],[0,1,2],3)
def rho(a,b):
    if len(a)<3 or a.std()==0 or b.std()==0:return np.nan
    return float(spearmanr(a,b).statistic)
@torch.inference_mode()
def run(seed,split,out):
    head,_=load_heads(seed)
    params=read_json(RUN_ROOT/'search.json')
    ids=np.array([r['id'] for r in select(split)])
    data=load_data(seed,split,'cpu')
    edges=[];groups=[]
    for start in range(0,len(ids),64):
        b=minibatch(data,slice(start,start+64));z=head(**graph_args(b))
        val=b['rewards'][...,0]-b['base'][:,:1]
        real_u=val[:,1:1+MAX_N];pred_u=adjust_node(z)
        u=adjust_edge(z);i,j=torch.where(z['edge_valid'])
        l,r=b['pair'][i,j].T
        columns={'id':ids[start+i.numpy()],'edge':j.numpy(),'left':l.numpy(),'right':r.numpy()}
        for k,t in [('u_i',real_u[i,l]),('u_j',real_u[i,r]),('I',b['inter'][i,j]),('est_i',pred_u[i,l]),('est_j',pred_u[i,r]),('est_I',u[i,j])]:
            columns[k]=t.numpy()
        edges.append(pd.DataFrame(columns))
        combos=(mask_counts(b['s'],MAX_SETS)&(z['count']>=3))
        m,n=torch.where(combos)
        mix=score_candidates(head,z,b['sub'],**params)
        groups.append(pd.DataFrame(dict(id=ids[start+m.numpy()],bits=b['sub'][m,n].numpy(),nodes=z['count'][m,n].numpy(),
               target=val[m,n].numpy(),sum_i=z['node_sum'][m,n].numpy(),sum_ij=z['pair_sum'][m,n].numpy(),
               group=z['group'][m,n].numpy(),search_score=mix[m,n].numpy())))
    edges=pd.concat(edges,ignore_index=True);groups=pd.concat(groups,ignore_index=True)
    actual=classify(edges.u_i,edges.u_j,edges.I)
    pred=classify(edges.est_i,edges.est_j,edges.est_I)
    edges['type']=np.array(LABELS)[actual];edges['predicted_type']=np.array(LABELS)[pred]
    dest=out/str(seed);dest.mkdir(exist_ok=True,parents=True)
    for name,df in [('edges',edges),('combinations',groups)]:
        df.to_csv(dest/(split+'_'+name+'.csv.gz'),index=False,float_format='%.8g',compression=dict(method='gzip',compresslevel=3))
    result=dict(seed=seed,split=split,eps=EPS,pairs=len(edges),multi=len(groups),rho=rho(edges.I,edges.est_I),
                mae=(edges.I-edges.est_I).abs().mean(),classification_accuracy=np.mean(actual==pred),
                macro_f1=f1_score(actual,pred,labels=[0,1,2,3],average='macro',zero_division=0))
    cm=confusion_matrix(actual,pred,labels=[0,1,2,3])
    for idx,key in enumerate(LABELS):
        result[key]=int(cm[idx].sum())
        for j,label in enumerate(LABELS):result[key+'_as_'+label]=int(cm[idx,j])
    for col in ['sum_i','sum_ij','group','search_score']:
        result[col+'_mae']=(groups.target-groups[col]).abs().mean()
        result[col+'_rho']=rho(groups.target,groups[col])
    print(seed,split,len(edges),len(groups),round(result['rho'],4),flush=True)
    return result
if __name__=='__main__':
    torch.set_num_threads(1)
    out=Path('results/diagnostics2')
    rows=[run(s,x,out) for s in SEEDS for x in ['train','val','dev']]
    pd.DataFrame(rows).to_csv(out/'interaction_summary.csv',index=False)
