"""Post-hoc diagnostics for the frozen local action and transition estimators."""
from common import *
from analysis_tables import scopes,write,intervals
from operation_review import read,verify,check_arrays
from interaction_audit import classify,LABELS
from diagnostics import reg
import pandas as pd,sys
from sklearn.metrics import confusion_matrix
def confusion(actual,pred,names,meta):
    if actual.ndim==1:cm=confusion_matrix(actual,pred,labels=np.arange(len(names)))
    else:
        cm=np.zeros((len(names),len(names)),np.int64)
        for i in range(len(names)):cm[:,i]=np.rint(actual[pred==i].sum(0)).astype(np.int64)
    tp=cm.diagonal();den=cm.sum(0)+cm.sum(1)
    f1=np.divide(2.*tp,den,out=np.zeros_like(tp,float),where=den>0)
    out=dict(**meta,observations=int(cm.sum()),accuracy=tp.sum()/cm.sum() if cm.sum() else np.nan,
        macro_f1=f1.mean() if cm.sum() else np.nan)
    rows=[]
    for k,s in enumerate(names):
        out['f1_'+s]=f1[k]
        out['true_'+s]=cm[k].sum()
        for j,z in enumerate(names):rows.append(dict(**meta,actual=s,predicted=z,count=int(cm[k,j])))
    return out,rows
def summarize(seed,data,rows):
    regrows=[];classrows=[];counts=[];control=[]
    assert data['id'].tolist()==rows.id.tolist()
    for scope,df in scopes(rows):
        idx=df.index.to_numpy()
        key=dict(scope=scope,seed=seed)
        d={n:v[idx] for n,v in data.items() if n not in ['offset','x','edge','impact']}
        n,e,s=(d[k] for k in ('n','e','s'))
        val=d['rewards'][:,:,0].astype(float)-d['rewards'][:,:1,0]
        deployed=d['deployed'][:,:,0]-d['rewards'][:,:1,0]
        mask=np.arange(112)<s[:,None]
        i,j=np.where(np.arange(14)<n[:,None])
        if len(i):
            true=val[i,j+1];prediction=d['node_pred'][i,j]
            regrows.append(dict(**key,head='node',**reg(true,prediction)))
            for typ,head in enumerate(['path','non_link']):
                votes=d['votes'][i,j,typ];pred=d['state_pred'][i,j,typ]
                use=votes.sum(1)>0
                if not use.any():continue
                out,cm=confusion(votes[use],pred[use].argmax(1),['00','01','10','11'],dict(**key,task=head))
                classrows.append(out);counts.extend(cm)
        i,j=np.where(np.arange(42)<e[:,None])
        if len(i):
            a,b=d['pair'][i,j].T
            single_a=val[i,1+a];single_b=val[i,1+b]
            actual_pair=val[i,1+n[i]+j]
            real=actual_pair-single_a-single_b
            pred=d['I_pred'][i,j]
            first=d['node_pred'][i,a];second=d['node_pred'][i,b]
            for head,p,t in [('interaction',pred,real),('pair_additive',first+second,actual_pair),('pair_interactive',first+second+pred,actual_pair)]:
                regrows.append(dict(**key,head=head,**reg(t,p)))
            typ=classify(single_a,single_b,real)
            estimated=classify(first,second,pred)
            out,cm=confusion(typ,estimated,LABELS,dict(**key,task='interaction'))
            classrows.append(out);counts.extend(cm)
        multi=mask&(np.arange(112)>(n+e)[:,None])
        for field in ['node_sum','pair_sum','multi_pred','score']:
            if not multi.any():continue
            regrows.append(dict(**key,head=field,**reg(val[multi],d[field][multi])))
        oracle=np.where(mask,val,-np.inf).max(1)
        library_selected=np.where(mask,d['score'],-np.inf).argmax(1)
        chosen=val[np.arange(len(val)),library_selected]
        actual=deployed[:,0]
        plan=d['plan'][:,0]
        control.append(dict(**key,images=len(n),nodes=n.sum(),pairs=e.sum(),multi=multi.sum(),total_candidates=s.sum(),eligible=int((n>0).sum()),
            any_edits=int((plan>0).sum()),above_oracle=int((actual>oracle+2.e-6).sum()),
            outside_library=int((~((d['sub']==plan[:,None])&mask).any(axis=1)).sum()),
            raw_restoration=(d['full'][:,0]-d['rewards'][:,0,0]).mean(),enumerated_best=oracle.mean(),enumerated_predicted=chosen.mean(),
            deployed=actual.mean(),independent=deployed[:,2].mean(),pair=deployed[:,1].mean(),
            helpful=int((actual>1.e-5).sum()),harmful=int((actual< -1.e-5).sum()),
            joint_differs=int((plan!=d['plan'][:,1]).sum()),pair_differs=int((d['plan'][:,1]!=d['plan'][:,2]).sum())))
    return regrows,classrows,counts,control
def run(trial=False):
    groups=[[],[],[],[]];checks=[]
    for s in ([3407] if trial else SEEDS):
        if not trial:checks.append(verify(s))
        root=Path('tmp/trace_try' if trial else 'results/operations')/str(s)
        data=read(root);check_arrays(data)
        rows=pd.DataFrame(select('val')[::17]+select('dev')[::8] if trial else select(['test','external']))
        for dest,k in zip(groups,summarize(s,data,rows)):dest.extend(k)
        del data
    for name,records,key in zip(['local_regression','local_classification','local_confusion','local_utility'],groups,
                                    [['head'],['task'],['task','actual','predicted'],[]]):
        df=pd.DataFrame(records)
        print(name,len(df),flush=True)
        if not trial:
            write(df,name+'_seeds');write(intervals(df,['scope',*key]),name+'_summary')
        elif name=='local_utility':print(df.round(4).to_string(index=False))
    if not trial:write_json('results/audit/candidates.json',checks)
if __name__=='__main__':run('--trial' in sys.argv)
