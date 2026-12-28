"""Exact counterfactuals for the local interactive review. No original photographs included."""
from common import *
from budgets import main_folder
from operation_review import read,labels,edited
from predictions import Reader
from metrics import reference,ACTION
from exhaustive_review import load,recover
import pandas as pd
CASES=Path('results/cases')
def make():
    seed=3407
    op=Path('results/operations')/str(seed)
    ex=Path('results/exhaustive')/str(seed)
    trace=pd.read_csv('results/plots/00_decision_trace_source.csv')
    tag=trace.loc[trace.plotted==1,'id'].item()
    rows=[('trace',tag)]
    other=pd.read_csv(CASES/'illustrated_cases.csv')
    rows.extend(zip(other['case'],other.id))
    assert len({r[1] for r in rows})==5
    entries={r['id']:r for r in select(['test','external'])}
    selected=read(op)
    idx={uid:i for i,uid in enumerate(selected['id'])}
    exact,pointers=load(ex)
    bundle={};meta=[];error=0.;total=0
    decisions=pd.read_csv(main_folder(seed)/'decisions.csv.gz').set_index('id')
    with (op/'regions.zst').open('rb') as stream,Reader(main_folder(seed)) as masks,(ex/'utility.zst').open('rb') as store:
        for key,uid in rows:
            i=idx[uid];r=entries[uid]
            assert r['ds']!='S2DS' and exact.id.iloc[i]==uid
            n=int(selected['n'][i]);e=int(selected['e'][i])
            regions=labels(stream,selected['offset'],i)
            base=masks.read(uid,'bicubic');post=masks.read(uid,'crackpath')
            cp,pair,ind=[int(v) for v in selected['plan'][i]]
            assert np.array_equal(edited(base,regions,cp),post)
            _,y=read_pair(r)
            ref=reference(y)
            plans=np.arange(1<<n,dtype='int32')
            rewards=np.asarray(ref.actions(base,regions.astype('int32'),plans))
            stored=recover(store,pointers,i,n)
            err=np.max(np.abs(rewards[:,0]-stored))
            assert np.array_equal(stored,rewards[:,0].astype('float32'))
            total+=len(plans);error=max(error,float(err))
            descriptor=selected['x'][i,:n]
            bundle[key+'_regions']=regions
            bundle[key+'_base']=base
            bundle[key+'_rewards']=rewards
            bundle[key+'_pairs']=selected['pair'][i,:e]
            bundle[key+'_node']=selected['node_pred'][i,:n]
            bundle[key+'_edge']=selected['I_pred'][i,:e]
            bundle[key+'_state']=selected['state_pred'][i,:n]
            meta.append(dict(id=uid,seed=seed,key=key,n=n,e=e,plans=len(plans),ds=r['ds'],cp=cp,pair=pair,independent=ind,
                        best=int(np.argmax(rewards[:,0])),best_iou=int(np.argmax(rewards[:,1])),
                        position=(descriptor[:,4:6]*512).round(3).tolist(),sign=descriptor[:,0].astype(int).tolist(),
                        pre_rank=float(decisions.loc[uid,'budget']),positive_paths=int(ref.details()[5]),negative_paths=int(ref.details()[6])))
            print(key,uid,len(plans),'error',err,flush=True)
    np.savez_compressed(CASES/'explorer.npz',**bundle)
    write_json(CASES/'explorer.json',dict(cases=meta,all_plans=total,columns=ACTION,max_f32_error=error,verified_rounded_exact=True))
if __name__=='__main__':make()
