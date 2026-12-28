"""Exact local intervention and attribution for the illustrated cases.
Shapley values are computed only within the selected set. They require GT labels.
They explain the measured effects in these examples and are not network inputs.
"""
from common import *
from case_review import CASE_SEED,DEST
from predictions import Reader
from budgets import main_folder
from operation_review import edited
from metrics import reference,score,ACTION
import itertools,pandas as pd,numpy as np,math
def run():
    rows=pd.read_csv(DEST/'illustrated_cases.csv')
    src={r['id']:r for r in select(['test','external'],DOMAINS+PRIMARY_EXTERNAL)}
    game=[];attribution=[];witnesses=[]
    with np.load(DEST/'illustrated_arrays.npz') as a,Reader(main_folder(CASE_SEED)) as reader:
        for i,r in rows.iterrows():
            uid=r.id;assay=int(r.route)
            _,y=read_pair(src[uid]);ref=reference(y)
            reg=a[f'row{i+1}_regions']
            base=reader.read(uid,'bicubic');post=reader.read(uid,'crackpath')
            bits=int(r.bits_crackpath);nodes=[k for k in range(14) if (1<<k)&bits]
            assert len(nodes)==int(r.chosen_nodes)
            assert np.array_equal(edited(base,reg,bits),post)
            outcomes={}
            for n in range(len(nodes)+1):
                for v in itertools.combinations(nodes,n):
                    flag=sum(1<<k for k in v);m=edited(base,reg,flag)
                    values,answers=ref.quick(m)
                    event=answers[assay][0] if assay>=0 else np.nan
                    row=dict(id=uid,case=r['case'],route=assay,bits=flag,selected_size=len(nodes),applied=n,
                             route_connected=event,**dict(zip(ACTION,values)))
                    game.append(row)
                    outcomes[flag]=np.array([*values,event])
            values=outcomes[bits]-outcomes[0]
            assert abs(values[0]-r.delta_utility)<2.e-8 and abs(values[1]-r.delta_iou)<2.e-8
            if not nodes:
                assert r['case']=='miss' and assay==-1
                continue
            assert abs(values[-1])==1
            minimal=min((k for k,w in outcomes.items() if w[-1]==outcomes[bits][-1]),key=lambda k:(k.bit_count(),k))
            for b in [0,minimal,bits]:
                w=outcomes[b]
                witnesses.append(dict(id=uid,case=r['case'],route=assay,selected_bits=bits,smallest_bits=minimal,actual_bits=b,
                                    smallest_count=minimal.bit_count(),actual_count=b.bit_count(),state=w[-1],utility=w[0]))
            contributions=[]
            for k in nodes:
                v=1<<k;others=[z for z in outcomes if not z&v]
                terms=[];weights=[]
                for flag in others:
                    t=flag.bit_count()
                    weights.append(1/(len(nodes)*math.comb(len(nodes)-1,t)))
                    terms.append(outcomes[flag|v]-outcomes[flag])
                assert np.isclose(sum(weights),1)
                phi=np.asarray(weights)@np.stack(terms)
                contributions.append(phi)
                single=outcomes[v]-outcomes[0];omit=outcomes[bits]-outcomes[bits^v]
                px=reg==k+1
                sign=1 if not base[px].any() else -1
                assert np.all(base[px]==int(sign<0))
                attribution.append(dict(id=uid,case=r['case'],route=assay,node_zero_based=k,region_code=k+1,edit=sign,area=int(px.sum()),
                       corrected=int((px&(post==y)).sum()),worsened=int((px&(post!=y)).sum()),
                       selected_bits=bits,smallest_witness=int(bool(minimal&v)),necessary_in_selected=int(bool(omit[-1])),
                       standalone_utility=single[0],conditional_utility=omit[0],standalone_route=single[-1],conditional_route=omit[-1],
                       shapley_route=phi[-1],**{'shapley_'+k:v for k,v in zip(ACTION,phi[:-1])}))
            np.testing.assert_allclose(np.stack(contributions).sum(0),values,atol=1.e-9)
    pd.DataFrame(attribution).to_csv(DEST/'regional_shapley.csv',index=False,float_format='%.12g')
    pd.DataFrame(game).to_csv(DEST/'selected_subsets.csv',index=False,float_format='%.12g')
    pd.DataFrame(witnesses).drop_duplicates().to_csv(DEST/'smallest_witnesses.csv',index=False,float_format='%.12g')
    print('executed',len(game),'subsets for',len(rows),'images;',len(attribution),'region attributions')
    print(pd.DataFrame(witnesses)[['case','selected_bits','smallest_bits','smallest_count']].drop_duplicates().to_string(index=False))
if __name__=='__main__':run()
