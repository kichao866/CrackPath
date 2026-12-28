"""Sensitivity to route selection. Repeat on all fixed main predictions, 48 controls
and all eligible pairs between them, without changing the learned search or labels.
"""
from common import *
from concurrent.futures import ProcessPoolExecutor
from metrics import Reference,skeleton,binary,reference
from raw import evaluate_rows,Output
from paired import directory,unpack,cachekey
from operations import make_graph,apply
from budgets import main_folder,SEEDS
import cv2,pandas as pd
from analysis_tables import load,summarise,from_df,formal_pvalues,pair_frame,write
import sys
cv2.setNumThreads(0)
def reconstruct(r,seed,cut,bits):
    rgb,gt=read_pair(r)
    p,q,f,g=unpack(directory('segformer',seed)/cachekey(r))
    graph,ops,a,b=make_graph(p,q,f,g,degrade(rgb,r['id']),cut)
    assert not (bits>>len(graph['nodes']))
    m=apply(a,ops,bits)
    return rgb,gt,dict(bicubic=a,real=b,crackpath=m)
def one(args):
    r,seed,cut,bits,expected=args
    rgb,gt,preds=reconstruct(r,seed,cut,bits)
    dense=Reference(binary(gt),skeleton(gt),48,1128)
    z=evaluate_rows(r,rgb,gt,preds,'bicubic',ref_override=dense)
    for row in z[0]:
        i,j,k=expected[row['method']]
        assert (row['tp'],row['fp'],row['fn'])==(i,j,k)
    return z
def run(seed):
    dest=Path('results/dense')/str(seed)
    if (dest/'complete.json').exists():return
    src=main_folder(seed);meta=read_json(src/'complete.json')
    cut=meta['threshold']
    d=pd.read_csv(src/'decisions.csv.gz').set_index('id')
    labels=pd.read_csv(src/'images.csv.gz',usecols=['method','id','tp','fp','fn'])
    wanted={}
    for row in labels.itertuples():
        if row.method in ('bicubic','real','crackpath'):wanted.setdefault(row.id,{})[row.method]=(row.tp,row.fp,row.fn)
    records=select(['test','external'])
    args=[(r,seed,cut,int(d.loc[r['id'],'bits_crackpath']),wanted[r['id']]) for r in records]
    start=time.monotonic()
    with Output(dest) as output,ProcessPoolExecutor(7) as pool:
        for i,res in enumerate(pool.map(one,args,chunksize=2)):
            output.write(res)
            if i%200==0:print(seed,i,len(records),round(time.monotonic()-start,2),round(space(12),2),flush=True)
        assert output.count==len(records)
        output.finish(dict(seed=seed,anchors=48,pairs=1128,threshold=cut,methods=['bicubic','real','crackpath'],pixel_count_check=True))
def analyse():
    x=load('results/dense')
    summarise(list(from_df(x,'dense_paths')),'dense_paths')
    write(formal_pvalues(list(pair_frame(x,'crackpath',['bicubic','real'],'dense_paths'))),'paired_dense_paths')
if __name__=='__main__':
    for v in sys.argv[1:]:
        if v=='analyse':analyse()
        else:run(int(v))
