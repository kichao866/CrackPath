"""Control for batch-dependent rounding in AMP. Uses only 32 source validation images per seed.
No change to trained weights, prespecified tests, or deployment defaults.
"""
from common import *
import torch,cv2,pandas as pd
from check_pipeline import chosen_rows
from deployment import Pipeline
from paired import directory,unpack,cachekey,restore_rgb
from operations import make_graph,apply
from policy import choose,to_inputs
def features(pipe,lr,p,q,f,g):
    graphs=[];ops=[];bases=[]
    for i in range(len(lr)):
        graph,op,a,b=make_graph(p[i],q[i],f[i],g[i],lr[i],pipe.thr)
        graph.update(pre=np.zeros((10,32,32),np.float32),global_x=np.zeros(20,np.float32))
        graphs.append(graph);ops.append(op);bases.append(a)
    return graphs,ops,bases
def process(pipe,x,single=False):
    graphs,ops,bases=x
    if single:flags=np.array([choose(pipe.graph,to_inputs([g]),pipe.params)[0][0].item() for g in graphs])
    else:flags=choose(pipe.graph,to_inputs(graphs),pipe.params)[0].numpy()
    masks=np.stack([apply(b,op,int(k)) for b,op,k in zip(bases,ops,flags)])
    return flags,masks,np.stack(ops)
def frac(a,b):return (a!=b).reshape(len(a),-1).mean(-1)
def mae(a,b):return abs(a.astype(float)-b.astype(float)).reshape(len(a),-1).mean(-1)
@torch.inference_mode()
def examine(seed):
    rows=chosen_rows()
    pipe=Pipeline(seed,4)
    lr=np.stack([degrade(read_pair(r)[0],r['id']) for r in rows])
    pre=pipe.preprocess(lr)
    cache=np.stack([cv2.imread(f'cache/sr/real/{r["id"]}.png')[...,::-1] for r in rows])
    p,q,f,g=[np.stack(t) for t in zip(*(unpack(directory('segformer',seed)/cachekey(r)) for r in rows))]
    saved=features(pipe,lr,p,q,f,g)
    bits,masks,regs=process(pipe,saved,True)
    out=[]
    def comparison(test,bs,x,t,r,a,b,graphs=None):
        pred,merged,regions=process(pipe,graphs or features(pipe,lr,t,r,a,b))
        metrics=dict(sr_byte_disagreement=frac(x,cache),sr_mae=mae(x,cache),
                     base_probability_byte_disagreement=frac(t,p),sr_probability_byte_disagreement=frac(r,q),
                     pre_feature_mae=mae(a,f),sr_feature_mae=mae(b,g),
                     base_pixel_disagreement=frac(t>=pipe.thr,p>=pipe.thr),post_pixel_disagreement=frac(r>=pipe.thr,q>=pipe.thr),
                     region_id_disagreement=frac(regions,regs),bits_equal=pred==bits,mask_disagreement=frac(merged,masks),
                     mask_equal=frac(merged,masks)==0)
        for i,row in enumerate(rows):
            out.append(dict(seed=seed,id=row['id'],ds=row['ds'],test=test,batch=bs,**{k:w[i] for k,w in metrics.items()}))
    comparison('batched_graph_only',32,cache,p,q,f,g,saved)
    for bs in (1,4,8,12,16):
        pipe.bs=bs; t,a=pipe.segment(pre);r,b=pipe.segment(cache)
        comparison('cached_sr',bs,cache,t,r,a,b)
        xs=[]
        for i in range(0,len(lr),bs):
            xs.append(restore_rgb(pipe.model,'real',torch.as_tensor(lr[i:i+bs],device='cuda')).cpu().numpy())
        x=np.concatenate(xs)
        o,h=pipe.segment(x)
        comparison('online',bs,x,t,o,a,h)
        if bs in (4,8):
            pipe.bs=8
            st,sa=pipe.segment(pre);sr,sb=pipe.segment(x)
            comparison('seg8_sr_varied',bs,x,st,sr,sa,sb)
    pipe.close()
    frame=pd.DataFrame(out)
    frame.to_csv(f'results/audit/precision_{seed}.csv',index=False)
    return frame
if __name__=='__main__':
    torch_setup(42,.18)
    summaries=[]
    for seed in SEEDS:
        frame=examine(seed)
        summaries.append(frame)
        print(seed,'completed',flush=True)
    frame=pd.concat(summaries)
    average=frame.groupby(['test','batch']).mean(numeric_only=True).drop(columns=['seed'])
    average.to_csv('results/audit/precision_means.csv')
    print(average[['sr_byte_disagreement','base_pixel_disagreement','post_pixel_disagreement','bits_equal','mask_disagreement','mask_equal']].round(7).to_string())
