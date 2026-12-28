"""Exercise actual conditional SR and compare the online and offline implementations on source validation."""
from common import *
import torch,cv2,sys,pandas as pd
from paired import directory,cachekey,unpack
from deployment import Pipeline,tiles,stitch
from operations import make_graph,apply,budget_inputs
from policy import choose,to_inputs
from protocol import PROTOCOL
def chosen_rows():
    rows=select('val','CRACK500')[::14][:24]+select('val','S2DS')[::10][:8]
    assert len(rows)==32 and all(r['split']=='val' for r in rows)
    return rows
def offline(pipe,row,x):
    folder=directory('segformer',pipe.seed)
    p,q,f,g=unpack(folder/cachekey(row))
    graph,ops,a,b=make_graph(p,q,f,g,x,pipe.thr)
    graph['pre'],graph['global_x']=budget_inputs(x,p,f,pipe.thr)
    bits=choose(pipe.graph,to_inputs([graph]),pipe.params)[0][0].item()
    m=apply(a,ops,bits)
    c=np.where(m!=a,q,p)
    return p,c,bits
@torch.inference_mode()
def run(seed):
    assert PROTOCOL==2
    torch_setup(seed,.25)
    rows=chosen_rows()
    x=np.stack([degrade(read_pair(r)[0],r['id']) for r in rows])
    pipe=Pipeline(seed,4)
    pre,post,bits=map(np.asarray,zip(*(offline(pipe,r,z) for r,z in zip(rows,x))))
    history=[];event=[]
    def hook(mod,inps,outputs):
        event.append(tuple(inps[0].shape))
    handle=pipe.model.register_forward_hook(hook)
    positive=set();base=None
    for b in (0,25,50,75,100):
        event.clear()
        m,stats,p,idx,flags=pipe.infer(x,b/100,return_base=True)
        if base is None:base=p.copy()
        else:assert np.array_equal(base,p)
        assert len(set(idx))==len(idx)==sum(v[0] for v in event)==len(x)*b//100==stats['restored_tiles']
        assert set(idx).issuperset(positive)
        positive=set(idx)
        passed=np.isin(np.arange(len(x)),idx)
        assert np.array_equal(m[~passed],p[~passed])
        if not b:assert not event and stats['sr_and_segment_ms']==0 and stats['graph_ms']==0
        def disagreement(a,b):
            return float(np.mean((a>=pipe.thr)!=(b>=pipe.thr))) if len(a) else 0.
        offline_bits=bits[idx]
        agreement=float(np.mean(flags==offline_bits)) if len(idx) else None
        history.append(dict(seed=seed,budget=b,images=len(x),restored=len(idx),observed_SRVGG_calls=len(event),observed_SRVGG_batch_sizes=[i[0] for i in event],
                   pre_pixel_disagreement=disagreement(pre,p),active_pixel_disagreement=disagreement(post[passed],m[passed]),
                   active_plan_agreement=agreement,unchosen_outputs_unchanged=True,nested=True,source_ids=[rows[i]['id'] for i in idx]))
    handle.remove()
    # Overlap, edge coverage, constant reproduction and the single-pixel padding case.
    for h,w in ((31,14),(128,128),(500,576),(211,119)):
        lr=np.full((h,w,3),200,'uint8')
        t,locations=tiles(lr)
        z=stitch([np.full((512,512),137,'uint8') for _ in locations],locations,(h*4,w*4))
        assert z.shape==(h*4,w*4) and (z==137).all()
    pipe.close()
    write_json('results/audit/pipeline_'+str(seed)+'.json',history)
    print(seed,[(row['restored'],round(row['active_pixel_disagreement'],8),row['active_plan_agreement']) for row in history],flush=True)
if __name__=='__main__':
    for s in SEEDS:run(s)
