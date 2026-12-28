"""Apply learned local edits, then consider both groups of omitted foreground changes.
All functions for selecting masks use model outputs and LR observations only.
"""
from common import *
from operations import apply,budget_inputs
from policy import choose,to_inputs
from crackpath import ranking
from examples import inputs_from_arrays
import cv2,torch
cv2.setNumThreads(0)
ACTIONS=['context','residual_add','residual_remove','residual_both','bicubic','post','union','intersection']
OUTPUTS=['residual_linear','residual_pair','endpoint_gate']
def summarize(m,p,q):
    b=m.astype(np.uint8)
    n,idx,stats,_=cv2.connectedComponentsWithStats(b,connectivity=8)
    area=int(b.sum())
    if area:
        large=stats[1:,cv2.CC_STAT_AREA]
        geom=[math.log1p(area),math.log(n),math.log1p(large.max()),float(large.max())/area,
              float((large<=5).sum())/len(large)]
        pk=p[m];qk=q[m]
        scalars=[pk.mean()/255,pk.std()/255,qk.mean()/255,qk.std()/255]
    else:geom=[0.]*5;scalars=[0.]*4
    return geom+scalars
@torch.inference_mode()
def rank(head,p,f,lr,thr):
    pre,raw=budget_inputs(lr,p,f,thr)
    bp=torch.from_numpy(pre.astype(np.float16))[None]
    br=torch.from_numpy(raw)[None]
    return float(ranking(head(bp,br))[0])
@torch.inference_mode()
def decision(g,operations,a,b,p,q,model,search):
    batch=to_inputs([g])
    z=model.encode(**{k:batch[k] for k in ('x','edge','pair','n','e')})
    bits,score=choose(model,batch,search,z)
    flag=int(bits.item());n=len(g['nodes']);e=len(g['pairs'])
    assert 0<=flag<1<<n and (operations>0).sum()<=np.count_nonzero(a^b)
    current=apply(a,operations,flag)
    plus=(1-a)&b;minus=a&(1-b)
    rem_plus=plus&(operations==0)
    rem_minus=minus&(operations==0)
    candidate=[current,current^rem_plus,current^rem_minus,current^rem_plus^rem_minus,a,b,a|b,a&b]
    masks=dict(zip(ACTIONS,candidate,strict=True))
    assert not np.any(rem_plus&current) and not np.any(rem_minus&(1-current))
    assert np.array_equal((current^a)&(operations==0),np.zeros_like(a))
    scalars=[n,e,flag.bit_count(),float(score.item()),int(a.sum()),int(b.sum()),int(current.sum())]
    # All embeddings are precomputed by the frozen graph on this image.
    avg=z['h'][0,:n].sum(0).numpy()/max(1,n)
    chosen=np.array([(flag>>j)&1 for j in range(n)],np.float32)
    focus=(chosen@z['h'][0,:n].numpy())/max(1,flag.bit_count())
    for v in [a,b,a&b,current,plus,minus,rem_plus,rem_minus,current^a]:
        scalars.extend(summarize(v.astype(bool),p,q))
    feats=np.concatenate([np.asarray(scalars),g['global_x'].ravel(),avg,focus]).astype('float32')
    assert feats.shape==(364,) and np.isfinite(feats).all()
    values=[hashlib.blake2b(v,digest_size=16).digest() for v in candidate]
    # Only one score may compete for a repeated physical mask.
    unique=sum((values.index(v)==j)<<j for j,v in enumerate(values))
    record=dict(n=n,e=e,bits_context=flag,score_context=float(score.item()),available=unique,
        area_a=scalars[4],area_b=scalars[5],area_context=scalars[6],
        all_add=int(plus.sum()),all_remove=int(minus.sum()),
        tail_add=int(rem_plus.sum()),tail_remove=int(rem_minus.sum()),chosen_add=int((current&plus).sum()),
        chosen_remove=int(((1-current)&minus).sum()))
    return masks,feats,record,batch
def targets(utility):
    first,add,remove,both,*fallback=utility
    return np.array([add-first,remove-first,both-add-remove+first,*[v-first for v in fallback]])
def choose_residual(delta,unique):
    a,b,h,*fallback=map(float,delta)
    assert len(fallback)==4 and unique&1
    y=[0.,a,b,(a+b)+h]+fallback
    free=[0.,a,b,a+b]
    def best(scores):
        return max((i for i in range(len(scores)) if unique>>i&1),key=lambda j:scores[j])
    return [best(free),best(y[:4]),best(y)]
def commit(masks,rec,delta):
    picked=choose_residual(delta,rec['available'])
    for name,j in zip(OUTPUTS,picked,strict=True):
        rec['decision_'+name]=j
        masks[name]=masks[ACTIONS[j]]
    for i,x in enumerate(delta):rec['gain_'+str(i)]=float(x)
    return picked
def flatten(est):
    offset=0;trees=[];roots=[]
    for comp in est.estimators_:
        tree=comp.tree_;roots.append(offset)
        v=tree.value[:,:,0]
        col=np.column_stack([tree.feature,tree.threshold,tree.children_left+offset,tree.children_right+offset,v])
        trees.append(col)
        offset+=len(col)
    return dict(roots=np.array(roots,dtype=np.int32),nodes=np.concatenate(trees))
def forest_read(file):
    with np.load(file,allow_pickle=False) as v:return {k:v[k] for k in ('roots','nodes')}
def forest(f,x):
    tab=f['nodes'];nodes=f['roots'].copy()
    for _ in range(11):
        ix=tab[nodes,0].astype(int)
        idx=np.flatnonzero(ix>=0)
        if not len(idx):break
        ids=nodes[idx]
        side=(x[ix[idx]]>tab[ids,1]).astype(np.int32)
        nodes[idx]=tab[ids,2+side].astype(np.int32)
    assert (tab[nodes,0]<0).all()
    return tab[nodes,4:].mean(0)
