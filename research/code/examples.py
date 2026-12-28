"""Supervision is computed offline on training/development pairs only. Inference uses operations.py exclusively."""
from common import *
from operations import *
from metrics import reference,transitions
from paired import unpack,cachekey,directory
from concurrent.futures import ProcessPoolExecutor
import gzip,sys,csv
from scipy.spatial import cKDTree
def inputs(r,folder,meta,with_mask=True,builder=make_graph):
    p,q,f,g=unpack(folder/cachekey(r))
    if with_mask:rgb,y=read_pair(r)
    else:raise ValueError('use inputs_from_arrays for unlabelled images')
    lr=degrade(rgb,r['id'],meta['scale'],meta['mode'])
    return inputs_from_arrays(p,q,f,g,lr,meta['thr'],builder=builder),y
def inputs_from_arrays(p,q,f,g,lr,thr,builder=make_graph):
    graph,ops,a,b=builder(p,q,f,g,lr,thr)
    graph['pre'],graph['global_x']=budget_inputs(lr,p,f,thr)
    graph['pre']=graph['pre'].astype(np.float16)
    return graph,ops,a,b
def path_assignment(ref,ops,states,n):
    # Node state-supervision uses genuine GT routes; never used as a node feature.
    paths=ref.paths();pos=ref.coords();votes=np.zeros((n,2,4),np.float32)
    if not n or not paths:return votes
    ys,xs=np.where(ops>0);tree=cKDTree(np.stack([ys,xs],1));ids=ops[ys,xs]-1
    for i,((a,b,l,negative),state) in enumerate(zip(paths,states)):
        if not negative:
            route=np.stack(np.divmod(np.array(pos[i],int),ops.shape[1]),1)
        else:
            aa=np.divmod(int(a),ops.shape[1]);bb=np.divmod(int(b),ops.shape[1])
            route=np.linspace(aa,bb,max(4,int(l)))
        loc=tree.query_ball_point(route[::2],r=6)
        if not any(loc):continue
        covered=np.unique(np.concatenate([ids[sub] for sub in loc if sub]))
        votes[covered,int(negative),state]+=1.
    return votes
def make_example(r,folder,meta,cost,builder=make_graph):
    (graph,ops,a,b),y=inputs(r,folder,meta,builder=builder)
    ref=reference(y)
    base,old=ref.quick(a);full,new=ref.quick(b)
    paths=ref.paths()
    t=transitions(old,new,paths);npos=int(ref.details()[5])
    votes=path_assignment(ref,ops,t,len(graph['nodes']))
    state_counts=np.array([np.bincount(t[:npos],minlength=4),np.bincount(t[npos:],minlength=4)],np.int32)
    rewards=np.float32(ref.actions(a,ops,graph['sets']))
    assert np.allclose(rewards[0],base)
    # U(ij)-U(i)-U(j)+U(empty), calculated from actual joint-mask execution.
    n=len(graph['nodes']);e=len(graph['edges'])
    dn=rewards[1:1+n,0]-rewards[0,0]
    interaction=rewards[1+n:1+n+e,0]-rewards[0,0]-dn[graph['pairs']].sum(1)
    actual=full[0]-base[0]
    rate=state_counts/np.maximum(1,state_counts.sum(1,keepdims=True))
    labels=np.float32([actual,rate[0,1],rate[0,2],rate[1,1],rate[1,2],cost,full[1]-base[1],full[2]-base[2]])
    support=np.float32([1,npos>0,npos>0,len(paths)>npos,len(paths)>npos,1,1,1])
    graph.update(votes=votes,state_counts=state_counts,base=np.float32(base),full=np.float32(full),rewards=rewards,
                 interaction=interaction,labels=labels,support=support)
    raw=[(r['id'],i,int(v[0]),int(v[1]),round(v[2],4),int(v[3]),int(t[i]),round(old[i][2],3),round(new[i][2],3)) for i,v in enumerate(paths)]
    return graph,raw
def collate_one(g,supervised=True):
    n=len(g['nodes']);e=len(g['edges']);s=len(g['sets'])
    def pad(v,k):
        out=np.zeros((k,)+v.shape[1:],v.dtype);out[:len(v)]=v
        return out
    out=dict(x=pad(g['nodes'],MAX_N),pair=pad(g['pairs'],MAX_E),edge=pad(g['edges'],MAX_E),sub=pad(g['sets'],MAX_SETS),n=n,e=e,s=s,
             pre=g['pre'],raw=g['global_x'])
    if supervised:
        out.update(votes=pad(g['votes'],MAX_N),state_counts=g['state_counts'],base=g['base'],full=g['full'],rewards=pad(g['rewards'],MAX_SETS),
                   inter=pad(g['interaction'],MAX_E),labels=g['labels'],support=g['support'])
    return out
def collate(items,supervised=True):
    batch=[collate_one(g,supervised) for g in items]
    return {k:np.stack([a[k] for a in batch]) for k in batch[0]}
def one(z):
    r,folder,meta,cost=z
    cv2.setNumThreads(0)
    g,path=make_example(r,folder,meta,cost)
    return g,path
def example_path(seed):
    return Path('runs/graph_data')/str(seed)
def run(seed,workers=12):
    folder=directory('segformer',seed)
    meta=read_json(folder/'meta.json')
    costs=read_json(folder/'cost_ms.json')
    target=example_path(seed);target.mkdir(parents=True,exist_ok=True)
    write_json(target/'paired_meta.json',meta)
    for split in ('train','val','dev'):
        t=time.monotonic();rows=select(split)
        if (target/f'{split}.npz').is_file():continue
        gs=[];count=0
        with gzip.open(target/f'{split}_paths.csv.gz','wt',compresslevel=4) as f,ProcessPoolExecutor(workers) as pool:
            w=csv.writer(f);w.writerow('image path_id start_index end_index length negative state max_gap_before max_gap_after'.split())
            for j,(graph,paths) in enumerate(pool.map(one,[(r,folder,meta,costs[r['id']]) for r in rows],chunksize=6)):
                gs.append(graph);w.writerows(paths);count+=len(paths)
                if (j+1)%300==0:print(split,j+1,'elapsed',time.monotonic()-t,flush=True)
        space(10);data=collate(gs)
        np.savez_compressed(target/'partial.npz',id=np.array([r['id'] for r in rows]),**data)
        (target/'partial.npz').replace(target/f'{split}.npz')
        stats=dict(split=split,n=len(rows),paths=count,nodes=int(data['n'].sum()),edges=int(data['e'].sum()),sets=int(data['s'].sum()),
                   states=data['state_counts'].sum(0).tolist(),mean_gain=float(data['labels'][:,0].mean()),
                   oracle_local_gain=float((np.where(np.arange(MAX_SETS)<data['s'][:,None],data['rewards'][:,:,0],-np.inf).max(1)-data['base'][:,0]).mean()),
                   synergy=int((data['inter']>1e-5).sum()),conflict=int((data['inter']<-1e-5).sum()),elapsed=time.monotonic()-t)
        record(target/'summary.jsonl',**stats)
if __name__=='__main__':run(int(sys.argv[1]))
