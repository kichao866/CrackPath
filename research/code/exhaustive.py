"""Strictly retrospective exact search over at most 14 toggles. Does not change any deployed model.
Evaluation reproduces the main decisions first. Ground truth is used only for explicitly marked diagnostics.
"""
from common import *
from metrics import reference
from operations import MAX_N
from raw import Output,evaluate_rows
from operation_review import read,labels,edited
from predictions import Reader,Writer
from policy import score_candidates
from learn import load_heads
from budgets import main_folder
from _subset_paths import utility
import numpy as np,cv2,torch,zstandard as zstd
import sys,argparse
from concurrent.futures import ProcessPoolExecutor
DEST=Path('results/exhaustive')
OP=Path('results/operations')
METHODS=['bicubic','independent','pair','crackpath','exact_pair','exact_multi','ideal_singles','ideal_edges','ideal_library','ideal_full','ideal_iou']
def boot(seed):
    global D,READER,STREAM,HEAD,SETTINGS,COMP
    cv2.setNumThreads(0);torch.set_num_threads(1)
    root=OP/str(seed)
    D=read(root);READER=Reader(main_folder(seed))
    STREAM=(root/'regions.zst').open('rb')
    HEAD=load_heads(seed,replay=False)[0]
    SETTINGS=read_json(root/'complete.json')['params']
    COMP=zstd.ZstdCompressor(level=5,write_checksum=True)
def predict(z,limit):
    # Continuous prediction of candidate scores. Follow the same slight empty-plan preference as choose().
    scores=[]
    for j in range(0,limit,2048):
        idx=torch.arange(j,min(j+2048,limit),dtype=torch.int64)[None]
        scores.append(score_candidates(HEAD,z,idx,**SETTINGS)[0].numpy())
    return np.concatenate(scores)
def linear_scores(node,edge,inc,pair):
    n=len(node);e=len(edge)
    additive=(inc@node).astype(float)
    if not e:return additive,additive.copy()
    co=inc[:,pair[:,0]]*inc[:,pair[:,1]]
    return additive,additive+co@edge
def objective(s):
    v=s.astype(np.float64).copy();v[1:]-=1.e-8
    return int(np.argmax(v))
def pack_scores(data):
    # Consecutive little-endian byte planes of the absolute, unrounded (before float32 conversion) utility.
    a=np.ascontiguousarray(data,dtype='<f4')
    return COMP.compress(a.view('u1').reshape(-1,4).T.copy())
@torch.inference_mode()
def task(job):
    i,r=job
    uid=r['id'];assert D['id'][i]==uid
    s,n,e=(int(D[k][i]) for k in ['s','n','e'])
    p=D['pair'][i,:e];proposals=D['sub'][i,:s].astype(int)
    k=1<<n
    bits=np.arange(k,dtype=np.int32)
    inc=((bits[:,None]>>np.arange(n,dtype=np.int32))&1).astype('float64')
    base=READER.read(uid,'bicubic')
    regs=labels(STREAM,D['offset'],i)
    plan=dict(bicubic=0,**{m:int(v) for m,v in zip(['crackpath','pair','independent'],D['plan'][i])})
    for name in ('crackpath','pair','independent'):
        assert np.array_equal(edited(base,regs,plan[name]),READER.read(uid,name))
    z=HEAD.encode(**{a:torch.from_numpy(D[a][i:i+1]) for a in ('x','edge','pair','n','e')})
    all_scores=predict(z,k)
    solo,edges=linear_scores(D['node_pred'][i,:n].astype(float),D['I_pred'][i,:e].astype(float),inc,p)
    np.testing.assert_allclose(all_scores[proposals],D['score'][i,:s],atol=1.e-6,rtol=1.e-4)
    np.testing.assert_allclose(edges[proposals],D['pair_sum'][i,:s],atol=1.e-6,rtol=1.e-4)
    assert np.max(solo)-solo[plan['independent']]<1.e-7
    plan.update(exact_pair=objective(edges),exact_multi=objective(all_scores))
    # Only now access the reference.
    rgb,y=read_pair(r)
    ref=reference(y)
    exact=utility(base,regs,y,ref.paths(),ref.coords(),n)
    assert np.isfinite(exact).all()
    valid=[0,1,2,3,4,5,7,8]
    np.testing.assert_allclose(D['rewards'][i,:s][:,valid],exact[proposals],atol=1.e-7,rtol=1.e-7)
    np.testing.assert_allclose(D['deployed'][i][:,valid],exact[D['plan'][i]],atol=1.e-7,rtol=1.e-7)
    u=exact[:,0]
    measured=u-u[0]
    gains=measured[1<<np.arange(n)]
    epairs=((1<<p[:,0])|(1<<p[:,1])).astype(int)
    delta=measured[epairs]-gains[p].sum(1)
    a,b=linear_scores(gains,delta,inc,p)
    plan.update(ideal_singles=int(np.argmax(a)),ideal_edges=int(np.argmax(b)),
                ideal_library=int(proposals[np.argmax(u[proposals])]),ideal_full=int(np.argmax(u)),ideal_iou=int(np.argmax(exact[:,1])))
    # Check every reported plan independently by expanding the original pixel masks and invoking the unmodified scorer.
    unique=np.unique(list(plan.values())).astype('int32')
    old=np.array(ref.actions(base,regs.astype('int32'),unique))[:,valid]
    err=float(np.max(abs(old-exact[unique])))
    assert err<2.e-13,(uid,err)
    # Check a further deterministic set of masks not in the training library.
    sample=np.random.default_rng(digest(uid)).choice(k,min(4,k),replace=False).astype('int32')
    slow=np.array(ref.actions(base,regs.astype('int32'),sample))[:,valid]
    xerr=float(np.max(abs(slow-exact[sample])))
    assert xerr<2.e-13,(uid,xerr)
    cp=plan['crackpath'];ind=plan['independent'];pair=plan['pair'];pick=plan['exact_multi']
    change=measured[cp]-measured[ind]
    diag=dict(id=uid,ds=r['ds'],group=r['group'],n=n,e=e,s=s,subsets=k,expanded_checks=len(unique)+len(sample),largest_error=max(err,xerr),
              positive_plans=int((measured>1.e-5).sum()),negative_plans=int((measured< -1.e-5).sum()),
              true_max_ties=int((u>=u.max()-1.e-10).sum()),best_utility=u.max(),best_iou=exact[:,1].max(),base_u=u[0],
              positive_fraction=np.mean(measured>1.e-5),actual_centile=np.mean(u<=u[cp]+1.e-10),
              score_gap=all_scores[pick]-all_scores[cp],pair_score_gap=edges[plan['exact_pair']]-edges[pair],
              exact_search_effect=u[pick]-u[cp],remaining_regret=u.max()-u[pick],candidate_gap=u.max()-u[proposals].max(),
              final_vs_independent=change,selection_linear=a[cp]-a[ind],selection_pair=(b[cp]-a[cp])-(b[ind]-a[ind]),
              selection_other=(measured[cp]-b[cp])-(measured[ind]-b[ind]),estimate_vs_independent=all_scores[cp]-all_scores[ind],
              utility_std=u.std(),utility_mean=u.mean(),adjusted_plan=int(cp!=ind),reordered_multi=int(cp!=pair),
              agreement_with_best=int(u.max()-u[cp]<1.e-10))
    assert diag['score_gap']>=-1.1e-8 and diag['pair_score_gap']>=-1.1e-8
    assert abs(change-sum(diag[k] for k in ['selection_linear','selection_pair','selection_other']))<1.e-10
    for name in METHODS:
        flag=plan[name]
        diag['bits_'+name]=flag
        diag['utility_'+name]=u[flag]
        diag['score_'+name]=all_scores[flag]
    masks={name:edited(base,regs,plan[name]) for name in METHODS}
    return evaluate_rows(r,rgb,y,masks,'bicubic',meta=diag),pack_scores(u)
def run(seed,trial=False,workers=4):
    out=(Path('tmp/subsets') if trial else DEST)/str(seed)
    if (out/'complete.json').exists() and not trial:return
    rows=select(['test','external'])
    jobs=list(enumerate(rows))
    if trial:jobs=jobs[::53]
    t=time.monotonic();offset=[0];total=0;checks=0;error=0.
    with Output(out) as stream,ProcessPoolExecutor(workers,initializer=boot,initargs=(seed,)) as pool:
        if stream.masks is None:stream.masks=Writer(out,stream.stack)
        with (out/'utility.zst.part').open('wb') as data:
            for j,(row,block) in enumerate(pool.map(task,jobs,chunksize=3)):
                info=row[2]
                total+=info['subsets'];checks+=info['expanded_checks'];error=max(error,info['largest_error'])
                data.write(block);offset.append(data.tell())
                stream.write(row)
                if (j+1)%250==0:print(seed,j+1,len(jobs),total,round(time.monotonic()-t,1),round(space(10.5),2),flush=True)
        assert len(jobs)==stream.count and len(jobs)*len(METHODS)==stream.nrows
        (out/'utility.zst.part').replace(out/'utility.zst')
        np.savez_compressed(out/'utility_index.npz',id=np.array([row['id'] for _,row in jobs]),offset=np.asarray(offset,dtype=np.int64))
        stream.finish(dict(seed=seed,all_subsets=total,slow_checks=checks,max_error=error,elapsed=time.monotonic()-t,
                           methods=METHODS,ideal_uses_ground_truth=True,diagnostic=True,utility_storage='Little-endian float32, four byte planes, independent Zstandard frames in ascending subset mask order.'))
    print('exhaustive',seed,len(jobs),total,checks,error,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('which',nargs='+',choices=['trial','batch']+[str(s) for s in SEEDS])
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    for opt in a.which:
        if opt=='trial':run(3407,True,a.workers)
        elif opt=='batch':
            for s in (3407,42,2026):
                while not (OP/str(s)/'complete.json').exists():time.sleep(30)
                run(s,False,a.workers)
        else:run(int(opt),False,a.workers)
