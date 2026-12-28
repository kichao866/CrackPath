"""All four SR specialists use an identical pre-branch and transferred graph. Add refit only after screening."""
from common import *
from complement_pairs import CP,ORDER,ARMS,available,root,sha,space_path,selected,seal,initial_lock,load,clean
from paired import unpack,cachekey,directory
from learn import load_heads,load_direct
from operations import budget_inputs,apply
from examples import inputs_from_arrays
from policy import choose,to_inputs,policy_scores
from raw import Output,evaluate_rows
from predictions import Reader,Writer
from concurrent.futures import ProcessPoolExecutor
import torch,cv2,sys
STEPS=['real','union','transferred']
METHODS=['bicubic']+[k+'_'+j for k in ARMS for j in STEPS]
def begin(s,step,trial):
    global SOURCE,FOLDERS,CUT,HOLD,MODEL,ADAPT,BEST,SEARCH,SEED
    cv2.setNumThreads(0);torch.set_num_threads(1)
    SOURCE=Path('cache/confirmation')/str(s) if step=='confirm' else directory('segformer',s)
    FOLDERS={k:space_path(k,s,trial) for k in ARMS}
    CUT=read_json(SOURCE/'meta.json')['thr'];SEED=s
    MODEL=(*load_heads(s,replay=False),load_direct(s))
    BEST=None if step=='screen' else selected()
    ADAPT=None if step=='screen' else load(s)
    if trial and step!='screen':raise ValueError(step)
    SEARCH=read_json('runs/crackpath2/release.json')['search']
    if step=='confirm':HOLD=Reader(Path('results/confirmatory')/str(s))
    else:HOLD=Reader(Path('results/branch_evaluation' if step=='test' else 'results/branch_development')/str(s))
@torch.inference_mode()
def predict(uid,x):
    lr=degrade(x,uid)
    p,_,f,_=unpack(SOURCE/(uid+'.zst'))
    pre,raw=budget_inputs(lr,p,f,CUT)
    inp={'pre':torch.as_tensor(pre[None]),'raw':torch.as_tensor(raw[None])}
    rec=dict(random=digest(str(SEED)+'|'+uid)/2**32)
    for key,net in [('transferred',MODEL),('adapted',ADAPT)]:
        if net is None:continue
        decisions=policy_scores(net[1],net[2],inp)
        rec.update({key+'_'+name:float(t.item()) for name,t in decisions.items()})
    out={'bicubic':(p>=CUT).astype('uint8')};confidence={'bicubic':p}
    adapted=None
    for k in ARMS:
        x0,q,f0,h=unpack(FOLDERS[k]/(uid+'.zst'))
        assert np.array_equal(x0,p) and np.array_equal(f0,f)
        g,ops,a,b=inputs_from_arrays(p,q,f,h,lr,CUT)
        assert np.array_equal(a,out['bicubic'])
        out[k+'_real']=b;confidence[k+'_real']=q
        out[k+'_union']=a|b;confidence[k+'_union']=np.maximum(p,q)
        z=to_inputs([g])
        rec.update({k+'_nodes':len(g['nodes']),k+'_edges':len(g['edges']),k+'_sets':len(g['sets'])})
        for label,net in [(k+'_transferred',MODEL),('adapted',ADAPT if k==BEST else None)]:
            if net is None:continue
            flag,score=choose(net[0],z,SEARCH)
            bits=int(flag.item())
            assert 0<=bits<(1<<len(g['nodes']))
            rec['bits_'+label]=bits;rec['estimated_'+label]=float(score.item())
            m=apply(a,ops,bits)
            prob=np.where(a!=m,q,p)
            if label=='adapted':adapted=m,prob
            else:out[label]=m;confidence[label]=prob
    if BEST is not None:out['adapted'],confidence['adapted']=adapted
    assert list(out)==METHODS+(['adapted'] if BEST else [])
    return out,confidence,rec
def score(r):
    uid=r['id'];rgb,y=read_pair(r)
    masks,probs,dec=predict(uid,rgb)
    assert np.array_equal(masks['bicubic'],HOLD.read(uid,'bicubic'))
    if (uid,'finetune') in HOLD.mapping:
        for lab,key in [('regular_real','finetune'),('regular_transferred','transfer_only')]:
            assert np.array_equal(masks[lab],HOLD.read(uid,key)),(uid,lab)
    info={c:r[c] for c in ['id','ds','split','group']};info.update(dec)
    return evaluate_rows(r,rgb,y,masks,'bicubic',meta=info,probs=probs,thresholds={k:CUT for k in masks})
def run(s,step,trial=False):
    assert step in ['screen','dev','test','confirm'] and s in ORDER
    assert not trial or step=='screen'
    where=Path('tmp/complement_score')/str(s) if trial else root(step,s)
    frozen='trial' if trial else initial_lock() if step=='screen' else seal()
    if (where/'complete.json').is_file() and not trial:
        assert read_json(where/'complete.json')['seal']==frozen
        return
    rows=available(step)
    if trial:rows=rows[:64]
    for arm in ARMS:
        d=space_path(arm,s,trial)
        assert all((d/cachekey(r)).is_file() for r in rows)
    cut=read_json(d/'meta.json')['thr']
    start=time.monotonic()
    with Output(where) as out,ProcessPoolExecutor(5,initializer=begin,initargs=(s,step,trial)) as pool:
        if out.masks is None:out.masks=Writer(where,out.stack)
        for i,one in enumerate(pool.map(score,rows,chunksize=4)):
            out.write(one)
            if i%500==499:print('complement',s,step,i+1,len(rows),round(time.monotonic()-start,2),round(space(10.5),2),flush=True)
        methods=METHODS+(['adapted'] if step!='screen' else [])
        assert out.count==len(rows) and out.nrows==len(rows)*len(methods)
        out.finish(dict(step=step,seed=s,trial=trial,seal=frozen,methods=methods,threshold=cut,seconds=time.monotonic()-start,
                        repeated_pre=len(rows),repeated_regular=len(rows) if step!='confirm' else 0))
    if not trial and step!='screen':clean(s,'screen' if step=='dev' else step)
    print('finished',step,s,len(rows),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='trial':run(3407,'screen',True)
    else:run(int(sys.argv[2]),sys.argv[1])
