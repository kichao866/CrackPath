"""Replay every operation bit and every residual/endpoint decision from saved masks.
No image/deep models. Full version uses the archived OpenCV and scikit-image versions.
"""
from journal_verify import ROOT,read,sha,rows,SEEDS
from predictions import Reader
from operations import choose_ops,skeleton_fields
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import os,json,sys,hashlib,math
from pathlib import Path
A='results/audit/refit/'
PLAN=read('code/refit_plan.json')
ACTIONS='context residual_add residual_remove residual_both bicubic post union intersection'.split()
GATES=['residual_linear','residual_pair','endpoint_gate']
def locations(s,arm,source):
    prefix='results/'+source+'/'
    return prefix+f'refit/{arm}/{s}/',prefix+str(s)+'/'
def infer(model,x):
    # Walk one tree at a time on blocks of observations. Accumulate in root order.
    with np.load(ROOT/model) as data:
        root=data['roots'];nodes=data['nodes']
    assert len(root)==128 and nodes.shape[1]==11
    pred=np.zeros((len(x),7),np.float64)
    for i,start in enumerate(root):
        end=root[i+1] if i+1<len(root) else len(nodes)
        loc=np.full(len(x),start,dtype=np.int64)
        for depth in range(11):
            feature=nodes[loc,0].astype(np.int32)
            idx=np.nonzero(feature>=0)[0]
            if not len(idx):break
            ix=loc[idx]
            assert np.all(feature[idx]<x.shape[1])
            left=x[idx,feature[idx]].astype(float)<=nodes[ix,1]
            loc[idx]=np.where(left,nodes[ix,2],nodes[ix,3])
            assert np.all(loc[idx]>=start) and np.all(loc[idx]<end)
        assert np.all(nodes[loc,0]<0)
        pred+=nodes[loc,4:]
    return pred/len(root)
def available(pred,row):
    n=int(row['available'])
    assert 0<n<256 and n&1
    plus,minus,cross=pred[:3]
    z=[0.,plus,minus,plus+minus+cross,*pred[3:]]
    result={}
    for name,v in zip(GATES,([0.,plus,minus,plus+minus],z[:4],z),strict=True):
        w=np.where((n>>np.arange(len(v)))&1,v,-np.inf)
        i=int(w.argmax());assert i==int(row['decision_'+name])
        result[name]=ACTIONS[i]
    return result
def check(task):
    s,arm,kind=task
    trial=kind=='trial'
    folder,prior=locations(s,arm,'joint_sr' if trial else kind)
    model=f'runs/refit/{s}/{arm}/completion/forest.npz'
    if trial:folder='tmp/refit_eval/';model='tmp/refit_forest/forest.npz'
    meta=read(folder+'complete.json')
    assert (s,arm,trial)==(meta['seed'],meta['arm'],meta['trial'])
    assert meta['prior']==sha(prior+'complete.json')
    log=list(rows(folder+'decisions.csv.gz'))
    source=folder+'forest_inputs.npz'
    assert sha(source)==meta['features']
    with np.load(ROOT/source) as d:
        assert [r['id'] for r in log]==d['id'].tolist()
        x=d['features'];hashes=d['operation_hash']
    assert x.shape==(len(log),364) and np.isfinite(x).all()
    p=infer(model,x)
    np.testing.assert_allclose(p,np.array([[float(r['gain_'+str(j)]) for j in range(7)] for r in log]),rtol=2.e-13,atol=2.e-13)
    assert len(log)==meta['images']
    strata={}
    for i,r in enumerate(log):strata.setdefault(r['stratum'],[]).append(i)
    for items in strata.values():
        for mode in ('context','isolated'):
            order=sorted(items,key=lambda i:(-float(log[i]['rank_'+mode]),log[i]['id']))
            for pos,i in enumerate(order):
                assert math.isfinite(float(log[i]['rank_'+mode]))
                assert int(log[i]['order_'+mode])==pos
                assert int(log[i]['selected_'+mode])==int(pos<(len(order)+1)//2)
    total=0;matched=0;nops=0
    # The action and endpoint choices are replayed from pixel-level inputs.
    with Reader(ROOT/folder) as channel,Reader(ROOT/prior) as old:
        for i,r in enumerate(log):
            uid=r['id'];cache={}
            def mask(name):
                key=channel.mapping[uid,name]
                if key not in cache:cache[key]=channel.read(uid,name)
                return cache[key]
            def iv(k):return int(r[k])
            a=mask('bicubic');b=mask('post')
            for k,v in [('bicubic','bicubic'),('post','sr_'+arm),('transfer','transfer_'+arm),('union','union_'+arm)]:
                if not trial or (uid,v) in old.mapping:
                    assert channel.index[uid,channel.mapping[uid,k]].blake2b_128==old.index[uid,old.mapping[uid,v]].blake2b_128
                    matched+=1
            ops,info=choose_ops(a,b,skeleton_fields(a),skeleton_fields(b))
            assert hashlib.blake2b(ops.tobytes(),digest_size=16).hexdigest()==hashes[i]
            assert len(info)==iv('n') and iv('e')<=42
            nops+=len(info)
            flags=np.zeros(1+len(info),np.uint8)
            expected=dict(bicubic=a,post=b,union=a|b,intersection=a&b)
            for name in ('transfer','context','isolated'):
                key=iv('bits_'+name);assert 0<=key<2**len(info)
                if key==0:assert channel.mapping[uid,name]==channel.mapping[uid,'bicubic']
                flags[1:]=(key>>np.arange(len(info)))%2
                expected[name]=a^flags[ops]
            current=expected['context']
            unused=ops==0
            plus=(b>a);minus=(b<a)
            add=plus&unused;remove=minus&unused
            expected.update(residual_add=current|add,residual_remove=current&~remove,residual_both=np.where(unused,b,current))
            assert np.array_equal(expected['residual_both'],expected['residual_add']&~remove)
            assert np.array_equal(x[i,:3],[len(info),iv('e'),iv('bits_context').bit_count()])
            assert np.isclose(x[i,3],float(r['score_context']))
            assert list(x[i,4:7])==[iv(k) for k in ('area_a','area_b','area_context')]==[a.sum(),b.sum(),current.sum()]
            for key,m in [('all_add',plus),('all_remove',minus),('tail_add',add),('tail_remove',remove),
                          ('chosen_add',current>a),('chosen_remove',current<a)]:assert iv(key)==m.sum()
            seen=set();choices=0
            for k,name in enumerate(ACTIONS):
                signature=channel.mapping[uid,name]
                if signature not in seen:choices+=1<<k
                seen.add(signature)
            assert choices==iv('available')
            for name,out in available(p[i],r).items():expected[name]=expected[out]
            for name in ('context','isolated','endpoint_gate'):
                key='isolated' if name=='isolated' else 'context'
                expected[name+'50']=expected[name] if iv('selected_'+key) else a
            assert set(expected)==set(PLAN['masks'])
            for k,v in expected.items():
                assert np.array_equal(mask(k),v),(s,arm,kind,k,uid)
                total+=1
    assert total==meta['image_method_rows'] and (trial or matched==4*len(log))
    print('replayed',folder,len(log),'images',total,'masks',flush=True)
    return dict(folder=folder,forest=sha(model),features=sha(source),masks=sha(folder+'masks.zst'),
            control=sha(prior+'mask_index.csv.gz'),decisions=sha(folder+'decisions.csv.gz'),images=len(log),operations=nops,
            gains=p.size,outputs=total,controls=matched)
def run(trial=False,write=False,workers=4):
    if trial:return check((42,'joint','trial'))
    assert 1<=workers<=8
    jobs=[(s,a,f) for s in SEEDS for a in PLAN['pairs'] for f in ('joint_sr','acquisition')]
    with ProcessPoolExecutor(workers) as pool:records=list(pool.map(check,jobs))
    audit=dict(program=sha('code/refit_replay.py'),seal=sha(A+'seal.json'),items=records)
    path=ROOT/(A+'replay.json')
    if write and not path.exists():path.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    assert audit==read(A+'replay.json')
    return dict(folders=len(records),masks=sum(v['outputs'] for v in records),gains=sum(v['gains'] for v in records))
if __name__=='__main__':print(run('--trial' in sys.argv,'--write' in sys.argv,int(os.getenv('CP_CHECK_WORKERS','4'))))
