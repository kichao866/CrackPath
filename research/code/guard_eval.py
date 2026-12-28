"""Ablate two increasingly strong component constraints on the frozen support extension."""
from common import *
import datetime,io,sys,csv,gzip
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from _guard import apply as extend,verify
from support_apply import SPLITS,SEQUENCE,MANIFEST,target,directory,cachekey,unpack
from raw import Output,evaluate_rows
from predictions import Reader,Writer
import cv2,pandas as pd
cv2.setNumThreads(0)
PLAN=read_json('code/guard_plan.json')
MODES=PLAN['modes']
ROOT_G=Path('runs/guard')
OUT={key:Path('results/guard_'+key) for key in ['dev','test','confirm']}
RULES={'guard_drop':'drop','guard_forest':'forest','guard_expand':'guard','fixed_expand':'fixed','guard_base':'guard','fixed_base':'fixed'}
REF={k:('bicubic' if k=='expanded_no_graph' or k.endswith('_base') else 'crackpath') for k in MODES[2:]}
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.UTC).isoformat()
def check_new():
    for source in ['confirmatory','multiscale_confirm','guard_dev','guard_test','guard_confirm']:
        assert not list((Path('results')/source).rglob('complete.json')),source
def stamp():
    p=ROOT_G/'protocol.json'
    cfg={f:sha(f) for f in ['code/guard_plan.json','runs/support/seal.json','runs/support/sensitivity.json']}
    if p.exists():assert read_json(p)['source']==cfg
    else:
        check_new()
        write_json(p,dict(utc=now(),source=cfg))
    return sha(p)
def seal():
    cfg={'protocol':stamp(),'files':{str(f):sha(f) for f in ['code/'+name for name in ['guard.cpp','build_guard.sh','guard_check.py','guard_eval.py','guard_stats.py']]+['results/audit/guard_check.json']}}
    assert read_json('results/audit/guard_check.json')['outputs']==85132
    file=ROOT_G/'seal.json'
    if file.exists():
        existing=read_json(file);existing.pop('utc')
        assert cfg==existing
    else:
        check_new();write_json(file,dict(utc=now(),**cfg))
    return sha(file)
def init(s,stage):
    global SOURCE,PAIR,TE,UNITS,LEVEL
    cv2.setNumThreads(0)
    SOURCE=Reader(SPLITS[stage]/str(s))
    PAIR=target(s) if stage=='confirm' else directory('segformer',s)
    TE,UNITS=stage,s
    LEVEL=read_json(PAIR/'meta.json')['thr']
def change_stats(uid,rows,path_csv,data,checks):
    table=defaultdict(list)
    for row in csv.reader(io.StringIO(path_csv)):
        if row[2]=='gt':table[row[1]].append((int(row[7]),int(row[9])))
    mapping={v['method']:v['path_key'] for v in rows}
    def trace(k):return np.array(table[mapping[k]],dtype='int16').reshape(-1,2)
    events=[]
    for k,src in REF.items():
        a=trace(src);b=trace(k)
        assert np.array_equal(a[:,0],b[:,0])
        bins=np.bincount(4*b[:,0]+2*a[:,1]+b[:,1],minlength=8)
        mode=RULES.get(k,'free')
        if mode in ('guard','fixed'):
            assert bins[2]==bins[6]==0,(uid,k,bins)
        if mode=='fixed':assert bins[5]==0,(uid,k,bins)
        added=int(data[k].sum())-int(data[src].sum())
        event=dict(id=uid,method=k,reference=src,mode=mode,added=added,**dict(zip(
            'p00 p01 p10 p11 n00 n01 n10 n11'.split(),map(int,bins))))
        cc0,cc1,kept,unmatched,ms=checks.get(k,[None]*5)
        event.update(old_components=cc0,new_components=cc1,checked_matched_sites=kept,
                     previously_unmatched_sites=unmatched if mode in ('guard','fixed') else None,operator_ms=ms)
        events.append(event)
    return events
def one(r):
    uid=r['id'];rgb,gt=read_pair(r)
    p,q,_,_=unpack(PAIR/cachekey(r))
    candidates={k:SOURCE.read(uid,k) for k in MODES[:4]}
    assert np.array_equal(p>=LEVEL,candidates['bicubic'])
    assert np.array_equal(q>=LEVEL,SOURCE.read(uid,'real'))
    checks={}
    for name,rule in RULES.items():
        k=REF[name];base=candidates[k]
        free=candidates['expanded' if k=='crackpath' else 'expanded_no_graph']
        t=time.perf_counter_ns()
        post=extend(base,free,p,q,rule)
        ms=(time.perf_counter_ns()-t)*1.e-6
        assert ((base<=post)&(post<=free)).all()
        checks[name]=[*verify(base,post,rule),ms]
        candidates[name]=post
    assert list(candidates)==MODES
    result=evaluate_rows(r,rgb,gt,candidates,'bicubic')
    return result,change_stats(uid,result[0],result[1],candidates,checks)
def run(stage,s,trial=False):
    assert not trial or stage=='dev'
    tag='trial' if trial else seal()
    parent=SPLITS[stage]/str(s)
    meta=read_json(parent/'complete.json')
    assert meta['seal']==sha('runs/support/seal.json') and meta['stage']==stage
    if stage=='confirm':assert (ROOT/'runs/multiscale/seal.json').exists()
    dest=(Path('tmp/guard_eval') if trial else OUT[stage])/str(s)
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['seal']==tag
        return
    rows=read_json(MANIFEST) if stage=='confirm' else select(['val','dev'] if stage=='dev' else ['test','external'])
    if trial:rows=rows[:60]+rows[-60:]
    t=time.monotonic();space(10.5)
    with Output(dest) as out,ProcessPoolExecutor(6,initializer=init,initargs=(s,stage)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        actions=None
        for i,(result,events) in enumerate(pool.map(one,rows,chunksize=3),1):
            out.write(result)
            if actions is None:actions=out.start('relative',list(events[0]))
            actions.writerows(events)
            if i%500==0:print('guard',stage,s,i,len(rows),round(time.monotonic()-t,1),round(space(10),2),flush=True)
        assert out.count==len(rows)
        out.finish(dict(stage=stage,seed=s,trial=trial,seal=tag,methods=MODES,source=str(parent),source_sha=sha(parent/'complete.json'),seconds=time.monotonic()-t))
    print('guard completed',stage,s,len(rows),flush=True)
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='stamp':print(stamp())
        elif cmd=='seal':print(seal())
        elif cmd=='trial':run('dev',3407,True)
        elif cmd in OUT:
            for s in SEQUENCE:run(cmd,s)
        else:raise ValueError(cmd)
