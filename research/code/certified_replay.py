"""Replay protected predictions, then bound recovery on each route without using labels to select a mask."""
from common import *
from certified_lock import AUD,MAIN,ACQ,INDEX,OLD,NEW,BASE,ARMS,ALL,sha,seal,bind
from certified_check import protect
from envelope import envelope,unit,bounds
from coherent_raster import Raster
from predictions import Reader
from metrics import reference
from analysis_tables import TABLE,intervals
from concurrent.futures import ProcessPoolExecutor
import cv2,pandas as pd,sys
cv2.setNumThreads(0)
def setup(raw,source):
    global ARCHIVE,ORIGIN,ARRAY,KEYS,P,DEC
    ARCHIVE=Reader(raw);ORIGIN=Reader(source)
    with np.load(raw/'routes.npz',allow_pickle=False) as z:
        ARRAY=z['state'];KEYS=z['id']
    assert ARRAY.shape==(len(KEYS),len(ALL),5)
    DEC=pd.read_csv(raw/'decisions.csv.gz')
    assert DEC.id.tolist()==KEYS.tolist()
    P=read_json('code/certified_plan.json')
def one(item):
    i,row=item;uid=row['id']
    assert uid==KEYS[i]
    z={k:ORIGIN.read(uid,k) for k in BASE}
    for k in BASE:assert np.array_equal(z[k],ARCHIVE.read(uid,k))
    a=z['bicubic']
    ids,e=envelope(a)
    # Reconstruct requests by name rather than calling the generation program.
    q=[]
    for k in ARMS:
        what=P['arms'][k]
        if k=='protect_fill':m=np.ones_like(a)
        elif k=='protect_add':m=a|z['crackpath']
        elif k=='protect_reverse':m=z['crackpath']
        else:m=z[what]
        q.append(m)
    altered=protect(a,np.stack(q),[int(k=='protect_reverse') for k in ARMS])
    dec=DEC.iloc[i]
    for j,k in enumerate(ARMS):
        b=altered[j]
        assert np.array_equal(b,ARCHIVE.read(uid,k))
        assert not np.any(b[e==0])
        for name,y in [('request',q[j]),('accept',b)]:
            assert int((y&(1-a)).sum())==dec[k+'_'+name+'_add']
            assert int((a&(1-y)).sum())==dec[k+'_'+name+'_remove']
    # Annotation enters after read-only prediction replay.
    y=read_pair(row)[1];ref=reference(y)
    oracle=Raster(a.shape,ref.paths(),ref.coords())
    reach_n,reach_c,upper_n,upper_c=bounds(ids,e,oracle)
    pre_n,pre_c=map(int,ARRAY[i,0,[0,3]])
    assert not (pre_n&~upper_n or pre_c&~upper_c or upper_n&~reach_n or upper_c&~reach_c)
    for j in range(len(BASE),len(ALL)):
        b=ARRAY[i,j]
        assert not (int(b[0])&~upper_n or int(b[2])&~reach_c or int(b[3])&~upper_c)
    new=(e!=0)&(ids==0)
    h=dict(id=uid,ds=row['ds'],split=row['split'],group=row['group'],P=oracle.p,N=oracle.n,
        base_area=int(a.sum()),extra_area=int(new.sum()),extra_tp=int((y&new).sum()),base_fn=int((y&(1-a)).sum()),
        near_start=pre_n,common_start=pre_c,near_eligible=reach_n,common_eligible=reach_c,near_bound=upper_n,common_bound=upper_c)
    for prefix,orig,touch,upper,j in [('near',pre_n,reach_n,upper_n,0),('common',pre_c,reach_c,upper_c,3)]:
        h[prefix+'_lost']=oracle.p-orig.bit_count()
        h[prefix+'_candidate']=(touch&~orig).bit_count()
        h[prefix+'_available']=(upper&~orig).bit_count()
        for k in ARMS:
            h[prefix+'_'+k]=(int(ARRAY[i,ALL.index(k),j])&~orig).bit_count()
    return h
def run(seed,new,trial,stamp):
    tag=('extra' if new else 'original')+'_'+str(seed)
    src=(ACQ if new else MAIN)/str(seed)
    raw=Path('tmp/certified/42') if trial else (NEW if new else OLD)/str(seed)
    dest=Path('tmp/certified') if trial else AUD
    name=dest/(tag+'.csv.gz')
    done=dest/(tag+'.json')
    if done.exists() and not trial:
        r=read_json(done)
        assert r['sha256']==sha(name) and r['seal']==stamp
        return
    rows=select('val',DOMAINS)[:32] if trial else read_json(INDEX) if new else select(['val','dev','test','external'])
    assert read_json(raw/'complete.json')['images']==len(rows)
    tic=time.monotonic()
    with ProcessPoolExecutor(2 if trial else 5,initializer=setup,initargs=(raw,src)) as pool:
        cases=[]
        for j,d in enumerate(pool.map(one,enumerate(rows),chunksize=6)):
            cases.append(d)
            if (j+1)%800==0:
                print(tag,j+1,len(rows),round(time.monotonic()-tic,1),flush=True);space(10.5)
    t=pd.DataFrame(cases)
    assert len(t)==len(rows) and t.id.is_unique
    t.to_csv(name,compression={'method':'gzip','compresslevel':5,'mtime':0},index=False)
    record=dict(seed=seed,folder=str(raw),source=str(src),source_hash=sha(src/'masks.zst'),
        masks=sha(raw/'masks.zst'),routes=sha(raw/'routes.npz'),decisions=sha(raw/'decisions.csv.gz'),
        seal=stamp,results=str(name),sha256=sha(name),cases=len(rows),replayed=len(rows)*len(ARMS))
    write_json(done,record);print('checked',tag,len(rows),record['replayed'],round(time.monotonic()-tic,1),flush=True)
def summary(is_full):
    from certified_stats import partitions
    data=[];checks=[]
    for new in ([False,True] if is_full else [False]):
        for seed in SEEDS:
            tag=('extra' if new else 'original')+'_'+str(seed)
            item=read_json(AUD/(tag+'.json'));checks.append(item)
            x=pd.read_csv(item['results'])
            assert len(x)==item['cases'] and item['sha256']==sha(item['results'])
            for key,use in partitions(x,new):
                g=x[use]
                fields=['P','N','base_area','extra_area','extra_tp','base_fn','near_lost','common_lost','near_candidate',
                        'common_candidate','near_available','common_available']+[k+'_'+m for k in ['near','common'] for m in ARMS]
                v=dict(scope=key,seed=seed,images=len(g),groups=g.group.nunique(),
                    **{k:int(g[k].sum()) for k in fields},nonempty=int((g.extra_area>0).sum()))
                for pre in ['near','common']:
                    v[pre+'_possible_images']=int((g[pre+'_available']>0).sum())
                    v[pre+'_opportunity']=v[pre+'_available']/max(v[pre+'_lost'],1)
                data.append(v)
    d=pd.DataFrame(data)
    print(d[d.scope=='ALL'][['seed','near_lost','near_candidate','near_available','near_protect_cp','common_lost','common_candidate','common_available','common_protect_cp']].to_string(index=False))
    if not is_full:return
    files={}
    for tag,v in [('seeds',d),('summary',intervals(d,['scope']))]:
        name=TABLE/('envelope_'+tag+'.csv')
        v.to_csv(name,index=False,float_format='%.16g');files[str(name)]=sha(name)
    assert len(d)==45
    write_json(AUD/'replay.json',dict(items=checks,tables=files,unit=unit(),program=sha('code/certified_replay.py')))
def lock(create):
    return bind(AUD/'envelope_seal.json',[AUD/'envelope_plan.json',AUD/'seal.json','code/envelope.py','code/certified_replay.py',
        'code/analysis_tables.py'],'Upper bounds on recovery under universal geometric constraints',create)
if __name__=='__main__':
    phase=sys.argv[1];assert phase in ('seal','trial','main','extra')
    if phase=='seal':
        assert not list(ACQ.glob('*/complete.json')) and not list(AUD.glob('*.csv.gz'))
        print(lock(True))
    else:
        mark='trial' if phase=='trial' else lock(False)
        print(unit(),flush=True)
        for seed in ([42] if phase=='trial' else SEEDS):run(seed,phase=='extra',phase=='trial',mark)
        if phase!='trial':summary(phase=='extra')
