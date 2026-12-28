"""Secondary endpoint filtering experiment. Freeze cases before any held-out scoring."""
from common import *
from protocol import PROTOCOL,RUN_ROOT
from raw import Output,evaluate_rows
from paired import directory,cachekey,unpack
from predictions import Reader
from budgets import main_folder
from gap_filter import read_model,controlled
from operations import geometric
from concurrent.futures import ProcessPoolExecutor
import sys,cv2,pandas as pd
ROOT_G=Path('results/gap_filter')
def boot(s,trial):
    global MODEL,READER,PAIRS,CUT
    MODEL=read_model(s)
    PAIRS=directory('segformer',s)
    CUT=read_json(PAIRS/'meta.json')['thr']
    cv2.setNumThreads(0)
    READER=None if trial else Reader(main_folder(s))
def predict(r,x):
    uid=r['id']
    p,q,*_=unpack(PAIRS/cachekey(r))
    lr=degrade(x,uid)
    a=(p>=CUT).astype('uint8')
    m=READER.read(uid,'crackpath') if READER else (q>=CUT).astype('uint8')
    c=np.where(m==a,p,q)
    assert np.array_equal(c>=CUT,m>0)
    geo=geometric(a,None);post=geometric(m,None)
    if READER:
        assert np.array_equal(a,READER.read(uid,'bicubic'))
        assert np.array_equal(geo,READER.read(uid,'geometry'))
    f,g,k=controlled(MODEL,a,p,lr,geo)
    u,v,j=controlled(MODEL,m,c,lr,post)
    pred=dict(bicubic=a,geometry=geo,filtered=f,guarded=g,crackpath=m,geometry_after=post,filtered_after=u,guarded_after=v)
    info=dict(id=uid,ds=r['ds'],split=r['split'],group=r['group'],
            links=k[0],selected=k[1],strict=k[2],post_links=j[0],post_selected=j[1],post_strict=j[2])
    return pred,info
def one(r):
    x,y=read_pair(r)
    pred,info=predict(r,x)
    return evaluate_rows(r,x,y,pred,'bicubic',meta=info)
def run(seed,trial=False):
    assert PROTOCOL==2
    if trial:
        dest=Path('tmp/graph_eval/gap')/str(seed)
        rows=select('val')[:16]+select('dev')[:16]
    else:
        assert read_json(RUN_ROOT/'release.json')['gap_filter']['thresholds']==[0.,.2]
        assert (main_folder(seed)/'complete.json').exists()
        dest=ROOT_G/str(seed)
        if (dest/'complete.json').exists():return
        rows=select(['test','external'])
    t=time.monotonic()
    with Output(dest) as output,ProcessPoolExecutor(5,initializer=boot,initargs=(seed,trial)) as pool:
        for i,v in enumerate(pool.map(one,rows,chunksize=4)):
            output.write(v)
            if i%500==0:print(seed,i,len(rows),round(time.monotonic()-t,2),round(space(11),2),flush=True)
        assert len(rows)==output.count
        output.finish(dict(seed=seed,seconds=time.monotonic()-t,exploratory=True))
def analyse():
    from analysis_tables import load,from_df,summarise,pair_frame,formal_pvalues,write,scopes
    x=load(ROOT_G)
    base=load('results/extension')
    repeated=['bicubic','crackpath','geometry','geometry_after']
    keys=['seed','method','id']
    fields=['tp','fp','fn','p00','p01','p10','p11','n00','n01','n10','n11','utility','apls','cldice','boundary_f1']
    for frame in [base,x]:
        assert set(repeated).issubset(set(frame.method.unique()))
    a,b=[frame[frame.method.isin(repeated)].set_index(keys)[fields].sort_index() for frame in [base,x]]
    pd.testing.assert_frame_equal(a,b)
    rows=[]
    for seed in SEEDS:
        f=pd.read_csv(ROOT_G/str(seed)/'decisions.csv.gz')
        assert (f.links>=f.selected).all() and (f.selected>=f.strict).all()
        assert (f.post_links>=f.post_selected).all() and (f.post_selected>=f.post_strict).all()
        for scope,y in scopes(f):
            rows.append(dict(seed=seed,scope=scope,images=len(y),**y.select_dtypes(include='number').sum().to_dict()))
    write(pd.DataFrame(rows),'gap_usage')
    combined=pd.concat([x,base[~base.method.isin(repeated)]],ignore_index=True)
    assert not combined.duplicated(keys).any()
    summarise(list(from_df(combined,'gap_filter')),'gap_filter')
    pairs=[]
    for v,controls in [('filtered',['bicubic','geometry']),('guarded',['bicubic','geometry','filtered']),
            ('filtered_after',['crackpath','geometry_after','filtered','link_graph']),
            ('guarded_after',['crackpath','geometry_after','guarded','filtered_after','link_graph'])]:
        pairs.extend(pair_frame(combined,v,controls,'gap_filter'))
    write(formal_pvalues(pairs),'paired_gap_filter')
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='analyse':analyse()
        elif cmd=='trial':run(3407,True)
        elif cmd=='batch':
            for s in [3407,42,2026]:
                while not Path(f'results/extension/{s}/complete.json').exists():time.sleep(30)
                run(s)
            analyse()
        else:run(int(cmd))
