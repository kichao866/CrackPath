"""Split utility interactions into pixel overlap, coverage, and path terms.
Search for route-specific witnesses of cooperative, redundant and disruptive edits among
pairs with a nonzero aggregate path interaction. Affected routes can cancel at image level,
so this is a lower bound on all individual-route events.
"""
from common import *
from budgets import main_folder
from operation_review import read,labels,edited
from predictions import Reader
from metrics import reference,ACTION
from analysis_tables import write,intervals,scopes
import pandas as pd,numpy as np,sys
DEST=Path('results/cases')
TERMS=['I_iou','I_dice','I_connect','I_wrong','I_cover']
TAGS=['both_needed','either_suffices','joint_break','joint_false_link']
def interactions(d,rows):
    i,j=np.where(np.arange(42)[None,:]<d['e'][:,None])
    a,b=d['pair'][i,j].T
    r=d['rewards'].astype(np.float64)
    base=r[i,0];one=r[i,a+1]-base;two=r[i,b+1]-base
    pair=r[i,1+d['n'][i]+j]-base
    I=pair-one-two
    frame=rows.iloc[i][['id','ds','group','split']].copy().reset_index(drop=True)
    frame['image_index']=i;frame['edge']=j;frame['a']=a;frame['b']=b
    frame['gain_a']=one[:,0];frame['gain_b']=two[:,0];frame['gain_both']=pair[:,0]
    frame['I']=I[:,0];frame['predicted_I']=d['I_pred'][i,j]
    bits=((1<<a.astype('int64'))|(1<<b.astype('int64')))
    frame['both_selected']=(d['plan'][i,0]&bits)==bits
    for k,x in enumerate(TERMS):frame[x]=I[:,1+k]
    frame['overlap']=.15*frame.I_iou+.45*frame.I_dice
    frame['coverage']=.15*frame.I_cover
    frame['path']=.25*frame.I_connect-.20*frame.I_wrong
    assert np.max(abs(frame.I-frame.overlap-frame.coverage-frame.path))<1.e-6
    assert np.allclose(I[:,7:],0)
    return frame
def window(reg,flag):
    yy,xx=np.where((reg==flag[0]+1)|(reg==flag[1]+1))
    width=int(max(xx.max()-xx.min(),yy.max()-yy.min())+1)
    size=min(512,max(96,((width+32+15)//16)*16))
    start=lambda v:max(0,min(int((int(v.min())+int(v.max())+1-size)//2),512-size))
    return start(yy),start(xx),size
def witness(r,reader,d,f,row):
    base=reader.read(r.id,'bicubic')
    _,gt=read_pair(row);ref=reference(gt)
    regs=labels(f,d['offset'],r.image_index)
    flags=[0,1<<r.a,1<<r.b,(1<<r.a)|(1<<r.b)]
    measured=[]
    for flag in flags:
        v,w=ref.quick(edited(base,regs,flag))
        measured.append((v,w))
    scores=np.array([k[0][0] for k in measured])
    np.testing.assert_allclose(scores[1:]-scores[0],[r.gain_a,r.gain_b,r.gain_both],atol=2.e-7)
    values=np.array([k[1] for k in measured])
    if not values.size:return []
    states=values[:,:,0].astype(int).T
    assert len(states)==len(ref.paths())
    results=[]
    for p,(idx,t) in enumerate(zip(ref.paths(),states)):
        kind=int(idx[3])
        event={(0,(0,0,0,1)):'both_needed',(0,(0,1,1,1)):'either_suffices',
               (0,(1,1,1,0)):'joint_break',(1,(0,0,0,1)):'joint_false_link'}.get((kind,tuple(t)))
        if event is None:continue
        y,x,side=window(regs,[r.a,r.b])
        details=dict(id=r.id,ds=r.ds,group=r.group,split=r.split,edge=r.edge,a=r.a,b=r.b,negative=kind,event=event,
            original=scores[0],gain_a=r.gain_a,gain_b=r.gain_b,gain_both=r.gain_both,I=r.I,predicted_I=r.predicted_I,
            both_selected=int(r.both_selected),route=p,start_flat=int(idx[0]),end_flat=int(idx[1]),route_length=idx[2],
            c0=t[0],ca=t[1],cb=t[2],cab=t[3],x0=x,y0=y,crop_px=side)
        for i,key in enumerate(['base','a','b','both']):
            details[key+'_cover']=values[i,p,1];details[key+'_endpoint']=values[i,p,4]
        results.append(details)
    return results
def execute(seed):
    DEST.mkdir(parents=True,exist_ok=True)
    path=Path(f'results/operations/{seed}')
    d=read(path);rows=select(['test','external'])
    assert d['id'].tolist()==[r['id'] for r in rows]
    df=interactions(d,pd.DataFrame(rows))
    accepted=df[(df.I_connect.abs()>1.e-5)|(df.I_wrong.abs()>1.e-5)]
    records=[]
    with Reader(main_folder(seed)) as reader,(path/'regions.zst').open('rb') as f:
        for r in accepted.itertuples(index=False):records.extend(witness(r,reader,d,f,rows[r.image_index]))
    ev=pd.DataFrame(records);ev['seed']=seed
    ev.to_csv(DEST/f'path_interactions_{seed}.csv.gz',index=False,float_format='%.10g')
    summary=[]
    for scope,g in scopes(df):
        t=ev[ev.id.isin(g.id.unique())]
        out=dict(scope=scope,seed=seed,pairs=len(g),images_with_pairs=g.id.nunique(),
                 any_nonadditive=int((g.I.abs()>1.e-5).sum()),
                 path_changed=int(((g.I_connect.abs()>1.e-5)|(g.I_wrong.abs()>1.e-5)).sum()),
                 abs_mean_I=g.I.abs().mean(),abs_sum_I=g.I.abs().sum(),
                 median_abs_I=g.I.abs().median(),mean_abs_error=(g.I-g.predicted_I).abs().mean(),
                 overlap_abs_sum=g.overlap.abs().sum(),coverage_abs_sum=g.coverage.abs().sum(),
                 path_abs_sum=g.path.abs().sum())
        for tag in TAGS:
            q=t[t.event==tag]
            out[tag+'_routes']=len(q)
            out[tag+'_pairs']=len(q.drop_duplicates(['id','edge']))
            out[tag+'_selected_pairs']=len(q[q.both_selected==1].drop_duplicates(['id','edge']))
        summary.append(out)
    frame=pd.DataFrame(summary)
    frame.to_csv(DEST/f'interaction_counts_{seed}.csv',index=False)
    print(frame[frame.scope=='ALL'][['seed','pairs','path_changed',*[k+'_pairs' for k in TAGS]]].to_string(index=False))
    return frame
def all_seeds():
    frames=[]
    for seed in SEEDS:
        path=DEST/f'interaction_counts_{seed}.csv'
        frames.append(pd.read_csv(path) if path.exists() else execute(seed))
    df=pd.concat(frames,ignore_index=True)
    write(df,'interaction_terms_seeds');write(intervals(df,['scope']),'interaction_terms_summary')
if __name__=='__main__':
    for arg in sys.argv[1:] or ['all']:
        if arg=='all':all_seeds()
        else:execute(int(arg))
