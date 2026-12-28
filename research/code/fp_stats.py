"""Same expected FP count per dataset across all topology and segmentation methods.
Intervals describe the fixed study; empirical interpolation is a descriptive diagnostic."""
from fp_extension import bank,target,names,source,check_rows
from common import *
from iso_topology import NAMES,DEST
from analysis_tables import METRICS,KEYS,pair_frame,formal_pvalues,write,summarise,reduce_frame
import pandas as pd,sys
SCORES=METRICS+['p00','p01','p10','p11','n00','n01','n10','n11','new_break','recovered','new_false','false_removed']
SCHEMES=['source_calibrated','within_dataset_iso_fp']
def all_sources(s):
    yield 'original',DEST/str(s),NAMES
    for k in bank(s):yield k,target(k,s),names(k)
def create(path,methods,only_group=None):
    meta=read_json(path/'complete.json')
    grid=pd.read_csv(path/'calibration.csv')
    x=pd.read_csv(path/'images.csv.gz')
    assert not meta.get('trial',False)
    assert set(grid.method)==set(methods) and grid.shape[0]==len(methods)*7
    assert len(x)==5801*(1+3*len(methods))
    assert not x.duplicated(['id','method']).any()
    check_rows(x,grid)
    ref=x[x.method=='bicubic'].set_index('id').sort_index()
    frames=[{'bicubic':ref},{'bicubic':ref}]
    for m in methods:
        src,lo,hi=[x[x.method==m+'_'+key].set_index('id').loc[ref.index].copy() for key in ('source','low','high')]
        w=lo.ds.map(grid[grid.method==m].set_index('ds').mix).to_numpy()[:,None]
        assert np.isfinite(w).all() and np.min(w)>=0 and np.max(w)<=1
        mixed=lo.copy()
        a,b=lo[SCORES].to_numpy(float),hi[SCORES].to_numpy(float)
        value=np.where(w==0.,a,np.where(w==1.,b,a*(1-w)+b*w))
        mixed=mixed.drop(columns=SCORES).join(pd.DataFrame(value,index=lo.index,columns=SCORES))
        np.testing.assert_allclose(mixed.groupby('ds').fp.sum().sort_index(),ref.groupby('ds').fp.sum().sort_index(),rtol=1e-12,atol=1e-6)
        for frame in (src,mixed):frame['method']=m
        frames[0][m]=src;frames[1][m]=mixed
    return frames,grid
def together(s,trial=None):
    data=[{},{}];cal=[]
    for kind,path,methods in all_sources(s):
        if trial is not None and kind not in trial:continue
        frame,grid=create(path,methods)
        cal.append(grid.assign(folder=kind))
        for j,d in enumerate(frame):
            if data[j]:
                before=data[j]['bicubic']
                pd.testing.assert_frame_equal(before[SCORES],d['bicubic'][SCORES],check_dtype=False,check_exact=True)
                d.pop('bicubic')
            assert not set(d)&set(data[j])
            data[j].update(d)
    assert len(data[0])==len(data[1])
    if trial is None:assert len(data[0])==30
    return [pd.concat(list(d.values()),axis=0).reset_index().assign(seed=s) for d in data],pd.concat(cal,ignore_index=True)
def run():
    frames=[];pool={};calibrated=[];pairs=[]
    slim=['method','id','seed','group','split','ds']+KEYS
    for s in SEEDS:
        x,cal=together(s)
        calibrated.append(cal)
        for label,d in zip(SCHEMES,x):
            assert not d.duplicated(['id','method']).any()
            frames.extend(reduce_frame(d,s,label))
            pool.setdefault(label,[]).append(d[slim])
        print('integrated',s,len(cal),flush=True)
    for label,parts in pool.items():
        x=pd.concat(parts,ignore_index=True)
        pairs.extend(pair_frame(x,'crackpath',x.method.unique(),label))
        pairs.extend(pair_frame(x,'expanded',['crackpath','bicubic','union','expanded_no_graph','add_unlisted'],label))
    seed,summary=summarise(frames,'controlled')
    equal=seed[seed.experiment==SCHEMES[1]].groupby(['seed','scope']).fp_total
    assert (equal.max()-equal.min()).abs().max()<1.e-6
    assert len(seed)==3*2*30*10
    write(formal_pvalues(pairs),'paired_controlled')
    write(pd.concat(calibrated,ignore_index=True),'controlled_settings')
    saved=pd.read_csv('results/stats/topology_fp_seeds.csv')
    keys=['seed','scope','experiment','method']
    merged=saved.merge(seed,on=keys,validate='one_to_one')
    assert len(merged)==len(saved)
    for k in [*KEYS,'micro_iou','fp_total','fn_total']:
        np.testing.assert_allclose(merged[k+'_x'],merged[k+'_y'],atol=1e-7,rtol=1e-8,equal_nan=True)
    print('matched audit',len(seed),len(summary),len(pairs),flush=True)
def trial():
    models=['original','extras','swinir']
    x,cal=together(3407,models)
    for name,df in zip(SCHEMES,x):
        t=pd.DataFrame(reduce_frame(df,3407,name))
        if name==SCHEMES[1]:
            q=t[t.scope=='ALL'].fp_total
            assert q.max()-q.min()<1e-6
        print(name,len(df),len(t))
if __name__=='__main__':trial() if '--trial' in sys.argv else run()
