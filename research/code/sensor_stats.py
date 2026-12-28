"""Native-grid comparisons for the additional, post-confirmation sensor experiment."""
from sensor_scale import *
from analysis_tables import write,summarise,intervals,formal_pvalues,compare,aggregate
import pandas as pd
from collections import Counter
CROSS=['iou','dice','precision','recall','cldice','boundary_f1','apls','connected','false_link','longest_gap','length_error','fp','fn','utility']
def starts(n):
    loc=list(range(0,n-128+1,112))
    if loc[-1]+128<n:loc.append(n-128)
    return loc
def check(kind,s,trial=False):
    folder=Path('tmp' if trial else 'results')/(('sensor_try_' if trial else 'sensor_')+kind)/str(s)
    info=read_json(folder/'complete.json')
    assert info['trial']==trial and info['seed']==s and info['kind']==kind
    if not trial:assert info['sensor_seal']==sha(PLAN)
    d=pd.read_csv(folder/'decisions.csv.gz')
    t=pd.read_csv(folder/'tiles.csv.gz',float_precision='round_trip')
    x=pd.read_csv(folder/'images.csv.gz')
    assert len(d)==info['images'] and d.id.is_unique
    assert len(x)==info['image_method_rows'] and not x.duplicated(['method','id']).any()
    assert set(x.method)==set(METHODS[kind]) and (x.groupby('method').size()==len(d)).all()
    assert len(t)==d.tiles.sum()==info['tiles']==info['sr_processed']
    assert (t.bits>=0).all() and (t.bits<2**14).all() and np.isfinite(t.priority).all()
    src={v['id']:v for v in read_json(DATA)}
    if not trial:assert set(src)==set(d.id)==set(t.id)==set(x.id)
    for line in d.itertuples(index=False):
        r=src[line.id]
        assert (line.h,line.w,line.gt_pixels,line.group,line.ds)==(r['height'],r['width'],r['crack_pixels'],r['group'],r['ds'])
    index=d.set_index('id')
    assert (x.width_px==x.id.map(index.w)).all() and (x.height_px==x.id.map(index.h)).all()
    assert (x.area==x.id.map(index.gt_pixels)).all()
    assert (x.tp+x.fn==x.area).all() and (x.tp+x.fp+x.tn+x.fn==x.width_px*x.height_px).all()
    z=x.assign(pixels=x.tp+x.fp).pivot(index='id',columns='method',values='pixels')
    assert (z.union>=z.bicubic).all() and (z.union>=z.real).all()
    factor=4 if kind=='full' else 1
    for uid,g in t.groupby('id',sort=False):
        lin=index.loc[uid]
        positions=[(a,b) for a in starts(lin.h//factor) for b in starts(lin.w//factor)]
        assert list(zip(g.y,g.x))==positions and len(g)==lin.tiles
        assert list(g.tile)==list(range(len(g)))
        k=(len(g)+1)//2
        assert k==lin.restored50==g.selected50.sum()
        assert set(g.loc[g.selected50==1,'tile'])==set(g.sort_values('priority',ascending=False,kind='stable').tile[:k])
    if kind=='full':
        # Reproject prior hard masks by nearest neighbor, without rethresholding.
        with Reader(folder) as reader,Reader(Path('results/confirmatory')/str(s)) as small:
            for line in d.itertuples(index=False):
                for tag in OLD:
                    ref=cv2.resize(small.read(line.id,tag),(line.w,line.h),interpolation=cv2.INTER_NEAREST)
                    np.testing.assert_array_equal(ref,reader.read(line.id,'standard_'+tag))
    print('verified',kind,s,'images',len(d),'tiles',len(t),'image rows',len(x),flush=True)
    return x.assign(seed=s),d.assign(seed=s)
def run(parts):
    rows=[];work=[];dec=[];events=[];photometric=[];total={}
    for kind in parts:
        frames=[]
        for s in ORDER:
            x,d=check(kind,s)
            frames.append(x)
            for (ds,m),g in x.groupby(['ds','method']):
                rows.append(dict(experiment=kind,scope=ds,method=m,budget=50 if m=='crackpath50' else 100,
                    stratum='all',level='all',seed=s,**aggregate(g)))
            for ds,g in d.groupby('ds'):
                work.append(dict(experiment=kind,scope=ds,seed=s,images=len(g),groups=g.group.nunique(),tiles=g.tiles.sum(),
                    selected50=g.restored50.sum(),total_seconds=g.joint_all_seconds.sum(),seconds_per_image=g.joint_all_seconds.mean(),
                    ms_per_tile=1000*g.joint_all_seconds.sum()/g.tiles.sum(),mpix_per_second=(g.h*g.w).sum()/1.e6/g.joint_all_seconds.sum()))
            if kind=='full':
                photometric.append(d.set_index('id')[[k for k in d.columns if k.endswith('occupancy') or k.endswith('ge025')]+['ds','group','gt_pixels','h','w']])
        data=pd.concat(frames,ignore_index=True)
        total[kind]=dict(rows=len(data),tiles=int(sum(w['tiles'] for w in work if w['experiment']==kind)),
                       references=len(data)//len(METHODS[kind]))
        for ds,a in data.groupby('ds'):
            for lab in ['crackpath50','crackpath']:
                for b in ['bicubic','real','union']:
                    events.extend(compare(a,lab,b,'tile_'+kind,ds,CROSS+['new_break','recovered']))
        dec.append(data.assign(method=kind+'_'+data.method))
    if photometric:
        photo=photometric[0]
        for x in photometric[1:]:pd.testing.assert_frame_equal(photo,x,check_exact=True)
        write(photo.reset_index(),'sensor_occupancy')
        print('area',photo.drop(columns='group').groupby('ds').mean().round(5).to_string())
    t=pd.concat(dec,ignore_index=True)
    for ds,g in t.groupby('ds'):
        if 'full' in parts:
            for lab in OLD:events.extend(compare(g,'full_'+lab,'full_standard_'+lab,'field_of_view',ds,CROSS))
            events.extend(compare(g,'full_direct512','full_bicubic','field_of_view',ds,CROSS))
        if 'native' in parts and 'full' in parts:
            for lab in BASE:events.extend(compare(g,'native_'+lab,'full_'+lab,'observed_vs_quarter',ds,CROSS))
            for lab in ('bicubic','crackpath'):
                events.extend(compare(g,'native_'+lab,'full_direct512','observed_vs_direct512',ds,CROSS))
    tag='sensor' if len(parts)==2 else 'sensor_first'
    a,b=summarise(rows,tag)
    write(formal_pvalues(events),'paired_'+tag)
    w=pd.DataFrame(work)
    write(w,tag+'_execution_seeds')
    write(intervals(w,['scope','experiment']),tag+'_execution_summary')
    write_json('results/audit/'+tag+'_execution.json',total)
    print(tag,len(a),len(b),len(events),total,flush=True)
if __name__=='__main__':
    if '--trial' in sys.argv:
        for mode in METHODS:check(mode,3407,True)
    else:run(['full'] if '--first' in sys.argv else list(METHODS))
