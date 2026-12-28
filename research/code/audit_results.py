"""Independent streamed reconciliation of every result row and both path directions.
A separate JSON is stored per immutable result folder. A successful rerun can
reuse a verification only if the source file sizes and SHA-256 values still match.
"""
from common import *
from collections import Counter
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import csv,gzip,sys,argparse
from group_union import whole_rows
from raw import FIELDS
from predictions import Reader,decode
GROUND={}
def capture_gt(areas):
    from concurrent.futures import ThreadPoolExecutor
    def prepare(r,native):
        _,mask=read_pair(r,native)
        return (r['id'],mask.shape[0],mask.shape[1]),np.packbits(mask,bitorder='little')
    with ThreadPoolExecutor(5) as pool:
        if set(areas)&{'specialist','joint_sr','cross','exchange','background','certified','acquisition','segmentation','main','extension','gap_filter','iso_topology','controlled','extended_fp','factor_grid','risk_sweep','transfer','online','context','branch_development','branch_evaluation','exhaustive','observed_dev','observed','support_dev','support','multiscale_dev','multiscale_test','guard_test','guard_dev','complement_dev','complement_screen','complement_test','noise_shift'}:
            GROUND.update(pool.map(lambda r:prepare(r,False),select(['test','external','val','dev'])))
        if set(areas)&{'confirmatory','multiscale_confirm','guard_confirm','complement_confirm'} and Path('results/audit/confirmation.json').exists():
            GROUND.update(pool.map(lambda r:prepare(r,False),read_json('results/audit/confirmation.json')))
        if set(areas)&{'sensor_full','sensor_native'} and Path('results/audit/sensor_plan.json').is_file():
            GROUND.update(pool.map(lambda r:prepare(r,True),read_json('results/audit/confirmation.json')))
        if set(areas)&{'acquisition','capture_full'} and Path('results/audit/capture_index.json').is_file():
            study=read_json('results/audit/capture_index.json')
            if 'acquisition' in areas:GROUND.update(pool.map(lambda r:prepare(r,False),study))
            if 'capture_full' in areas:GROUND.update(pool.map(lambda r:prepare(r,True),[r for r in study if r['ds']=='LSU']))
        if 'dam' in areas and Path('results/audit/dam_manifest.json').exists():
            GROUND.update(pool.map(lambda r:prepare(r,False),read_json('results/audit/dam_manifest.json')))
        if 'whole' in areas:GROUND.update(pool.map(lambda r:prepare(r,True),whole_rows()))
    print('independent GT rasters',len(GROUND),flush=True)
def check_masks(path,v,meta):
    if path.parts[1] not in ['specialist','joint_sr','cross','exchange','background','certified','acquisition','segmentation','main','extension','gap_filter','iso_topology','controlled','extended_fp','factor_grid','risk_sweep','transfer','whole','online','context','branch_development','branch_evaluation','exhaustive','observed_dev','observed','support_dev','support','confirmatory','multiscale_dev','multiscale_test','multiscale_confirm','guard_dev','guard_test','guard_confirm','sensor_full','sensor_native','capture_full','complement_dev','complement_screen','complement_test','complement_confirm','dam','noise_shift']:return 0
    counts={(r.id,r.method):(r.tp,r.fp,r.fn) for r in v[v.method==v.path_key].itertuples(index=False)}
    size=(path/'masks.zst').stat().st_size
    with Reader(path) as reader:
        assert len(counts)==meta['stored_masks']==len(reader.index)
        start=0
        for (uid,key),row in reader.index.items():
            assert row.offset==start and row.bytes>0
            a=decode(reader.stream.read(row.bytes),row.height,row.width,row.blake2b_128)
            start+=row.bytes
            tp,fp,fn=counts[uid,key]
            assert int(a.sum())==tp+fp
            if GROUND:
                gt=GROUND[uid,row.height,row.width]
                mask=np.packbits(a,bitorder='little')
                assert int(np.bitwise_count(mask & gt).sum())==tp
                assert int(np.bitwise_count(gt).sum())==tp+fn
        assert start==size and reader.stream.read(1)==b''
    return len(counts)
ROOTS=['specialist','joint_sr','cross','exchange','background','certified','acquisition','dev','dev2','main','extension','gap_filter','iso_topology','controlled','extended_fp','factor_grid','risk_sweep','transfer','segmentation','whole','dense','uav_native','online','context','branch_development','branch_evaluation','exhaustive','observed_dev','observed','support_dev','support','confirmatory','multiscale_dev','multiscale_test','multiscale_confirm','guard_dev','guard_test','guard_confirm','sensor_full','sensor_native','capture_full','complement_dev','complement_screen','complement_test','complement_confirm','dam','noise_shift']
def sha(file):
    with file.open('rb') as data:return hashlib.file_digest(data,'sha256').hexdigest()
def compare(a,b,tolerance=1.e-6):
    np.testing.assert_allclose(a,b,atol=tolerance,rtol=tolerance,equal_nan=True)
def div(a,b,when=np.nan):
    return np.divide(a,b,out=np.broadcast_to(when,a.shape).astype('float64').copy(),where=b>0)
def pixel_check(v):
    tp,fp,fn,tn=[v[k].values.astype(float) for k in ('tp','fp','fn','tn')]
    assert min(np.min(x) for x in (tp,fp,fn,tn))>=0
    assert np.all(tp+fp+fn+tn==v.width_px*v.height_px) and np.all(tp+fn==v.area)
    compare(div(tp,tp+fp+fn,1.),v.iou)
    compare(div(2*tp,2*tp+fp+fn,1.),v.dice)
    compare(div(tp,tp+fp,(tp+fn)==0),v.precision)
    compare(div(tp,tp+fn,(tp+fp)==0),v.recall)
    for kind,paths,metric in [('p','positive_paths','connected'),('n','negative_paths','false_link')]:
        state=v[[kind+f'{i:02b}' for i in range(4)]].values
        assert np.all(state>=0) and np.array_equal(state.sum(1),v[paths].to_numpy())
        compare(div(state[:,1]+state[:,3],state.sum(1)),v[metric])
    for name,i,j in [('new_break','p10','p11'),('recovered','p01','p00'),('new_false','n01','n00'),('false_removed','n10','n11')]:
        compare(div(v[i].to_numpy(),(v[i]+v[j]).to_numpy()),v[name])
    calc=.45*v.dice+.15*v.iou+.25*v.connected.fillna(0)+.15*v.covered.fillna(0)-.2*v.false_link.fillna(0)
    compare(calc,v.utility)
    compare(abs(v.length-v.predicted_length),v.length_error,3.e-4)
    for k in ('iou','dice','cldice','precision','recall','apls','apls_forward','apls_reverse','boundary_f1','connected','false_link','new_break','covered'):
        z=v[k].dropna()
        assert ((z>=0)&(z<=1)).all(),k
    for k in ('tp','fp','fn','tn','iou','cldice','dice','precision','recall','utility','boundary_f1','length','predicted_length'):
        assert np.isfinite(v[k]).all(),k
    return len(v)
def same(a,b,tol=2.e-5):
    if b is None:return pd.isna(a)
    return abs(a-b)<=tol*max(1.,abs(b))
def path_check(folder,v):
    real=v[v.method==v.path_key];ref={(r.id,r.method):r for r in real.itertuples(index=False)}
    assert len(ref)==len(real)
    lookup=real.set_index(['id','method'])
    keys=pd.MultiIndex.from_frame(v[['id','path_key']])
    actual=lookup.loc[keys].reset_index(drop=True)
    for k in ('tp','fp','fn','tn','iou','cldice','dice','precision','recall','apls','boundary_f1','utility','connected','new_break','false_link','longest_gap'):
        compare(actual[k].to_numpy(),v[k].to_numpy())
    npos=nneg=nreverse=referenced=0
    route_owners=set()
    with gzip.open(folder/'paths.csv.gz','rt',newline='') as stream:
        reader=csv.reader(stream)
        assert next(reader)==FIELDS
        for uid,part in groupby(reader,key=lambda r:r[0]):
            template=None
            for key,block in groupby(part,key=lambda r:r[1]):
                entry=(uid,key)
                assert entry not in route_owners,entry
                route_owners.add(entry)
                r=ref[entry];maxi=int(r.width_px*r.height_px)
                state=[0]*8
                gap=0.;miss=0;cover=0.
                lens=[0,0];totals=[0.,0.]
                labels=[]
                for line in block:
                    assert len(line)==len(FIELDS) and line[2] in ('gt','pred')
                    rev=int(line[2]=='pred')
                    path_id=int(line[3])
                    if rev:assert path_id==lens[1]
                    else:assert path_id==len(labels)
                    assert 0<=int(line[4])<maxi and 0<=int(line[5])<maxi and float(line[6])>0
                    if not rev:
                        negative=int(line[7]);s=int(line[8])
                        assert negative in (0,1) and s in range(4)
                        assert int(line[9])==(s&1)
                        labels.append((line[4],line[5],line[6],negative,s//2))
                        state[4*negative+s]+=1
                        if negative:
                            assert float(line[-1])==-1 and float(line[-2])==-1
                            nneg+=1;continue
                        npos+=1
                        c=float(line[10]);assert 0.<=c<=1.
                        gap=max(gap,float(line[11]));miss+=int(line[12]);cover+=c
                        if s&1:assert int(line[13])==1 and c>=.699999
                    else:nreverse+=1
                    length=float(line[6]);snap=float(line[-2]);score=float(line[-1])
                    assert score>=0 and score<=1
                    correct=0. if snap<0 else max(0.,1.-abs(snap-length)/length)
                    assert same(score,correct,2.5e-5),(entry,score,correct,snap,length)
                    lens[rev]+=1;totals[rev]+=score
                if template is None:template=labels
                assert labels==template,entry
                assert state==[r.p00,r.p01,r.p10,r.p11,r.n00,r.n01,r.n10,r.n11],entry
                assert same(r.longest_gap,gap) and r.gap_count_sum==miss
                assert same(r.covered,cover/lens[0] if lens[0] else None)
                for i,k in enumerate(('apls_forward','apls_reverse')):
                    assert same(getattr(r,k),totals[i]/lens[i] if lens[i] else None),entry
                if (r.area==0)!=(r.tp+r.fp==0):score=0.
                elif min(lens)>0:
                    x,y=totals[0]/lens[0],totals[1]/lens[1]
                    score=2*x*y/(x+y) if x+y>0 else 0.
                elif max(lens)>0:score=sum(totals)/sum(lens)
                else:score=None
                assert same(r.apls,score),entry
                referenced+=len(labels)+lens[1]
    for entry,r in ref.items():
        if entry not in route_owners:
            assert r.positive_paths+r.negative_paths==0 and pd.isna(r.apls_reverse),entry
    assert referenced==npos+nneg+nreverse
    expanded=int((v.positive_paths+v.negative_paths).sum())
    return dict(unique_masks=len(ref),aliases=len(v)-len(ref),stored_paths=referenced,
        positive_paths=npos,negative_paths=nneg,reverse_paths=nreverse,unaliased_gt_path_rows=expanded)
def check_hist(path,df,meta):
    if not path.exists():return 0
    n=0
    with np.load(path) as hist:
        assert len(hist['keys'])==len(hist['counts'])
        grouped=df.groupby(['ds','split','method'])[['tp','fp','fn','tn']].sum()
        for k,c in zip(hist['keys'],hist['counts']):
            ds,split,name=k
            g=grouped.loc[(ds,split,name)]
            assert c[0].sum()==g.fp+g.tn and c[1].sum()==g.tp+g.fn
            if name not in ('direct_lr','learned_fusion') and 'threshold' in meta:
                cut=meta['threshold']
                assert c[0,cut:].sum()==g.fp and c[1,cut:].sum()==g.tp,(path,name,cut)
            n+=1
    return n
def validate(folder):
    path=Path(folder)
    source=path.parts[1]
    meta=read_json(path/'complete.json')
    digest={q.name:sha(q) for q in path.iterdir() if q.name in ('images.csv.gz','paths.csv.gz','complete.json','hist.npz','decisions.csv.gz','tiles.csv.gz','tiling.csv.gz','predictions.zip','index.csv.gz','mask_index.csv.gz','masks.zst')}
    out=Path('results/audit/integrity')/('_'.join(path.parts[1:])+'.json')
    need=source in ('specialist','joint_sr','cross','exchange','background','certified','acquisition','segmentation','main','extension','gap_filter','iso_topology','controlled','extended_fp','factor_grid','risk_sweep','transfer','whole','online','context','branch_development','branch_evaluation','exhaustive','observed_dev','observed','support_dev','support','confirmatory','multiscale_dev','multiscale_test','multiscale_confirm','guard_dev','guard_test','guard_confirm','sensor_full','sensor_native','capture_full','complement_dev','complement_screen','complement_test','complement_confirm','dam','noise_shift')
    if out.exists():
        old=read_json(out)
        if old['sha256']==digest and 'checked_masks' in old and (not GROUND or old['truth_replayed'] or not need):return old
    if source in ('dev','dev2','branch_development','observed_dev','support_dev','multiscale_dev','guard_dev','complement_dev','complement_screen','noise_shift'):rows=select(['val','dev'])
    elif source in ('main','segmentation','specialist','joint_sr','cross','exchange','background','certified'):rows=select(['val','dev','test','external'])
    elif source=='transfer' and '_swin' in str(path):rows=select(['val','test','external'])
    elif source in ('dense','transfer','extension','gap_filter','iso_topology','controlled','extended_fp','factor_grid','risk_sweep','context','branch_evaluation','exhaustive','observed','support','multiscale_test','guard_test','complement_test'):rows=select(['test','external'])
    elif source=='online':rows=select(['test','external'],DOMAINS+PRIMARY_EXTERNAL)
    elif source in ('confirmatory','multiscale_confirm','guard_confirm','complement_confirm','sensor_full','sensor_native'):rows=read_json('results/audit/confirmation.json')
    elif source in ('acquisition','capture_full'):
        rows=[r for r in read_json('results/audit/capture_index.json') if source=='acquisition' or r['ds']=='LSU']
    elif source=='dam':rows=read_json('results/audit/dam_manifest.json')
    elif source=='whole':rows=whole_rows()
    elif source=='uav_native':rows=select('external','UAV-CrackX')
    else:raise ValueError(str(folder))
    v=pd.read_csv(path/'images.csv.gz')
    assert len(v)==meta['image_method_rows']
    assert len(rows)==meta['images']==v.id.nunique()
    assert not v.duplicated(['id','method']).any()
    assert len(v)==len(rows)*v.method.nunique()
    assert dict(zip(v.id,v.group))=={r['id']:r['group'] for r in rows}
    if (path/'decisions.csv.gz').is_file():
        d=pd.read_csv(path/'decisions.csv.gz')
        assert d.id.tolist()==[r['id'] for r in rows]
        if 'chosen_nodes' in d:
            assert (d.chosen_nodes<=d.n_nodes).all()
            for key in [col for col in d if col.startswith('bits_')]:
                assert (d[key]>=0).all() and np.all(d[key].values<(1<<d.n_nodes.values))
    result=dict(folder=str(path),images=len(rows),methods=sorted(v.method.unique()),checked_rows=pixel_check(v),
                histograms=check_hist(path/'hist.npz',v,meta),checked_masks=check_masks(path,v,meta),
                truth_replayed=bool(GROUND and need),sha256=digest,**path_check(path,v))
    write_json(out,result)
    return result
def run():
    p=argparse.ArgumentParser()
    p.add_argument('areas',nargs='*',default=ROOTS);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--with-truth',action='store_true')
    opt=p.parse_args();folders=[]
    if opt.with_truth:capture_gt(opt.areas)
    for key in opt.areas:
        assert key in ROOTS
        folders.extend(sorted({x.parent for x in (Path('results')/key).rglob('complete.json')}))
    assert folders
    status=[];t=time.time()
    with ProcessPoolExecutor(opt.workers) as pool:
        for j,v in enumerate(pool.map(validate,folders)):
            print(j+1,len(folders),v['folder'],v['checked_rows'],v['stored_paths'],round(time.time()-t,2),flush=True)
            status.append(v)
    if set(opt.areas)==set(ROOTS):
        write_json('results/audit/integrity_summary.json',dict(folders=len(status),by_experiment=dict(Counter(Path(v['folder']).parts[1] for v in status)),
                   **{k:int(sum(x[k] for x in status)) for k in ['images','checked_rows','unique_masks','aliases','checked_masks','stored_paths','positive_paths','negative_paths','reverse_paths','unaliased_gt_path_rows','histograms']}))
if __name__=='__main__':run()
