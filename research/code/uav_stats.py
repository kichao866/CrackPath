"""Native sensor grid vs matched experimental preprocessing at each optical zoom.
Ground truth is present only for the 1,200 public labelled examples.
"""
from common import *
from analysis_tables import load,summarise,from_df,formal_pvalues,pair_frame,write,intervals
from budgets import main_folder,MAIN,assemble
from zipfile import ZipFile
import pandas as pd
import cv2
cv2.setNumThreads(0)
def verify(seed):
    source=Path('results/uav_native')/str(seed)
    status=read_json(source/'complete.json')
    assert not status['trial'] and status['labelled']==1200 and status['unlabelled']==300 and status['exported']==4500
    df=pd.read_csv(source/'index.csv.gz')
    labels=select('external','UAV-CrackX')
    no=read_json('data/index/uav_unlabeled.json')
    assert df.id.tolist()==[v['id'] for v in labels+no]
    assert int(df.reference.sum())==1200
    assert df[~df.reference].source_split.unique().tolist()==['val']
    assert df[df.reference].source_split.unique().tolist()==['train']
    assert (df.restored50==(df.tiles+1)//2).all()
    tiles=pd.read_csv(source/'tiling.csv.gz')
    pieces=tiles.groupby('id')
    np.testing.assert_equal(pieces.size().loc[df.id].values,df.tiles.values)
    np.testing.assert_equal(pieces.selected50.sum().loc[df.id].values,df.restored50.values)
    expected=tiles.groupby('id').priority.rank(method='first',ascending=False)<=tiles.id.map(df.set_index('id').restored50)
    assert np.array_equal(expected.astype(int),tiles.selected50)
    names=['bicubic','crackpath50','crackpath100']
    areas=pd.read_csv(source/'images.csv.gz',usecols=['id','method','tp','fp','fn','tn'])
    by_id={r['id']:r for r in labels}
    stats={(r.id,r.method):(r.tp,r.fp,r.fn,r.tn) for r in areas.itertuples()}
    checked=0
    with ZipFile(source/'predictions.zip') as f:
        assert len(f.infolist())==len(set(f.namelist()))==status['exported']
        for record in df.to_dict('records'):
            truth=read_pair(by_id[record['id']],True)[1] if record['reference'] else None
            for key in names:
                raw=f.read(record[key+'_file'])
                assert hashlib.sha256(raw).hexdigest()==record[key+'_sha256']
                a=cv2.imdecode(np.frombuffer(raw,'uint8'),cv2.IMREAD_GRAYSCALE)
                assert a.shape==(record['native_h'],record['native_w']) and a.max()<=1 and int(a.sum())==record[key+'_pixels']
                if truth is not None:
                    tn,fp,fn,tp=np.bincount((a+2*truth).ravel(),minlength=4)
                    assert (tp,fp,fn,tn)==stats[record['id'],key]
                    checked+=1
                else:assert (record['id'],key) not in stats
    assert checked==3600
    assert set(areas.id)==set(df.id[df.reference])
    for key in names:
        s=areas[areas.method==key].set_index('id').loc[df.id[df.reference]]
        assert np.all((s.tp+s.fp).to_numpy()==df.loc[df.reference,key+'_pixels'].to_numpy())
    return dict(seed=seed,verified_predictions=4500,images=1500,labels=1200,without_labels=300,tiles=int(df.tiles.sum()),budget50=int(df.restored50.sum()),
                native_shapes=True,hashes=True,selection=True,unlabelled_excluded=True,ground_truth_checks=checked)
def native():
    full=load('results/uav_native')
    std=load(Path('results/main')/MAIN)
    std=std[(std.ds=='UAV-CrackX')&std.method.isin(['bicubic','real','crackpath','direct_lr','learned_fusion'])].copy()
    zoom={v['id']:v['zoom'] for v in select('external','UAV-CrackX')}
    frames=[];paired=[]
    for name,x,a,others in [('sensor_grid',full,'crackpath100',['bicubic','crackpath50']),('synthetic_x4',std,'crackpath',['bicubic','real','direct_lr','learned_fusion'])]:
        for optical in (0,4,8,16):
            which=x if not optical else x[x.id.map(zoom)==optical]
            assert which.id.nunique()==(1200 if not optical else 400)
            k=name+'_zoom'+(str(optical) if optical else 'all')
            frames.extend(from_df(which,k))
            paired.extend(pair_frame(which,a,others,k))
    s,v=summarise(frames,'uav_zoom')
    write(formal_pvalues(paired),'paired_uav_zoom')
    rows=[]
    for seed in SEEDS:
        index=pd.read_csv(f'results/uav_native/{seed}/index.csv.gz')
        for (source,mag),g in index.groupby(['source_split','zoom']):
            for method in ('bicubic','crackpath50','crackpath100'):
                rows.append(dict(seed=seed,source_split=source,zoom=mag,method=method,images=len(g),
                     fraction=g[method+'_pixels'].sum()/(g.native_h*g.native_w).sum(),empty=float((g[method+'_pixels']==0).mean())))
    d=pd.DataFrame(rows)
    write(d,'uav_prediction_extent_seeds')
    write(intervals(d,['source_split','zoom','method']),'uav_prediction_extent_summary')
    write_json('results/audit/uav_predictions.json',[verify(s) for s in SEEDS])
    print(v[(v.experiment=='sensor_grid_zoomall')][['method','iou_mean','dice_mean','connected_mean','false_link_mean']].to_string(index=False))
if __name__=='__main__':native()
