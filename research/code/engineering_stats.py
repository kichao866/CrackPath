"""Audit original-resolution tiling, accounting and unpaired field predictions.
Photo and label files are optional. Pairwise agreement of predictions is not accuracy.
"""
from common import *
from group_union import whole_rows
from analysis_tables import intervals,write
import pandas as pd,numpy as np,cv2,sys,itertools
def offsets(n):
    if n<=128:return [0]
    return list(range(0,n-128,112))+[n-128]
def locs(h,w):
    return [(y,x) for y in offsets(h) for x in offsets(w)]
def read(p):
    m=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    assert m is not None and m.ndim==2 and m.dtype==np.uint8 and ((m==255)|(m==0)).all()
    return m==255
def valid_bits(x,n=14):
    return (x>=0).all() and (x<(1<<n)).all()
def whole(seed,trial=False):
    folder=Path('tmp/whole_try' if trial else 'results/whole')/str(seed)
    a=read_json(folder/'complete.json')
    ids=whole_rows()
    if trial:ids=[ids[0],ids[-1]]
    assert a['images']==len(ids) and a['patch']==128 and a['stride']==112
    t=pd.read_csv(folder/'tiles.csv.gz');d=pd.read_csv(folder/'decisions.csv.gz');z=pd.read_csv(folder/'images.csv.gz')
    assert d.id.tolist()==[r['id'] for r in ids]
    assert not t.duplicated(['id','tile']).any() and len(t)==d.tiles.sum()
    assert d.base_disagreement.eq(0).all() and valid_bits(t.bits50) and valid_bits(t.bits100)
    assert t[t.restored50==0].bits50.eq(0).all() and t.restored50.isin([0,1]).all()
    frames=[]
    for i,r in enumerate(ids):
        uid=r['id'];g=d.iloc[i];parts=t[t.id==uid]
        assert (g.h,g.w)==(r['height'],r['width'])
        expected=locs((r['height']+3)//4,(r['width']+3)//4)
        assert g.tiles==len(expected)==len(parts)
        assert parts.tile.tolist()==list(range(len(expected))) and list(zip(parts.y_lr,parts.x_lr))==expected
        frames0=[]
        for q in (50,100):
            row={k.split('_',1)[1]:v for k,v in g.items() if k.startswith(str(q)+'_')}
            assert row['restored_tiles']==(q*len(parts)+50)//100
            assert row['restored_tiles']==(parts.restored50.sum() if q==50 else len(parts))
            assert row['tiles']==len(parts) and row['restored_pixels']==512**2*row['restored_tiles']
            assert row['selected_ops']==sum(int(k).bit_count() for k in parts[f'bits{q}'])
            np.testing.assert_allclose(row['whole_ms'],row['total_ms']+row['stitch_and_tile_ms']+row['threshold_ms'],rtol=1e-8)
            np.testing.assert_allclose(row['whole_fps']*row['whole_ms'],1000,rtol=1e-7)
            components=['preprocess_ms','base_ms','decision_ms','sr_and_segment_ms','graph_ms','stitch_and_tile_ms','threshold_ms']
            other=row['whole_ms']-sum(row[k] for k in components)
            assert other>=-1e-6
            h=z[(z.id==uid)&(z.method=='crackpath'+str(q))].iloc[0]
            assert h.tp+h.fp==row['foreground']
            frames0.append(dict(seed=seed,id=uid,group=r['group'],height=g.h,width=g.w,budget=q,overhead_ms=other,
                            **row))
        frames.extend(frames0)
    return frames
def audit_whole():
    rows=[r for seed in SEEDS for r in whole(seed)]
    df=pd.DataFrame(rows);assert len(df)==1200 and df.group.nunique()==176
    write(df,'whole_components')
    data=[]
    for (s,q),t in df.groupby(['seed','budget']):
        record=t[[k for k in df if k.endswith('_ms')]].mean().to_dict()
        record.update(seed=s,budget=q,images=len(t),tiles=t.tiles.sum(),restored=t.restored_tiles.sum(),
             fps=1000/t.whole_ms.mean(),p50_ms=t.whole_ms.median(),p90_ms=t.whole_ms.quantile(.9),p95_ms=t.whole_ms.quantile(.95),
             peak_mib=read_json(f'results/whole/{s}/complete.json')['peak_mib'])
        data.append(record)
    results=pd.DataFrame(data)
    write(results,'whole_components_seeds');write(intervals(results,['budget']),'whole_components_summary')
    write_json('results/audit/whole_execution.json',dict(images=len(df)//2,image_budget_pairs=len(df),tiles_per_seed=int(df.tiles.sum()//6),
               unique_images=df.id.nunique(),groups=df.group.nunique(),base_disagreements=0))
    print(results[['seed','budget','tiles','restored','fps','whole_ms']].round(3).to_string(index=False))
def field(seed,number,trial=False):
    root=Path('tmp/field' if trial else 'results/field')/str(seed)/str(number)
    meta=read_json(root/'complete.json')
    assert not meta['reference'] and bool(meta['trial'])==trial and meta['seed']==seed
    h,w=meta['shape']
    if not trial:assert (h,w)==(6144,8192)
    v=pd.read_csv(root/'decisions.csv.gz')
    coords=locs(h,w)
    assert list(zip(v.y,v.x))==coords and v.tile.tolist()==list(range(len(coords))) and len(coords)==meta['tiles']
    assert valid_bits(v.bits) and v.recovered.isin([0,1]).all() and v[v.recovered==0].bits.eq(0).all()
    assert v.cohort.eq(v.tile//32).all()
    assert (v[v.recovered==0].foreground_pre==v[v.recovered==0].foreground_post).all()
    assert (v[v.bits==0].foreground_pre==v[v.bits==0].foreground_post).all()
    by=v.groupby('cohort')
    assert (by.recovered.sum()==(by.size()+1)//2).all()
    assert by.cohort_ms.nunique().eq(1).all() and v.recovered.sum()==meta['restored']
    np.testing.assert_allclose(by.cohort_ms.first().sum(),meta['pipeline_seconds']*1000,rtol=1.e-8)
    assert meta['pipeline_seconds']<=meta['wall_seconds'] and meta['wall_seconds']>0
    mb=read(root/'bicubic.png');ma=read(root/'crackpath50.png')
    assert mb.shape==ma.shape==(h,w)
    assert (mb.sum(),ma.sum(),(ma&~mb).sum(),(mb&~ma).sum())==tuple(meta[k] for k in ['base_pixels','post_pixels','new_pixels','deleted_pixels'])
    photo=Path(meta['image'])
    if photo.exists():
        with photo.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['source_sha256']
    result={k:v for k,v in meta.items() if k not in ['shape','trial','image','reference','source_sha256']}
    result.update(case=number,height=h,width=w,megapixels=h*w/1.e6,foreground_base=mb.mean(),foreground_post=ma.mean(),
                  changed_pixel_fraction=(mb!=ma).mean(),throughput_mpix_s=h*w/1.e6/meta['wall_seconds'],
                  nonempty_plans=int((v.bits!=0).sum()),selected_ops=sum(int(k).bit_count() for k in v.bits),
                  time_outside_network_s=meta['wall_seconds']-meta['pipeline_seconds'])
    return result,(mb,ma),meta['source_sha256'],v.recovered.to_numpy()
def fields():
    rows=[];pair=[]
    for num in [1,2,3]:
        masks={};image=[];selected={}
        for seed in SEEDS:
            record,a,digest,d=field(seed,num)
            rows.append(record);masks[seed]=a;image.append(digest);selected[seed]=d
        assert len(set(image))==1
        for j,m in enumerate(['bicubic','crackpath50']):
            for s,t in itertools.combinations(SEEDS,2):
                a=masks[s][j];b=masks[t][j]
                union=(a|b).sum();inter=(a&b).sum()
                pair.append(dict(case=num,method=m,seed1=s,seed2=t,intersection_px=inter,union_px=union,
                      predicted_set_agreement=float(inter)/union if union else np.nan,
                      pixel_disagreement=float((a!=b).mean()),
                      selection_disagreement=float((selected[s]!=selected[t]).mean()) if j else np.nan))
        del masks
    df=pd.DataFrame(rows)
    write(df,'field_detailed_seeds');write(intervals(df,['case']),'field_detailed_summary')
    write(pd.DataFrame(pair),'field_stability')
    write_json('results/audit/field_execution.json',dict(images=3,seeds=SEEDS,real_annotated=False,tiles=int(df.tiles.sum()),
           restored=int(df.restored.sum()),verified_masks=2*len(df)))
    print(df[['seed','case','tiles','restored','wall_seconds','new_pixels','deleted_pixels']].round(4).to_string(index=False))
if __name__=='__main__':
    for task in sys.argv[1:] or ['whole','field']:
        if task=='whole':audit_whole()
        if task=='field':fields()
        if task=='trial':print(len(whole(3407,True)),field(3407,1,True)[0]['tiles'])
