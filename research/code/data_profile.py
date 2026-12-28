"""Dataset coverage, foreground occupancy and crop-to-scene lineage. No predictions used."""
from common import *
from metrics import reference,detail
from group_union import whole_rows
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import cv2
cv2.setNumThreads(0)
def item(r):
    rgb,y=read_pair(r)
    a=detail(reference(y))
    area=int(y.sum())
    assert area==a['area']
    original=r['crack_pixels']/(r['height']*r['width'])
    assert r['split']==r['original_split'] or (r['ds']=='UAV-CrackX' and r['split']=='external' and r['original_split']=='train')
    return dict(id=r['id'],ds=r['ds'],split=r['split'],original_split=r['original_split'],zoom=r.get('zoom'),source_group=r['source_group'],scene=r['group'],h=r['height'],w=r['width'],
        native_pixels=r['crack_pixels'],native_fraction=original,positive=int(area>0),pixels=area,fraction=area/y.size,
        effective_width=area/max(1,a['length']),**{k:v for k,v in a.items() if k!='area'})
def report():
    out=Path('results/audit')
    raw=select()
    with ProcessPoolExecutor(7) as pool:
        df=pd.DataFrame(pool.map(item,raw,chunksize=8))
    df.to_csv(out/'geometry.csv.gz',index=False,compression='gzip')
    counts=[]
    for (ds,split),g in df.groupby(['ds','split']):
        x=g[g.positive==1]
        src=[r for r in read_json('data/index/'+ds+'.json') if r['split']==split]
        counts.append(dict(dataset=ds,split=split,original=len(src),excluded=len(src)-len(g),retained=len(g),
               source_groups=g.source_group.nunique(),scene_groups=g.scene.nunique(),largest_scene=g.scene.value_counts().max(),
               positive=len(x),empty=len(g)-len(x),lost_positives=int(((g.native_pixels>0)&(g.pixels==0)).sum()),
               foreground_native=g.native_fraction.mean(),foreground_512=g.fraction.mean(),
               fg_median_positive=x.fraction.median(),median_width_positive=x.effective_width.median(),median_length_positive=x.length.median(),
               endpoints=int(g.endpoints.sum()),positive_paths=int(g.positive_paths.sum()),negative_paths=int(g.negative_paths.sum()),
               with_positive_paths=int((g.positive_paths>0).sum()),with_negative_paths=int((g.negative_paths>0).sum())))
    c=pd.DataFrame(counts);c.to_csv(out/'coverage.csv',index=False)
    assert c.original.sum()==len(raw)+len(read_json('data/index/exclusions.json'))
    assert not (df.groupby('scene').split.nunique()>1).any()
    assert not (df.groupby('source_group').split.nunique()>1).any()
    print(c[['dataset','split','original','excluded','retained','scene_groups','positive','lost_positives','positive_paths','negative_paths']].to_string(index=False))
    p=pd.read_csv('data/raw/PaveCrack1300/sample_metadata.csv').set_index('image_file')
    rows=read_json('data/index/PaveCrack1300.json')
    actual=[];declared=[];ratio=[];shape=[]
    for r in rows:
        k=p.loc[Path(r['img']).name]
        actual.append(r['crack_pixels']);declared.append(int(k.crack_pixel_count));ratio.append(k.crack_pixel_ratio)
        shape.append([r['width'],r['height']])
    a=np.asarray(actual);u=np.asarray(declared)
    b=a/np.prod(np.array(shape),axis=1)*100
    note=dict(total_images=len(rows),exact_native_count_matches=int((a==u).sum()),
              mean_mask_foreground_percent=float(b.mean()),mean_metadata_percent=float(np.mean(ratio)),
              correlation=float(np.corrcoef(b,ratio)[0,1]),effective_normalization_pixels=float(np.median(u*100/np.array(ratio))),
              adopted_source='Decoded 512x512 PNG masks',all_files_checked=True)
    write_json(out/'pave_metadata.json',note)
    print(note)
    wh=whole_rows()
    x=df[df.ds=='CRACK500']
    a={z['source_group'] for z in wh};b={z['group'] for z in wh}
    overlap=dict(groups=len(a),scenes=len(b),common_sources={},common_scenes={})
    for k,g in x.groupby('split'):
        overlap['common_sources'][k]=len(a&set(g.source_group))
        overlap['common_scenes'][k]=len(b&set(g.scene))
    write_json(out/'whole_overlap.json',overlap)
    print(overlap)
if __name__=='__main__':report()
