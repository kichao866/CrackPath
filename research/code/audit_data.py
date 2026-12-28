"""Independent decoded pixels, canonical rotations/reflections and deterministic LR replay."""
from common import *
from collections import Counter,defaultdict
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import cv2,gzip,csv
from prepare import label
cv2.setNumThreads(0)
def audit_one(r):
    x,y=read_pair(r,native=True)
    rgb=hashlib.sha256(x).hexdigest()
    by=hashlib.sha256(y).hexdigest()
    assert r['rgb_sha256']==rgb and r['binary_sha256']==by
    assert r['crack_pixels']==int(y.sum())
    raw=label(r['ds'],Path(r['annotation']))
    assert np.array_equal(raw,y)
    if r['ds']=='S2DS':
        bgr=cv2.imread(r['annotation'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        assert np.array_equal((bgr==255).all(-1),y)
    # Quarter rotations and mirror transformations at native resolution.
    signatures=[]
    for k in range(4):
        v=np.rot90(x,k)
        for z in [v,v[:,::-1]]:
            h=hashlib.sha256(np.ascontiguousarray(z)).hexdigest()
            signatures.append((z.shape[:2],h))
    canon=min(signatures)[1]
    if x.shape[:2]!=(512,512):x,y=read_pair(r)
    stream={f'{k}_{mode}':hashlib.sha256(degrade(x,r['id'],k,mode)).hexdigest() for k,mode in product([2,4,8],MODES)}
    return r['id'],canon,hashlib.sha256(y).hexdigest(),stream
def run():
    rows=select()
    db={r['id']:r for r in rows}
    gt={};rgb={};dirs=defaultdict(list)
    for f in sorted(Path('data/index').glob('generated_*.csv.gz')):
        with gzip.open(f,'rt') as stream:
            for r in csv.DictReader(stream):
                uid=r['id'];key=r['scale']+'_'+r['degradation']
                assert int(r['width'])==int(r['height'])==512//int(r['scale'])
                assert gt.setdefault(uid,r['sha256_binary512'])==r['sha256_binary512']
                assert key not in rgb.setdefault(uid,{})
                rgb[uid][key]=r['sha256_rgb']
    assert len(db)==len(gt)==len(rows)
    with ProcessPoolExecutor(6) as pool:
        for i,(uid,canonical,y,stream) in enumerate(pool.map(audit_one,rows,chunksize=6)):
            assert y==gt[uid] and stream==rgb[uid],uid
            dirs[canonical].append(uid)
            if i%500==0:print('verified',i,len(rows),round(space(),1),flush=True)
    duplicates=[v for v in dirs.values() if len(v)>1]
    critical=[v for v in duplicates if len(set(db[u]['split'] for u in v))>1]
    whole=read_json('data/index/whole.json')
    w={v['group'].casefold() for v in whole}
    cross={s:len({v.get('source_group',v['group']).casefold() for v in rows if v['split']==s}&w) for s in ['train','val','test','external','dev']}
    from group_union import whole_rows
    wg={r['group'] for r in whole_rows()}
    scene_cross={s:len({v['group'] for v in rows if v['split']==s}&wg) for s in cross}
    assert not any(v for s,v in scene_cross.items() if s!='test')
    exclusions=read_json('data/index/exclusions.json')
    tally=Counter((u['id'].split('_')[0],u['why']) for u in exclusions)
    report=dict(images=len(rows),unique_ids=len(db),replayed_views=sum(len(v) for v in rgb.values()),
                masks_rechecked=len(gt),S2DS_exact_white=True,whole_images=len(whole),whole_group_overlap=cross,whole_scene_overlap=scene_cross,
                unique_canonical_images=len(dirs),dihedral_matches=duplicates,cross_split_dihedral_matches=critical,
                exclusions=[dict(ds=k[0],cause=k[1],n=n) for k,n in sorted(tally.items())],
                original_counts={d:len(read_json('data/index/'+d+'.json')) for d in DOMAINS+EXTERNAL+('CFD',)})
    write_json('results/audit/data.json',report)
    print(report,flush=True)
    assert len(w)==len(whole) and not any(v for s,v in cross.items() if s!='test')
    assert not critical
if __name__=='__main__':run()
