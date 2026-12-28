"""Extract the one unresolved common-component case from the original held-out mask and actual route."""
from common import *
from metrics import reference
from predictions import Reader
from negative_verify import source,LOC,sha
import sys,cv2
def extract():
    candidates=[]
    for kind in ('extra','original'):
        for s in SEEDS:
            f=LOC+kind+'_'+str(s)+'.csv.gz'
            for v in source(f):
                drop=int(v['common_ceiling'])^int(v['common_union_certified'])
                if drop:candidates.append((s,kind,v['id'],drop))
    assert len(candidates)==1
    s,kind,uid,drop=candidates[0]
    assert s==2026 and uid=='Concrete400_A_image_316' and kind=='extra' and drop==4096
    route=drop.bit_length()-1
    path=Path('results/acquisition/certified')/str(s)
    record=next(r for r in read_json('results/audit/capture_index.json') if r['id']==uid)
    assert record['original_split']=='validation'
    ref=reference(read_pair(record)[1]);raw=ref.paths()[route]
    assert raw[3]==0
    points=list(map(int,ref.coords()[route]))
    with Reader(path) as f:
        mask=f.read(uid,'bicubic')
        frame=f.index[uid,f.mapping[uid,'bicubic']]
    assert mask.shape==(512,512) and len(points)==138
    result=dict(seed=s,collection=kind,id=uid,route=route,anchors=list(map(int,raw[:2])),length=float(raw[2]),
        base=np.flatnonzero(mask).tolist(),points=points,
        sha256={str(path/t):sha(path/t) for t in ('complete.json','mask_index.csv.gz','masks.zst','paths.csv.gz')},
        digest=frame.blake2b_128,code=sha('code/sharp_build.py'),reference=sha(record['mask']),
        layout='Indices start at 0. index = 512*row + column. Points follow the stored path.')
    return result
if __name__=='__main__':
    info=extract()
    path=Path(LOC)/'sharp_case.json'
    if not path.exists() and '--write' in sys.argv:write_json(path,info)
    assert info==read_json(path)
    print(info['id'],len(info['base']),len(info['points']),info['anchors'],info['points'][0],info['points'][-1])
