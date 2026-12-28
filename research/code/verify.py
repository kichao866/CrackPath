"""Deterministic cross-checks against independent implementations and small constructed cases."""
from common import *
from metrics import *
from operations import *
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from itertools import product
import csv,gzip
def assert_bench():
    check()
    gt=np.zeros((110,110),np.uint8)
    gt[20:93,50]=1;gt[20,10:96]=1;gt[44:46,5:30]=1
    ref=reference(gt)
    f=score(ref,gt)[0]
    assert f['connected']==1 and f['cldice']==1 and f['apls']==1
    assert int(ref.details()[3])>=1
    sk=skeleton(gt);pts=np.where(sk.ravel())[0]
    adjacency=[]
    for i in pts:
        y,x=divmod(i,110)
        for dy,dx in product([-1,0,1],repeat=2):
            if (dy,dx)==(0,0) or not sk[y+dy,x+dx]:continue
            if dy*dx and (sk[y+dy,x] or sk[y,x+dx]):continue
            adjacency.append((i,i+dy*110+dx,math.hypot(dy,dx)))
    a,b,d=zip(*adjacency)
    graph=csr_matrix((d,(a,b)),shape=(gt.size,gt.size))
    for u,v,l,neg in ref.paths():
        length=dijkstra(graph,indices=[int(u)],directed=False)[0,int(v)]
        assert np.isinf(length) if neg else np.isclose(length,l)
    g=np.random.default_rng(3407)
    for i in range(6):
        gt=np.zeros((160,160),np.uint8)
        for _ in range(6):
            cv2.line(gt,tuple(g.integers(0,160,2)),tuple(g.integers(0,160,2)),1,int(g.integers(1,6)))
        pred=np.roll(gt,i,axis=0)
        r=reference(gt)
        info,_,_,_=score(r,pred)
        assert np.isclose(info['iou'],np.sum(pred & gt)/np.sum(pred | gt))
        ps,gs=skeleton(pred),skeleton(gt)
        tp=(ps*gt).sum()/ps.sum();ts=(gs*pred).sum()/gs.sum()
        assert np.isclose(info['cldice'],2*tp*ts/(tp+ts))
        assert info['fp']==int((pred*(1-gt)).sum()) and info['fn']==int(((1-pred)*gt).sum())
    f=np.zeros((4,16,16),np.float32);lr=np.zeros((128,128,3),'uint8')
    a=np.zeros((512,512),np.uint8);a[250:254,10:470]=255
    b=a.copy();b[250:254,30:60]=0;b[200:209,10:40]=255
    z,ops,pre,post=make_graph(a,b,f,f,lr,127)
    assert len(z['nodes'])==2 and set(z['nodes'][:,0])=={1.,-1.}
    assert np.array_equal(apply(pre,ops,3),post)
    assert np.array_equal(apply(pre,ops,0),pre)
    q,ops,x,y=make_graph(a,a,f,f,lr,127)
    assert len(q['nodes'])==0 and q['sets'].tolist()==[0]
    pre,stats=budget_inputs(lr,a,f,127)
    assert pre.shape==(10,32,32) and np.isfinite(stats).all()
    return {'sparse_reference':'scipy dijkstra','cldice':'overlap of independent skeletons','operations':'add/drop/empty','result':'passed'}
def dataset_audit():
    counts={};rows=select();ids={r['id'] for r in rows}
    assignments={(r['group'],r['split']) for r in rows}
    assert len({g for g,s in assignments})==len(assignments)
    assert len(ids)==len(set(r['rgb_sha256'] for r in rows))==len(rows)
    assert all(Path(r['mask']).is_file() and Path(r['img']).is_file() for r in rows)
    assert not {r['group'] for r in read_json('data/index/whole.json')}&{r['group'] for r in select(['train','val'])}
    generated=set();counts['ids']=len(ids)
    for f in sorted(Path('data/index').glob('generated_*.csv.gz')):
        for r in csv.DictReader(gzip.open(f,'rt')):
            k=r['id'],r['scale'],r['degradation'];assert k not in generated
            generated.add(k)
    assert generated==set(product(ids,('2','4','8'),MODES))
    counts['conditions']=len(generated)
    costs=0
    for name,rr in [('real',rows),('swin',select(['test','external','val','dev']))]:
        assert all((Path('cache/sr')/name/(r['id']+'.png')).exists() for r in rr)
        counts[name]=len(rr)
    return counts
if __name__=='__main__':
    stats=assert_bench()
    stats.update(dataset_audit())
    write_json('logs/verify.json',stats)
    print(stats)
