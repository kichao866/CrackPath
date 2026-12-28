"""Two separate geometric audits. Native vector branches use the supplied sample sequence.
Binary skeleton metrics retain their original path cap. The sensor profiles never enter the model.
"""
from common import read_json,np
from coherent_raster import Raster
from rooted import H,B
from inspection import raster
from metrics import reference
import cv2
cv2.setNumThreads(0)
WIDTH=['width_mm_rangeimg','width_mm']
TRACE=['index','branch','first','last','count','eligible','before_link','cap_samples','possible']
BITS=['P','N','eligible','old_link','possible']
def packed(flags):return sum(int(b)<<i for i,b in enumerate(flags))
def closing(old):
    return cv2.erode(cv2.dilate(old,B),B,borderType=cv2.BORDER_CONSTANT,borderValue=1)
def supported(m):return cv2.dilate(m,H).ravel()
def matches(labels,a,b):
    return (labels[a]>0)&(labels[a]==labels[b])
def separation(ix,j,w):
    y,x=np.divmod(ix,w);v,u=np.divmod(j,w)
    return (y-v)**2+(x-u)**2>=9
def route_table(y,masks,rows):
    origin=masks['bicubic']
    obj=reference(y)
    paths=obj.paths();traces=obj.coords();k=len(traces)
    oracle=Raster(y.shape,paths,traces)
    hit=supported(closing(origin))
    label,_=raster(origin)
    eligible=[];before=[];upper=[]
    for i,line in enumerate(traces):
        a,b=map(int,paths[i][:2])
        assert not paths[i][3] and line[0]==a and line[-1]==b
        use=bool(separation(a,b,y.shape[1]))
        old=bool(matches(label,a,b))
        eligible.append(use);before.append(old)
        upper.append(use and old and 10*int(hit[line].sum())>=7*len(line))
    z=np.uint32([k,len(paths)-k,packed(eligible),packed(before),packed(upper)])
    assert k<=24 and 0<=len(paths)-k<=12
    records=[]
    for (key,mask),r in zip(masks.items(),rows,strict=True):
        p,n,_,pc,nc=oracle.evaluate(mask)
        assert p.bit_count()==r['p01']+r['p11'] and n.bit_count()==r['n01']+r['n11']
        assert r['method']==key and r['positive_paths']==k and r['negative_paths']==len(paths)-k
        if key=='rooted':
            oldpos,oldneg=records[0][:2]
            assert not (oldpos&~p) and oldneg==n and not (p&int(z[2])&~int(z[4]))
            assert not r['p10'] and not r['n01'] and not r['n10']
        records.append([p,n,pc,nc])
    return z,np.asarray(records,dtype='u4')
def vector_table(r,masks,index):
    if not r.get('cvm'):return None
    d=read_json(r['cvm']);a=masks['bicubic'];h,w=a.shape
    assert d['type']=='FeatureCollection' and d['properties']['image']==dict(width_px=w,height_px=h)
    points=[];width=[[],[]];lens=[]
    for v in d['features']:
        assert v['geometry']['type']=='LineString'
        q=np.asarray(v['geometry']['coordinates'])
        assert q.dtype.kind in 'iu' and q.shape[1]==2 and len(q)>=2
        assert (q>=0).all() and (q<[h,w]).all() and np.abs(np.diff(q,axis=0)).max()<=1
        points.append(q[:,0]*w+q[:,1]);lens.append(len(q))
        for j,name in enumerate(WIDTH):
            x=np.asarray(v['properties'][name],float)
            assert len(x)==len(q) and np.isfinite(x).all()
            width[j].append(x)
    count=np.asarray(lens)
    first=np.cumsum(count)-count;last=first+count-1
    pos=np.concatenate(points)
    start,end=pos[first],pos[last]
    valid=separation(start,end,w)
    old=raster(a)[0]
    linked=matches(old,start,end)
    cap=np.add.reduceat(supported(closing(a))[pos],first).astype('i8')
    possible=valid&linked&(10*cap>=7*count)
    trace=np.column_stack([np.full(len(count),index),np.arange(len(count)),start,end,count,valid,linked,cap,possible]).astype('i4')
    bins=[]
    for v in width:
        mm=np.concatenate(v)
        # 0 is missing. Buckets 1..4 are right-closed at 4, 8 and 16 mm.
        bins.append(np.where(mm>0,1+np.searchsorted([4,8,16],mm,side='left'),0))
    def acc(flag):
        return np.stack([np.bincount(q[flag],minlength=5) for q in bins])
    data=[];hits=[];pair_bins=np.bincount(bins[0]*5+bins[1],minlength=25).reshape(5,5)
    total=acc(np.ones(len(pos),bool))
    for name,m in masks.items():
        own,cover=raster(m)
        endpoint=matches(own,start,end)
        c=cover.ravel()[pos]
        supported_count=np.add.reduceat(c,first).astype('i8')
        passed=valid&endpoint&(10*supported_count>=7*count)
        data.append(np.column_stack([endpoint,supported_count,passed]).astype('i4'))
        hits.append(np.stack([acc(m.ravel()[pos]>0),acc(c>0)]))
        if name=='rooted':
            assert np.array_equal(linked,endpoint)
            assert np.all(passed<=possible) and np.all(data[0][:,2]<=passed)
            assert np.all(supported_count>=data[0][:,1])
    assert len(pos)==r['vector_audit']['vertices'] and np.all(total.sum(1)==len(pos))
    return trace,np.stack(data,axis=1),total,np.stack(hits),pair_bins
def save_vectors(path,ids,names,parts):
    index=[];full=[]
    for i,r in enumerate(parts):
        if r is not None:index.append(i);full.append(r)
    assert index
    a,b,c,d,e=zip(*full)
    np.savez_compressed(path,id=np.asarray(ids),index=np.int32(index),methods=names,trace_fields=TRACE,trace=np.concatenate(a),
        fields=['linked','samples','pass'],routes=np.concatenate(b),width=WIDTH,bin_limits=[0,4,8,16],
        total=np.stack(c),hits=np.stack(d),width_joint=np.stack(e))
