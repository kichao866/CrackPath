"""Load nonbinary raster labels through the midpoint rule. Amendment made before any predictions.
The originally locked data reader refused 3DCrack labels with intermediate values.
Keep its file and hashes intact. Run this adapter for all laser_data steps, including cleaning.
"""
from laser_lock import *
import cv2,laser_data as reader
from collections import Counter
cv2.setNumThreads(0)
ORIGINAL=reader.record
REASON=("The first source unpack stopped at sample_000089. 41 of 250 Georgia Test masks have values other than "
        "0 and 255. A single image, sample_000800, has value 1 on 317741 of 319488 pixels. "
        "Use the original midpoint convention (>=128) for every Georgia raster, retain every frame subject to "
        "the image-only registration screen and report a sensitivity analysis excluding sample_000800. "
        "Retain the supplied vectors independently, with no attempt to replace a raster label with its vectors. "
        "Document discrepancies before inference. IR masks have exactly 0 and 1, keep class 1.")
def amend(new=False):
    screen()
    f=AUD/'annotation_amendment.json'
    if not f.exists():assert new and not INDEX.exists() and not list(RAW.glob('*/*/complete.json'))
    return bind(f,[AUD/'screen.json','code/laser_decode.py'],REASON,new)
def decode(source,key,kind,photo,label,orig,lines=None):
    if source!='3DCrack':return ORIGINAL(source,key,kind,photo,label,orig,lines)
    a=cv2.imread(label['name'],0)
    assert a.dtype==np.uint8 and a.shape==(624,512)
    y=np.uint8(a>=128)*255
    binary=DATA/source/(key+'_binary.png')
    if not binary.exists():assert cv2.imwrite(str(binary),y)
    assert np.array_equal(cv2.imread(str(binary),0),y)
    r=ORIGINAL(source,key,kind,photo,dict(name=str(binary)),orig,lines)
    r['annotation']=label['name']
    labels,n=np.unique(a,return_counts=True)
    r['histogram']={str(t):int(v) for t,v in zip(labels,n,strict=True)}
    r['levels']=labels.tolist()
    if lines:
        obj=read_json(lines['name'])
        pts=np.concatenate([q['geometry']['coordinates'] for q in obj['features']])
        w=a[pts[:,0],pts[:,1]]
        r['vector_audit']=dict(vertices=len(w),positive=int(np.count_nonzero(w>=128)),literal_positive=int(np.count_nonzero(w==255)),
            branches=len(obj['features']),supported=int(np.count_nonzero(cv2.dilate(y,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))[pts[:,0],pts[:,1]])))
    return r
if __name__=='__main__':
    steps=sys.argv[1:] or ['unpack','features','vote','confirm']
    if 'amend' in steps:print('amended',amend(True))
    h=amend()
    space(11.5)
    if 'unpack' in steps:
        reader.record=decode
        reader.unpack_all()
        vv=[r for r in read_json(TMP/'candidates.json') if r['ds']=='3DCrack']
        dirty=[v['id'] for v in vv if not set(v['levels'])<={0,255}]
        bad=next(v for v in vv if v['sample']=='sample_000800')
        assert len(dirty)==41 and bad['histogram']['1']==317741
        totals=sum((Counter(v['vector_audit']) for v in vv if v['cvm']),Counter())
        q=dict(amendment=h,non_binary=dirty,ambiguous=bad,vector_counts=dict(totals),native_pixels=sum(v['crack_pixels'] for v in vv),
               source=sha(AUD/'source.json'))
        reader.stable(AUD/'annotation_check.json',q)
        print('vector data',dict(totals),'affected rasters',len(dirty),flush=True)
    if set(steps)&{'features','vote','confirm'}:reader.screen_all(steps)
    if 'clean' in steps:reader.clean()
