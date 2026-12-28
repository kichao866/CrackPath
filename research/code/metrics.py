"""Consistent CPU scoring and counterfactual utility; None means undefined for this reference."""
from common import *
import cv2
from skimage.morphology import skeletonize
from _paths import Reference
cv2.setNumThreads(0)
METRICS='iou dice precision recall cldice boundary_f1 apls connected false_link longest_gap length_error relative_length_error tp fp fn tn covered utility predicted_length gap_count_sum apls_forward apls_reverse'.split()
DETAIL='area length endpoints branch_pixels components positive_paths negative_paths skeleton_n'.split()
ACTION='utility iou dice connected false_link covered longest_gap fp fn'.split()
def skeleton(m):
    return skeletonize(np.ascontiguousarray(m,dtype=bool)).astype(np.uint8)
def binary(x):
    return np.ascontiguousarray(x>0,dtype=np.uint8)
def reference(m):
    return Reference(binary(m),skeleton(m))
def detail(ref):
    return dict(zip(DETAIL,ref.details()))
def transitions(old,new,idx):
    """State codes are 00,01,10,11; on a negative route 01 is a false link and 10 a removal."""
    paths=np.asarray(idx,dtype=float).reshape(-1,4)
    if len(paths)==0:return np.array([],int)
    return 2*np.asarray(old)[:,0].astype(int)+np.asarray(new)[:,0].astype(int)
def score(ref,m,base_paths=None):
    stats,raw,rev=ref.evaluate(binary(m),skeleton(m))
    summary={k:v if v>=0 or k=='utility' else None for k,v in zip(METRICS,stats)}
    truepath=int(ref.details()[5])
    y=np.asarray(raw,dtype=float).reshape(-1,7)
    if base_paths is None:base_paths=y
    states=transitions(base_paths,y,ref.paths())
    pos=states[:truepath];neg=states[truepath:]
    summary.update({k:int((q==i).sum()) for q,name in ((pos,'p'),(neg,'n')) for i,k in enumerate([name+'00',name+'01',name+'10',name+'11'])})
    for key,num,den in [('new_break','p10','p11'),('recovered','p01','p00'),('new_false','n01','n00'),('false_removed','n10','n11')]:
        n=summary[num]+summary[den];summary[key]=summary[num]/n if n else None
    return summary,y,states,np.array(rev).reshape(-1,5)
def check():
    gt=np.zeros((128,128),np.uint8)
    gt[22,4:120]=1;gt[95,5:115]=1
    ref=reference(gt)
    perfect,raw,state,rev=score(ref,gt)
    for k in ('iou','dice','cldice','boundary_f1','apls','connected','precision','recall'):assert abs(perfect[k]-1)<1e-6,(k,perfect[k])
    assert perfect['false_link']==0 and perfect['longest_gap']==0
    bad=gt.copy();bad[22,30:37]=bad[22,61:67]=0
    gap,graw,_,_=score(ref,bad,raw)
    assert gap['new_break']>0 and gap['longest_gap']>=2
    assert score(ref,gt,graw)[0]['recovered']==1
    wrong=gt.copy();wrong[22:96,50]=1
    assert score(ref,wrong,raw)[0]['new_false']==1
    wr=score(ref,wrong,raw)[1]
    assert score(ref,gt,wr)[0]['false_removed']==1
    ops=np.zeros(gt.shape,np.int32);ops[22,30:37]=1;ops[22,61:67]=2
    scores=np.array(ref.actions(bad,ops,np.arange(4,dtype=np.int32)))
    for mask in range(4):
        z=bad.copy()
        for i in range(2):
            if mask>>i&1:z[ops==i+1]^=1
        np.testing.assert_allclose(scores[mask],ref.quick(z)[0])
    assert abs(scores[3,0]-1)<1e-6
    synergy=scores[3,0]-scores[1,0]-scores[2,0]+scores[0,0]
    assert synergy>0
    empty=np.zeros_like(gt);e=reference(empty)
    assert score(e,empty)[0]['iou']==1 and score(e,empty)[0]['connected'] is None
    assert score(e,gt)[0]['dice']==0
    assert score(ref,empty)[0]['iou']==0
    print('OK',detail(ref),'synergy',synergy,'new break',gap['new_break'])
if __name__=='__main__':check()
