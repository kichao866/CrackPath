"""Long-form metrics, with exact-mask deduplication of repeated per-path rows."""
from common import *
from metrics import reference,detail,score,skeleton
import cv2,numpy as np
import csv,gzip,io
from contextlib import ExitStack
from predictions import Writer,compress
cv2.setNumThreads(0)
def strata(ref,y,pre,rgb):
    d=detail(ref);d['crack_width']=d['area']/max(1,d['length'])
    d['width_px']=y.shape[1];d['height_px']=y.shape[0]
    uncovered=skeleton(y)&(1-cv2.dilate(pre,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))))
    _,_,stats,_=cv2.connectedComponentsWithStats(uncovered,connectivity=8)
    d['base_gap_count']=int((stats[1:,4]>=3).sum())
    d['base_gap_pixels']=int(uncovered.sum())
    background=cv2.dilate(y,np.ones((11,11),'uint8'))==0
    edges=cv2.Canny(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),50,120)
    d['bg_edge_density']=float((edges[background]>0).mean()) if background.any() else 0.
    return d
def rounded(x,d=6):
    return '' if x is None else format(x,f'.{d}g') if isinstance(x,(float,np.floating)) else x
FIELDS='id key direction route start_flat end_flat gt_or_source_length negative state connected coverage max_gap gap_count endpoint_match snapped_length apls_score'.split()
def path_rows(writer,uid,key,refpaths,raw,states,rev):
    for i,(p,r,s) in enumerate(zip(refpaths,raw,states)):
        writer.writerow((uid,key,'gt',i,int(p[0]),int(p[1]),rounded(p[2]),int(p[3]),s,int(r[0]),rounded(r[1]),rounded(r[2]),int(r[3]),int(r[4]),rounded(r[5]),rounded(r[6])))
    for i,(a,b,l,lp,apls) in enumerate(rev):
        writer.writerow((uid,key,'pred',i,int(a),int(b),rounded(l),'','','','','','','',rounded(lp),rounded(apls)))
def histogram(p,y):
    return np.bincount((p.flatten().astype('int32')+(y.flatten().astype('int32')<<8)),minlength=512).reshape(2,256)
def evaluate_rows(row,rgb,y,predictions,reference_name,meta=None,probs=None,thresholds=None,ref_override=None):
    """predictions begins with the base (all new-break rates use it). key joins to path table."""
    assert next(iter(predictions))==reference_name
    ref=reference(y) if ref_override is None else ref_override
    gtpaths=ref.paths();base=predictions[reference_name]
    info=strata(ref,y,base,rgb)
    old=None;seen={};images=[];hist={};output=io.StringIO();writer=csv.writer(output,lineterminator='\n')
    uid=row['id'];blocks=[]
    for name,mask in predictions.items():
        h=hashlib.blake2b(mask,digest_size=16).digest()
        if h in seen:values,key=seen[h]
        else:
            values,raw,states,rev=score(ref,mask,old)
            if old is None:old=raw
            key=name
            seen[h]=(values,key)
            if ref_override is None:blocks.append((key,mask.shape[0],mask.shape[1],h.hex(),compress(mask)))
            path_rows(writer,uid,key,gtpaths,raw,states,rev)
        images.append(dict(id=uid,ds=row['ds'],group=row['group'],split=row['split'],method=name,path_key=key,**info,**values))
        if probs is not None and name in probs:
            q=probs[name]
            assert q.dtype==np.uint8 and q.shape==mask.shape
            if thresholds is not None and name in thresholds:assert np.array_equal(q>=thresholds[name],mask>0),name
            hist[name]=histogram(q,y)
    return images,output.getvalue(),meta or {},hist,blocks
def table_cols(rows):
    return list(dict.fromkeys(k for r in rows for k in r))
class Output:
    def __init__(self,dest):
        self.dest=Path(dest);self.dest.mkdir(exist_ok=True,parents=True)
        self.stack=ExitStack()
        self.masks=Writer(self.dest,self.stack) if any(v in self.dest.parts for v in ['main','extension','gap_filter','iso_topology','risk_sweep','transfer','segmentation','whole','graph_eval','trial_eval','whole_try']) else None
        self.images=None;self.decisions=None
        self.count=0;self.nrows=0;self.hist={};self.hist_keys=[]
        self.paths=self.stack.enter_context(gzip.open(self.dest/'paths.csv.gz.part','wt',compresslevel=3,newline=''))
        self.paths.write(','.join(FIELDS)+'\n')
    def start(self,name,keys):
        f=self.stack.enter_context(gzip.open(self.dest/(name+'.csv.gz.part'),'wt',compresslevel=3,newline=''))
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader()
        return w
    def write(self,result):
        rows,paths,decision,hist,blocks=result
        if self.masks is not None:self.masks.add(rows[0]['id'],blocks)
        if not self.images:self.images=self.start('images',table_cols(rows))
        for r in rows:self.images.writerow({k:rounded(v,9) for k,v in r.items()})
        self.paths.write(paths)
        if decision:
            if not self.decisions:self.decisions=self.start('decisions',list(decision))
            self.decisions.writerow(decision)
        for name,v in hist.items():
            k=(rows[0]['ds'],rows[0]['split'],name)
            if k not in self.hist:self.hist[k]=np.zeros((2,256),np.int64)
            self.hist[k]+=v
        self.count+=1;self.nrows+=len(rows)
    def finish(self,stats):
        self.stack.close()
        if self.masks is not None:
            self.masks.finish()
            stats.update(stored_masks=self.masks.n,mask_encoding='zstd frames, little-endian packed bits')
        for file in self.dest.glob('*.csv.gz.part'):file.replace(file.with_suffix(''))
        if self.hist:
            np.savez_compressed(self.dest/'hist.npz',keys=np.array(list(self.hist)),counts=np.stack(list(self.hist.values())))
        write_json(self.dest/'complete.json',dict(images=self.count,image_method_rows=self.nrows,**stats))
    def __enter__(self):return self
    def __exit__(self,*args):self.stack.close()
