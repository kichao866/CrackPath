"""Actual unpaired field photos. No reference annotation, no accuracy claimed.

Recover a fixed proportion within consecutive cohorts of 32 native 128-pixel
observations. Reproject each 4x confidence map to the native grid by area averaging.
The full image is never resized as a substitute for the low-resolution input.
"""
from common import *
from deployment import Pipeline,offsets
from PIL import Image
import cv2,torch,gzip,csv,argparse
def cases():
    return sorted(Path('vendor/SZCrack/UAV_test_DonghaiBridge').glob('*.JPG'))
def raw_image(path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert image is not None,path
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
def locs(h,w):
    return [(y,x) for y in offsets(h,128,112) for x in offsets(w,128,112)]
class FieldMerge:
    def __init__(self,h,w):
        self.a=np.zeros((h,w),np.float32);self.b=np.zeros_like(self.a);self.w=np.zeros_like(self.a)
        t=(1.-np.abs(np.linspace(-1,1,128,dtype=np.float32)))*8.
        t=t.clip(.05,1.)
        self.window=np.outer(t,t)
    def add(self,y,x,pre,post):
        ind=np.s_[y:y+128,x:x+128]
        self.a[ind]+=cv2.resize(pre,(128,128),interpolation=cv2.INTER_AREA)*self.window
        self.b[ind]+=cv2.resize(post,(128,128),interpolation=cv2.INTER_AREA)*self.window
        self.w[ind]+=self.window
    def finish(self):
        assert self.w.min()>0
        return [np.rint(v/self.w).clip(0,255).astype('uint8') for v in (self.a,self.b)]
def execute(model,image_path,out,trial=False):
    if (out/'complete.json').exists():return
    out.mkdir(exist_ok=True,parents=True)
    x=raw_image(image_path)
    if trial:x=x[:384,:512].copy()
    h,w=x.shape[:2];merger=FieldMerge(h,w)
    locations=locs(h,w);n=len(locations)
    torch.cuda.reset_peak_memory_stats()
    model.infer(x[None,:128,:128].copy(),1.)
    start=time.monotonic()
    spent=0.;count=0
    with gzip.open(out/'decisions.csv.gz','wt',compresslevel=4) as f:
        writer=csv.writer(f)
        writer.writerow('cohort tile y x recovered bits cohort_ms foreground_pre foreground_post'.split())
        for i in range(0,n,32):
            block=locations[i:i+32]
            lr=np.stack([x[y:y+128,j:j+128] for y,j in block])
            merged,stats,p0,ids,bits=model.infer(lr,.5,return_base=True)
            flags=dict(zip(ids,bits));spent+=stats['total_ms'];count+=len(flags)
            for k,(y,j) in enumerate(block):
                merger.add(y,j,p0[k],merged[k])
                writer.writerow((i//32,i+k,y,j,int(k in flags),int(flags.get(k,0)),stats['total_ms'],int((p0[k]>=model.thr).sum()),int((merged[k]>=model.thr).sum())))
            if i%512==0:print(image_path.stem,i,n,round(time.monotonic()-start,1),round(space(),1),flush=True)
    before,after=merger.finish()
    mb=before>=model.thr;ma=after>=model.thr
    elapsed=time.monotonic()-start
    for name,v in [('bicubic',mb),('crackpath50',ma)]:
        assert cv2.imwrite(str(out/(name+'.png')),255*v.astype('uint8'),[cv2.IMWRITE_PNG_COMPRESSION,6])
    assert count==(len(locations)+1)//2
    with image_path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    write_json(out/'complete.json',dict(image=str(image_path),seed=model.seed,shape=[h,w],reference=False,source_sha256=sha,
               threshold=model.thr,tiles=n,restored=count,base_pixels=int(mb.sum()),post_pixels=int(ma.sum()),
               new_pixels=int((ma&~mb).sum()),deleted_pixels=int((mb&~ma).sum()),pipeline_seconds=spent/1000.,
               wall_seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20,trial=trial))
def run():
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('--trial',action='store_true');a=p.parse_args()
    torch_setup(a.seed,.24)
    files=cases();assert len(files)==3
    model=Pipeline(a.seed,bs=4)
    dest=Path('tmp/field' if a.trial else 'results/field')/str(a.seed)
    for path in (files[:1] if a.trial else files):execute(model,path,dest/path.stem,a.trial)
    model.close()
if __name__=='__main__':run()
