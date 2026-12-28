"""Evaluate one observed input against labels from the two photographs. No synthetic reduction of the coarse image."""
from common import *
from optical_lock import GEOM,INDEX,PLAN,RAW,STORE,TMP,seal,sha
from optical_images import image,truth,extract
from predictions import Writer
from raw import Output,evaluate_rows
from exchange import evaluate,deploy
from infer import Engine
from protocol import PROTOCOL
from exchange_test import preservation,components
import torch,gzip,csv,cv2,sys
LABELS=PLAN['labels']
NAMES=PLAN['methods']
SHIFT=[(0,0),(-4,0),(4,0),(0,-4),(0,4)]
cv2.setNumThreads(0)
@lru_cache(maxsize=2)
def frames(k,trial=False):
    if trial:
        im,mask=read_pair(select('val',DOMAINS)[int(k=='trial2')])
        return im,mask
    r=files()[k];x=image(r)
    assert hashlib.sha256(x).hexdigest()==r['rgb_sha256']
    return x,truth(r)
@lru_cache(None)
def files():return {r['id']:r for r in read_json(INDEX)}
def data(trial=False):
    if not trial:return read_json(GEOM)['images']
    return [dict(id='Trial_'+str(i),pair='t'+str(i%2),coarse='trial1',dense='trial2',group='A',x=x,y=140,
        to_dense=[[.5,0,50+x*.45],[0,.5,50]],tight=(i%2==0),measured_scale=2.,inner_max=.4 if i%2==0 else .7,
        inner_corr=.8) for i,x in enumerate([12,80,100,150,183,255,276,285,318])]
def row(tile,k):return dict(id=tile['id']+'_'+k,ds='LSU_'+k,group=tile['group'],split='external')
def obtain(tile,trial=False):
    a,y=frames(tile['coarse'],trial);b,z=frames(tile['dense'],trial)
    lr,other=extract(tile,a,b)
    coarse,dense=extract(tile,y,z)
    return lr,other,dict(coarser=coarse,denser=dense)
def overlap(pred,gt):
    a=int(cv2.countNonZero(pred));b=int(cv2.countNonZero(gt))
    tp=int(cv2.countNonZero(pred & gt))
    return tp,a-tp,b-tp
def offsets(uid,labels,masks):
    for k in LABELS:
        source=labels[k]
        other=labels['denser' if k=='coarser' else 'coarser']
        for dx,dy in SHIFT:
            gt=source[4-dy:508-dy,4-dx:508-dx]
            assert gt.shape==(504,504)
            for name,a in [*masks.items(),('other_label',other)]:
                yield (uid+'_'+k,name,dx,dy,*overlap(a[4:-4,4:-4],gt))
def run(seed,trial=False):
    assert seed in SEEDS and PROTOCOL==2
    mark='trial' if trial else seal()
    tests=data(trial)
    dest=(TMP/'trial' if trial else RAW)/str(seed)
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['seal']==mark
        return
    space(11);t0=time.perf_counter()
    torch_setup(seed,.16)
    engine=Engine(seed,8,device='cuda',workers=3)
    try:
        with Output(dest) as out:
            if out.masks is None:out.masks=Writer(dest,out.stack)
            writer=csv.writer(out.stack.enter_context(gzip.open(dest/'shifts.csv.gz.part','wt',newline='')),lineterminator='\n')
            writer.writerow(('id','method','dx','dy','tp','fp','fn'))
            for first in range(0,len(tests),engine.bs):
                batch=tests[first:first+engine.bs]
                lr,dense,labels=zip(*(obtain(r,trial) for r in batch))
                rgb=np.stack([up(x) for x in lr]);low=np.stack(lr)
                p,f=engine.segment(rgb)
                q,h=engine.segment(low,True)
                other,_=engine.segment(np.stack(dense))
                for i,(t,y) in enumerate(zip(batch,labels,strict=True)):
                    args=(engine.graph,engine.params,p[i],q[i],f[i],h[i],lr[i],engine.thr)
                    outputs,rec,_=evaluate(*args)
                    check,log=deploy(engine.graph,*args[2:])
                    assert np.array_equal(outputs['exchange'],check) and log['bits']==rec['bits_exchange']
                    assert preservation(components(outputs['bicubic']),components(check))
                    masks={name:outputs[name] if name!='denser_input' else np.uint8(other[i]>=engine.thr) for name in NAMES}
                    assert all(v.dtype==np.uint8 and v.shape==(512,512) and int(v.max())<=1 for v in masks.values())
                    tp,fp,fn=overlap(y['coarser'],y['denser'])
                    writer.writerows(offsets(t['id'],y,masks))
                    for key in LABELS:
                        entry=row(t,key)
                        meta=dict(id=entry['id'],pair=t['pair'],group=t['group'],source=t['id'],reference=key,
                            coarse=t['coarse'],dense=t['dense'],x=t['x'],y=t['y'],scale=t['measured_scale'],tight=int(t['tight']),
                            inner_max=t['inner_max'],min_corr=t['inner_corr'],both=tp,coarse_only=fp,dense_only=fn,
                            lr_sha256=hashlib.sha256(lr[i]).hexdigest(),dense_sha256=hashlib.sha256(dense[i]).hexdigest(),
                            reference_sha256=hashlib.sha256(y[key]).hexdigest(),**rec)
                        out.write(evaluate_rows(entry,rgb[i],y[key],masks,'bicubic',meta=meta))
                if first%80==0:print(seed,first,len(tests),round(time.perf_counter()-t0,2),flush=True)
            assert sum(engine.events)==len(tests)
            assert out.count==2*len(tests) and out.nrows==2*len(tests)*len(NAMES)
            out.finish(dict(seal=mark,seed=seed,trial=trial,methods=NAMES,labels=LABELS,windows=len(tests),
                seconds=time.perf_counter()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20,threshold=engine.thr))
    finally:engine.close()
    print('optical',seed,read_json(dest/'complete.json'),flush=True)
if __name__=='__main__':
    trial='--trial' in sys.argv
    for seed in ([int(sys.argv[1])] if sys.argv[1:] and sys.argv[1].isdecimal() else SEEDS):run(seed,trial)
