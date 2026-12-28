"""End-to-end checks for the optional CPU/GPU photo entry point. Inference is always label-free."""
from infer import Engine,process,ticks,VARIANTS,BRANCHES,GUARDS,REGIONAL
from common import *
from deployment import Pipeline,stitch,tiles
from predictions import Reader
from budgets import main_folder
from field import FieldMerge
from multi_graph import data_folder
import cv2,torch,sys,csv,tempfile
def check_files(tmp,meta):
    def read(k):return cv2.imread(str(tmp/(k+'.png')),cv2.IMREAD_UNCHANGED)
    p,q,b,m=map(read,('base_score','score','base_mask','mask'))
    t=meta['threshold']
    assert all(list(v.shape)==meta['shape'] for v in [p,q,b,m])
    assert np.array_equal((p>=t)*255,b) and np.array_equal((q>=t)*255,m)
    assert np.array_equal((m>b)*255+(m<b)*127,read('edits'))
    with open(tmp/'tiles.csv') as f:v=list(csv.DictReader(f))
    assert len(v)==meta['tiles'] and sum(int(r['selected']) for r in v)==meta['observed_sr_images']==meta['restored_tiles']
    assert meta['restored_tiles']==ticks(meta['tiles'],meta['budget_pct'])
    assert all(int(r['selected']) or (r['predicted_before']==r['predicted_after'] and int(r['bits'])==0) for r in v)
    return p,q
def sanity(device,extra=False,seed=42):
    if device=='cuda':torch_setup(seed,.19)
    rgb,_=read_pair(select('val','CRACK500')[23])
    images=[(cv2.resize(rgb,(329,223),interpolation=cv2.INTER_AREA),grid,50,0) for grid in ['native','x4']]
    images+=[(rgb[:67,:91],'native',0,3),(rgb[:235,:243],'native',100,3),(rgb[:297,:439],'simulate',37,3),
            (rgb[:134,:409],'native',37,3),(rgb[:1,:1],'x4',0,2)]
    if device=='cpu':images=images[:1]+images[2:4]+images[-1:]
    results=[]
    for variant in (GUARDS if extra=='guard' else BRANCHES if extra=='branch' else VARIANTS[2:6] if extra else VARIANTS[:2]):
        pipe=Engine(seed,4,variant,device)
        core=Pipeline(seed,bs=4) if variant=='primary' and device=='cuda' else None
        trials=images[:2] if extra else images
        for i,(img,mode,pct,span) in enumerate(trials):
            with tempfile.TemporaryDirectory(dir='tmp',prefix='infercheck_') as t:
                out=Path(t)
                selector='adjusted' if variant=='expanded' and i%2 else 'budget'
                obj=process(pipe,img,mode,pct,selector,span,out)
                b,p=check_files(out,obj)
                if core and span==0:
                    x,loc=tiles(img)
                    m,stats,base,idx,bits=core.infer(x,pct/100,return_base=True)
                    assert len(idx)==obj['restored_tiles']
                    if mode=='x4':
                        before=stitch(base,loc,(4*len(img),4*img.shape[1]))
                        after=stitch(m,loc,(4*len(img),4*img.shape[1]))
                    else:
                        merge=FieldMerge(*img.shape[:2])
                        for j,(y0,x0) in enumerate(loc):merge.add(y0,x0,base[j],m[j])
                        before,after=merge.finish()
                    assert np.array_equal(before,b) and np.array_equal(after,p)
                    obj['independent_reference']='exact confidence equality to Pipeline'
                obj['confidence_sha256']=hashlib.sha256(p).hexdigest()
                results.append(obj)
                print(device,variant,mode,pct,obj['restored_tiles'],obj['tiles'],flush=True)
        pipe.close()
        if core:core.close()
        del core,pipe
    return results
def replay(source,method,variant,seed,device='cuda',pair=None):
    torch_setup(seed,.18)
    pipe=Engine(seed,8,variant,device)
    records=select(['test','external'])[:16]
    if variant in REGIONAL:
        import pandas as pd
        d=pd.read_csv(source/'decisions.csv.gz')
        d=d[d.split.isin(['test','external'])]
        sig='bits_'+method
        changed=d[(d[sig]!=d.bits_crackpath)&~d.id.isin([r['id'] for r in records])]
        extra=changed.sort_values('id').id.tolist()[:16]
        keep={r['id']:r for r in select(['test','external'])}
        assert len(extra)==16,(variant,seed,len(extra))
        records.extend(keep[j] for j in extra)
    if variant in GUARDS:
        import pandas as pd
        stats=pd.read_csv(source/'relative.csv.gz')
        wide=stats.pivot(index='id',columns='method',values='added')
        free='expanded_no_graph' if variant.endswith('_base') else 'expanded'
        diff=wide[free]-wide[variant]
        assert (diff>=0).all()
        active=diff[diff>0].sort_index().head(16)
        keep={r['id']:r for r in select(['test','external'])}
        assert len(active)==16
        records.extend(keep[v] for v in active.index)
    lr=np.stack([degrade(read_pair(r)[0],r['id']) for r in records])
    before,after,plans,stats=pipe.cohort(lr,len(records),'budget',0)
    assert stats['observed_sr_images']==len(records)
    diffs=[];base=[]
    with Reader(source) as rdr:
        for i,r in enumerate(records):
            a=rdr.read(r['id'],'bicubic');b=rdr.read(r['id'],method)
            base.append(int(np.sum(a!=(before[i]>=pipe.thr))))
            diffs.append(int(np.sum(b!=(after[i]>=pipe.thr))))
    pipe.close()
    print('replay',variant,seed,len(diffs),sum(base),sum(diffs),flush=True)
    assert sum(base)==sum(diffs)==0
    return dict(variant=variant,method=method,seed=seed,images=len(diffs),bs=8,restored=len(records),
        indices=[r['id'] for r in records],base_pixels_changed=base,final_pixels_changed=diffs)
def main():
    for k in sys.argv[1:]:
        if k=='matched':
            obj=sanity('cuda',True);name='matched'
        elif k in ('cuda','cpu'):
            obj=sanity(k);name=k
        elif k=='replay':
            obj=[];name=k
            for s in SEEDS:
                obj.append(replay(main_folder(s),'crackpath','primary',s))
                obj.append(replay(Path('results/support')/str(s),'expanded','expanded',s))
        elif k=='branch':
            obj=sanity('cuda','branch');name=k
            for s in SEEDS:
                for v in BRANCHES:
                    obj.append(replay(Path('results/branch_evaluation')/str(s),v,v,s))
        elif k=='guard_cpu':
            obj=sanity('cpu','guard');name=k
        elif k=='guard':
            obj=sanity('cuda','guard');name=k
            for s in SEEDS:
                for v in GUARDS:
                    obj.append(replay(Path('results/guard_test')/str(s),v,v,s))
        elif k=='regional':
            obj=[];name=k
            for s in SEEDS:
                for v in REGIONAL:obj.append(replay(main_folder(s),v,v,s))
        elif k=='union':
            obj=[];name=k
            for s in SEEDS:
                obj.append(replay(main_folder(s),'union','primary_union',s))
                for ex in ['native','multi']:
                    obj.append(replay(Path('results/multiscale_test')/ex/str(s),'union',ex+'_union',s))
                obj.append(replay(Path('results/multiscale_test/multi')/str(s),'expanded_no_graph','multi_rule',s))
        elif k=='complement':
            from complement_pairs import selected
            obj=[];name=k
            for s in SEEDS:
                src=Path('results/complement_test')/str(s)
                obj.append(replay(src,'adapted','complement',s))
                obj.append(replay(src,selected()+'_union','complement_union',s))
        elif k=='multiscale':
            obj=[];name=k
            for s in SEEDS:
                for e in ['native','multi']:
                    for v,m in [('pair','adapted'),('expanded','expanded')]:
                        obj.append(replay(Path('results/multiscale_test')/e/str(s),m,e+'_'+v,s))
        else:raise ValueError(k)
        write_json('results/audit/infer_'+name+'.json',obj)
if __name__=='__main__':main()
