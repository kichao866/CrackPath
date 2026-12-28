"""Validate CUDA masks and pre-only priorities. Also exercise actual tile skipping on new shapes."""
from cross_infer import Cross,VARIANTS,process,digest_file
from cross_lock import ARMS,DIR,seal,target,SEEDS,sha
from journal_verify import rows as read_rows
from common import *
from infer import ticks
from predictions import Reader
import cv2,csv,tempfile,gc,sys,torch
def new_photo(seed=42,arm='held',name='isolated_graph',device='cpu'):
    engine=Cross(seed,arm,name,device,4,2,trial='--smoke' in sys.argv)
    audit=[]
    try:
        frame=np.random.default_rng(139384).integers(256,size=(247,185,3),dtype=np.uint8)
        for shape,grid,quota,cohort in [((247,185),'native',50,3),((59,71),'x4',0,0),((247,185),'simulate',100,0)]:
            x=np.ascontiguousarray(frame[:shape[0],:shape[1]])
            expected=np.array(shape)*(4 if grid=='x4' else 1)
            with tempfile.TemporaryDirectory(dir='tmp',prefix='cross_test_') as d:
                dest=Path(d)/'output'
                engine.actions.clear()
                info=process(engine,x,grid,quota,'budget',cohort,dest)
                engine.export(dest)
                with (dest/'tiles.csv').open() as f:tiles=list(csv.DictReader(f))
                with (dest/'actions.csv').open() as f:actions=list(csv.DictReader(f))
                seen=info['observed_sr_images']
                assert seen==len(actions)==info['restored_tiles']==ticks(len(tiles),quota)==sum(int(z['selected']) for z in tiles)
                assert len(set((z['cohort'],z['tile_in_cohort']) for z in actions))==seen
                m={k:cv2.imread(str(dest/(k+'.png')),0) for k in ['mask','score','base_mask','base_score','edits']}
                for y in m.values():assert y.shape==tuple(expected)
                for z in ['','base_']:
                    assert np.array_equal(m[z+'mask'],np.uint8(m[z+'score']>=engine.thr)*255)
                if not seen:assert np.array_equal(m['base_score'],m['score']) and not m['edits'].any()
                assert np.array_equal(m['edits']>0,m['mask']!=m['base_mask'])
                audit.append(dict(seed=seed,arm=arm,name=name,device=device,grid=grid,budget=quota,
                    output=expected.tolist(),tiles=len(tiles),restored=seen,calls=info['observed_sr_calls']))
    finally:engine.close()
    return audit

@torch.inference_mode()
def matches(seed,arm,device='cuda'):
    # Input in manifest order, microbatches of eight for both branches.
    rows=select('val')[:8]
    lr=np.stack([degrade(read_pair(r)[0],r['id']) for r in rows])
    record=[]
    db=target(seed,False)
    info={r['id']:r for r in read_rows(str(db/'decisions.csv.gz'))}
    with Reader(db) as reader:
        def packed(name):
            return np.stack([reader.read(r['id'],name) for r in rows])
        ctrl=packed('bicubic')
        for name in VARIANTS:
            engine=Cross(seed,arm,name,device,8,3)
            try:
                pre,pred,chosen,t=engine.cohort(lr,len(rows),'budget',0)
                assert len(chosen)==len(engine.actions)==t['observed_sr_images']==len(rows)
                assert t['observed_sr_calls']==1
                ref=packed(arm+'_'+name)
                p,h=engine.segment(engine.preprocess(lr))
                order,value=engine.select(lr,p,h,4,'budget')
                ranks=np.array([float(info[r['id']]['rank_'+arm+'_'+engine.mode]) for r in rows])
                np.testing.assert_allclose(value,ranks,rtol=0,atol=1e-9)
                assert np.array_equal(order,(-ranks).argsort(kind='stable')[:4])
                x=pre>=engine.thr
                y=pred>=engine.thr
                mismatch=[int(np.count_nonzero(x!=ctrl)),int(np.count_nonzero(y!=ref))]
                assert not any(mismatch),(seed,arm,name,mismatch)
                record.append(dict(seed=seed,arm=arm,name=name,mismatch=mismatch,
                    images=len(rows),restored=t['observed_sr_images'],hash=hashlib.sha256(y.tobytes()).hexdigest()))
            finally:engine.close()
            del engine;gc.collect()
    return record
def run():
    Path('tmp').mkdir(exist_ok=True)
    if '--smoke' in sys.argv:
        print(new_photo())
        return
    marker=seal()
    results=[];photos=[]
    for seed in SEEDS:
        torch_setup(seed,.2)
        for arm in ARMS:
            series=matches(seed,arm)
            print('passed',seed,arm,len(series),flush=True)
            results+=series
    assert len(results)==9*len(VARIANTS)==36
    for device in ('cpu','cuda'):
        for arm,name in [('seen','context_independent'),('held','isolated_graph'),('full','context_graph')]:
            photos+=new_photo(42,arm,name,device)
    assert len(photos)==18
    proof=dict(source='First 8 validation examples, full quota, same CUDA batch sizes as the offline runs',
        uids=[r['id'] for r in select('val')[:8]],seal=marker,images=sum(v['images'] for v in results),
        ranks=sum(v['images'] for v in results),equal=results,shapes=photos,files={f:sha(f) for f in ['code/cross_infer.py','code/cross_eval.py','code/infer.py','code/deployment.py','code/cross_check.py']})
    if '--write' in sys.argv:write_json(DIR/'deploy.json',proof)
    print('cross deployment passed',proof['images'],len(photos))
if __name__=='__main__':run()
