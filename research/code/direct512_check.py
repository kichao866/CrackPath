"""CPU edge cases and paired diagnostic, then optional bitwise CUDA replay of every archived direct window."""
import csv,hashlib,io
from direct512 import *
from common import ROOT
from predictions import Reader

def expect_error(error,method,*args):
    try:method(*args)
    except error:return True
    raise AssertionError(f'{method} must raise {error}')

def cpu():
    from deployment import stitch
    rng=np.random.default_rng(42)
    sizes=[(1,1),(17,913),(512,512),(513,447),(632,964),(1081,1293)]
    x=Direct(42,'cpu',4)
    for h,w in sizes:
        rgb=rng.integers(0,256,(h,w,3),np.uint8)
        score,tiles=x.score(rgb)
        assert score.dtype==np.uint8 and score.shape==(h,w)
        assert np.isfinite(score).all()
        assert [*dict.fromkeys(r[1] for r in tiles)]==starts(h)
        assert [*dict.fromkeys(r[2] for r in tiles)]==starts(w)
        assert all(0<dh<=512 and 0<dw<=512 and 0<=n<=dh*dw for _,y,x0,dh,dw,n in tiles)
        if min(h,w)>=512 and not (h%4 or w%4):
            locations=[(r[1]//4,r[2]//4) for r in tiles]
            all_maps=[]
            with torch.inference_mode():
                for i in range(0,len(tiles),x.batch):
                    batch=np.stack([rgb[y:y+512,x0:x0+512] for _,y,x0,*_ in tiles[i:i+x.batch]])
                    p=x.net(input_tensor(torch.as_tensor(batch)),features=True)[0]
                    all_maps.extend((p[:,0].sigmoid()*255).round().byte().numpy())
            assert np.array_equal(stitch(all_maps,locations,(h,w)),score)
    fixture_a=np.array([[False,True],[False,True]])
    fixture_b=np.array([[False,False],[True,True]])
    diff,meta=difference(fixture_a,fixture_b)
    assert diff.tolist()==[[0,85],[170,255]]
    assert meta['foreground_agreement']==1/3 and meta['disagreement_fraction']==.5
    assert difference(fixture_a&False,fixture_b&False)[1]['foreground_agreement'] is None
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as d:
        p=Path(d);src=p/'校验.png'
        png(src,rng.integers(0,256,(523,407,3),dtype='uint8'))
        doc=output(x,src,p/'mask')
        assert expect_error(FileExistsError,output,x,src,p/'mask')
        temp=dict(**doc,variant='fixture',grid='native',selector='fixture',budget_pct=0)
        write_json(p/'mask/summary.json',temp)
        test=output(x,src,p/'replay',p/'mask')
        assert test['comparison']['disagreement_fraction']==0
        assert expect_error(ValueError,reference,p/'mask','wrong photo',42,(523,407))
        assert expect_error(ValueError,reference,p/'mask',doc['input_hash'],3407,(523,407))
        assert expect_error(ValueError,reference,p/'mask',doc['input_hash'],42,(523,406))
        png(p/'mask/mask.png',np.full((1,1),17,dtype='uint8'))
        assert expect_error(ValueError,reference,p/'mask',doc['input_hash'],42,(523,407))
    return dict(shapes=sizes,matched_reference_stitch=2,repeated=True,negative_cases=5,levels=[0,85,170,255])

def replay(limit=0):
    records=read_json('results/audit/confirmation.json')
    assert len(records)==569
    out=[]
    for seed in SEEDS:
        engine=Direct(seed,'cuda',8)
        folder=Path('results/sensor_full')/str(seed)
        rows=records[:limit]+records[-limit:] if limit else records
        tt=time.monotonic();count=0
        with Reader(folder) as reader:
            for j,r in enumerate(rows):
                rgb,_=load_image(r['img'])
                assert hashlib.sha256(rgb.tobytes()).hexdigest()==r['rgb_sha256']
                score,tiles=engine.score(rgb)
                truth=reader.read(r['id'],'direct512')
                assert score.shape==truth.shape
                u=score>=engine.thr;gap=int(np.count_nonzero(u!=truth))
                assert not gap,(r['id'],seed,gap)
                out.append(dict(seed=seed,id=r['id'],ds=r['ds'],height=len(u),width=u.shape[1],threshold=engine.thr,tiles=len(tiles),
                                differing_pixels=gap,mask=hashlib.sha256(u.tobytes()).hexdigest()))
                count+=len(tiles)
                if not j or (j+1)%50==0:print(seed,j+1,len(rows),count,round(time.monotonic()-tt,1),flush=True)
        if not limit:assert count==8309
        del engine
    return out

def all_checks(smoke):
    info=cpu()
    print('CPU checks passed',info,flush=True)
    out=replay(2 if smoke else 0)
    doc=dict(cpu=info,seed_images=len(out),windows=sum(r['tiles'] for r in out),mismatches=sum(r['differing_pixels'] for r in out),batch=8)
    print(doc,flush=True)
    if smoke:return
    assert doc['seed_images']==1707 and doc['windows']==24927 and doc['mismatches']==0
    base=Path('results/audit')
    rows=base/'direct512_masks.csv'
    buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=out[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(out)
    data=buf.getvalue().encode('utf-8')
    if rows.exists():assert rows.read_bytes()==data
    else:rows.write_bytes(data)
    paths=['code/direct512.py','code/direct512_check.py','results/audit/confirmation.json',str(rows)]
    for s in SEEDS:
        paths.append(f'runs/segformer/{s}/best.pt')
        paths.extend(f'results/sensor_full/{s}/'+v for v in ['masks.zst','images.csv.gz','mask_index.csv.gz'])
    doc['files']={p:digest(p) for p in paths};doc=json.loads(json.dumps(doc))
    where=base/'direct512_check.json'
    if where.exists():assert read_json(where)==doc
    else:write_json(where,doc)
    print('Direct window replay verified',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpu',action='store_true');p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.cpu:print(cpu())
    else:all_checks(a.smoke)
