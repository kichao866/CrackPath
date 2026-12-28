"""Matched fine-tuning to isolate scale exposure. No validation or test scenes enter training mosaics."""
from common import *
from confirm_fetch import fingerprint
from confirm_data import MANIFEST
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import cv2,torch,datetime,sys,argparse
from restore import restore_rgb,restore_model
import train as trainer
cv2.setNumThreads(0)
ROOT_M=Path('runs/multiscale')
BANK=Path('cache/multiscale/train')
PROTOCOL=Path('code/multi_plan.json')
ORDER=[3407,42,2026]
ARMS=['native_bi','native_sr','multi_bi','multi_sr']
FITS=[arm for arm in ARMS if arm!='native_sr']
def now():return datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
def tag(a):return 'finetune' if a=='native_sr' else 'multiscale/'+a
def folder(a,s):return Path('runs')/tag(a)/str(s)
def schedule(rows):
    assert len(rows)==2431 and all(r['split']=='train' and r['ds'] in DOMAINS for r in rows)
    gen=np.random.default_rng(202612)
    scale=gen.permutation([1]*1215+[2]*608+[4]*608)
    ids=[]
    for j,sz in enumerate(scale):
        keys=[j];groups={rows[j]['group']}
        while len(keys)<sz*sz:
            k=int(gen.integers(0,len(rows)))
            if rows[k]['group'] in groups:continue
            keys.append(k);groups.add(rows[k]['group'])
        gen.shuffle(keys)
        ids.append(dict(anchor=rows[j]['id'],scale=int(sz),cells=[rows[r]['id'] for r in keys]))
    assert len(ids)==len(set(a['anchor'] for a in ids))
    return ids
def freeze():
    plan=read_json(PROTOCOL)
    assert plan['seeds']==ORDER and plan['arm_order']==FITS
    names=['multi_train.py','multi_plan.json','common.py','train.py','networks.py','restore.py','operations.py',
        'examples.py','crackpath.py','learn.py','policy.py','branch_data.py','support_rules.py']
    files=[Path('code')/n for n in names]+[MANIFEST,Path('runs/support/seal.json'),Path('runs/crackpath2/release.json'),Path('data/index/manifest.json')]
    cells=schedule(select('train'))
    mosaic=ROOT_M/'schedule.json'
    if mosaic.exists():assert read_json(mosaic)==cells
    else:write_json(mosaic,cells)
    files.append(mosaic)
    for s in ORDER:
        starter=folder('native_sr',s)
        cfg=read_json(starter/'config.json')
        assert cfg['seed']==s and cfg['scale']==1/3 and cfg['epochs']==6 and cfg['init']=='runs/segformer'
        files.extend([starter/'best.pt',starter/'config.json',Path('runs/segformer')/str(s)/'best.pt'])
    spec=dict(plan=plan,files={str(f):fingerprint(f) for f in files})
    f=ROOT_M/'plan.json'
    if f.exists():
        v=read_json(f);v.pop('locked_utc');assert v==spec
    else:
        assert not any(ROOT_M.glob('*/*/best.pt'))
        assert not any(Path('results/confirmatory').glob('*/complete.json'))
        write_json(f,dict(locked_utc=now(),**spec))
    return fingerprint(f)
def square(im,y,n):
    # Exactly one binary decision at the final pixel, including tails of thin cracks.
    assert im.shape==(512,512,3) and y.shape==(512,512) and n in (2,4)
    size=512//n
    a=cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA)
    count=y.reshape(size,n,size,n).sum(axis=(1,3),dtype=np.uint16)
    m=(count*4>=n*n).astype(np.uint8)
    return a,m
def make(cell):
    n=cell['scale'];s=512//n
    x=np.empty((512,512,3),np.uint8);y=np.empty((512,512),np.uint8)
    for i,key in enumerate(cell['cells']):
        u,v=divmod(i,n);where=np.s_[u*s:(u+1)*s,v*s:(v+1)*s]
        x[where],y[where]=TILES[n][key]
    lr=degrade(x,'multi_'+cell['anchor'])
    return lr,y
def receipt(c,x,y,sr):
    return dict(anchor=c['anchor'],scale=c['scale'],fg=int(y.sum()),lr=hashlib.sha256(x).hexdigest(),
            mask=hashlib.sha256(y).hexdigest(),restored=hashlib.sha256(sr).hexdigest())
def save_one(c,x,y,sr):
    dest=BANK/(c['anchor']+'.npz')
    tmp=dest.with_suffix('.part.npz')
    np.savez(tmp,lr=x,mask=np.packbits(y,axis=1),sr=sr)
    tmp.replace(dest)
    return receipt(c,x,y,sr)
def bank(trial=False):
    if not trial:freeze()
    torch_setup(42,.09)
    rows=select('train');schedule0=schedule(rows)
    altered=[r for r in schedule0 if r['scale']>1]
    if trial:altered=[next(c for c in altered if c['scale']==q) for q in (2,4)]
    if not trial and (ROOT_M/'exposures.json').exists() and all((BANK/(r['anchor']+'.npz')).is_file() for r in altered):return
    names={k for c in altered for k in c['cells']}
    assert names.issubset({r['id'] for r in rows})
    global TILES
    t=time.monotonic()
    BANK.mkdir(exist_ok=True,parents=True)
    def first(r):
        img,y=read_pair(r)
        return r['id'],{n:square(img,y,n) for n in [2,4]}
    with ThreadPoolExecutor(4) as loader:
        raw=list(loader.map(first,[r for r in rows if r['id'] in names]))
    TILES={n:{k:v[n] for k,v in raw} for n in (2,4)}
    model=restore_model('real')
    results=[]
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(altered),128):
            batch=altered[start:start+128]
            it=pool.map(make,batch)
            space(12)
            for j in range(0,len(batch),4):
                group=batch[j:j+4]
                xy=[next(it) for _ in group]
                low=torch.as_tensor(np.stack([x for x,y in xy]),device='cuda')
                pred=restore_rgb(model,'real',low).cpu().numpy()
                for c,(x,y),sr in zip(group,xy,pred):
                    assert sr.shape==(512,512,3)
                    if trial:print('bank trial',c['scale'],int(y.sum()),float(x.mean()),float(sr.mean()))
                    else:results.append(pool.submit(save_one,c,x,y,sr))
            print('created',start+len(batch),len(altered),time.monotonic()-t,flush=True)
    if not trial:
        books=[r.result() for r in results]
        assert len(books)==1216 and all(v['fg']>=0 for v in books)
        p=ROOT_M/'exposures.json'
        if p.exists():assert read_json(p)==books
        else:write_json(p,books)
    del TILES
def mixed(rows,kind):
    if rows[0]['split']=='val':
        assert all(r['split']=='val' for r in rows)
        return train_views(rows,kind)
    assert [r['id'] for r in rows]==[r['anchor'] for r in read_json(ROOT_M/'schedule.json')]
    records={r['anchor']:r for r in read_json(ROOT_M/'exposures.json')}
    def get(r):
        uid=r['id']
        assert r['split']=='train'
        if uid in records:
            with np.load(BANK/(uid+'.npz')) as pack:
                x=pack['lr'];y=np.unpackbits(pack['mask'],axis=1);sr=pack['sr']
            assert receipt(records[uid],x,y,sr)==records[uid]
            return (sr if kind=='real' else x),y
        x,y=read_pair(r)
        if kind=='real':x=cv2.cvtColor(cv2.imread('cache/sr/real/'+uid+'.png'),cv2.COLOR_BGR2RGB)
        else:x=degrade(x,uid)
        return x,y
    assert kind in ['real','bicubic']
    with ThreadPoolExecutor(5) as pool:return list(pool.map(get,rows))
def fit(s,arm):
    assert s in ORDER and arm in FITS
    key=freeze()
    if (folder(arm,s)/'done.json').exists():
        assert read_json(folder(arm,s)/'receipt.json')['plan']==key
        return
    cfg=argparse.Namespace(model='segformer',seed=s,epochs=6,view='real' if arm.endswith('_sr') else 'bicubic',
                      init='runs/segformer',scale=1/3,tag=tag(arm),smoke=False)
    if arm.startswith('multi_'):trainer.train_views=mixed
    else:trainer.train_views=train_views
    stamp=folder(arm,s)/'receipt.json'
    write_json(stamp,dict(plan=key,arm=arm,views=fingerprint(ROOT_M/'exposures.json') if arm.startswith('multi_') else 'native',seed=s))
    trainer.run(cfg)
    assert (folder(arm,s)/'done.json').is_file()
    h=read_json(folder(arm,s)/'config.json')
    v=read_json(folder('native_sr',s)/'config.json')
    for k in ['data_id','epochs','input','seed','batch_size','accumulation','scale','precision','init','optimizer','weight_decay','schedule']:
        assert h[k]==v[k]
    epochs=[json.loads(line) for line in (folder(arm,s)/'epochs.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in epochs]==list(range(1,7))
    print('completed',arm,s,flush=True)
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='freeze':print(freeze())
        elif cmd=='bank':bank()
        elif cmd=='trial':bank(True)
        else:
            s,a=cmd.split('/');fit(int(s),a)
