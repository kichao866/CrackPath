"""Verify the split, training identity and predictive pipeline without requiring any photos or GPUs."""
from common import *
import sys
from collections import Counter
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def identity():
    a=select('train',DOMAINS)+select('val',DOMAINS)
    return hashlib.sha256(json.dumps([(r['id'],r['rgb_sha256'],r['binary_sha256']) for r in a]).encode()).hexdigest()
def sources():
    lock=read_json('code/split_lock.json')
    plan=read_json('code/analysis_plan.json')
    assert tuple(plan['splits']['id_test'])==DOMAINS
    assert tuple(plan['splits']['external_test'])==PRIMARY_EXTERNAL
    rows=select()
    assert len(rows)==len(set(x['id'] for x in rows))==len(set(x['rgb_sha256'] for x in rows))
    assert len(set((x['group'],x['split']) for x in rows))==len(set(x['group'] for x in rows))
    assert dict(Counter(x['split'] for x in rows))==lock['splits']
    assert all(v['ds'] in DOMAINS for v in select(['train','val','test']))
    assert all(v['ds']=='CFD' for v in select('dev'))
    assert all(v['ds'] in EXTERNAL for v in select('external'))
    assert len(select('test'))+len(select('external',PRIMARY_EXTERNAL))==4502
    assert set(v['original_split'] for v in select('external','UAV-CrackX'))=={'train'}
    assert len(read_json('data/index/uav_unlabeled.json'))==300
    for f,(_,h) in read_json('code/sources.json')['weights'].items():assert sha(f)==h,f
    for name,(_,commit) in read_json('code/sources.json')['repos'].items():
        assert (Path('vendor')/name/'REVISION.txt').read_text().strip()==commit
    print('inputs',len(rows),lock['splits'],identity(),flush=True)
def epochs(model,seed,identity_hash):
    path=Path(f'runs/{model}/{seed}')
    cfg=read_json(path/'config.json')
    done=read_json(path/'done.json')
    n=6 if model=='finetune' else 16
    assert cfg['seed']==seed and cfg['epochs']==n and cfg['input']==512 and not cfg['smoke']
    assert cfg['ntrain']==2431 and cfg['nval']==408 and cfg['data_id']==identity_hash
    assert cfg['optimizer']=='AdamW' and cfg['batch_size']==cfg['accumulation']==4
    assert cfg['encoder_lr']==6.e-5 and cfg['decoder_lr']==6.e-4
    assert cfg['view']==dict(finetune='real',upper_hr='hr').get(model,'bicubic')
    assert cfg['model']==('segformer' if model in ['finetune','upper_hr'] else model)
    raw=[json.loads(t) for t in (path/'epochs.jsonl').read_text().splitlines()]
    assert [x['epoch'] for x in raw]==list(range(1,n+1))
    best=max(raw,key=lambda t:t['val_iou'])
    assert best['epoch']==done['best_epoch'] and best['val_iou']==done['best']
    assert np.isfinite([v['train_loss'] for v in raw]).all()
    assert (path/'best.pt').stat().st_size>0
    return dict(model=model,seed=seed,epochs=n,best_epoch=best['epoch'],val_iou=best['val_iou'],cut=best['thr'],elapsed=sum(t['seconds'] for t in raw),
        max_peak_MB=max(t['peakMB'] for t in raw),sha256=sha(path/'best.pt'))
def preflight():
    sources()
    d=identity()
    for s in SEEDS:
        m=epochs('segformer',s,d)
        assert m['sha256']==read_json(f'runs/direct_lr/{s}/calibration.json')['checkpoint']
        assert m['sha256']==read_json(f'runs/graph_data/{s}/paired_meta.json')['checkpoint']
        assert (Path(f'runs/fusion/{s}/best.pt')).is_file()
        assert (Path(f'runs/gap_filter/{s}/trees.npz')).is_file()
        for v in ['crackpath','crackpath2']:
            root=Path(f'runs/{v}/{s}/full')
            assert read_json(root/'done.json')['ok']
            for k in ['joint','graph','direct','budget']:assert (root/(k+'.pt')).stat().st_size>0
        print(m['model'],s,'checked',m['val_iou'],flush=True)
def released():
    preflight()
    record=read_json('runs/crackpath2/release.json')
    assert record==read_json('logs/release.json') and record['protocol']==2
    assert record['seeds']==list(SEEDS)
    assert record['source_test']==1454 and record['external_test']==3048
    for f,digest in record['hashes'].items():assert sha(f)==digest,f
    for name in ['gate','search']:
        assert read_json(f'runs/crackpath2/{name}.json')==record[name]
    assert record['replay']==read_json('runs/crackpath2/replay_choice.json')
    assert record['link_extension']['params']==read_json('runs/extension/decision.json')['params']
    print('freeze',record['date_utc'],len(record['hashes']),'hashes checked')
    return record
def final():
    release=released()
    path=Path('results/audit/training.json')
    train_hash=identity()
    allruns=[epochs(m,s,train_hash) for m in release['segmentation'] for s in SEEDS]
    for s in SEEDS:
        base=Path('runs/crackpath2')/str(s)
        for k in ['full','plain','no_graph','matched','no_state','no_I']:
            root=base/k
            cfg=read_json(root/'config.json')
            assert (cfg['protocol'],cfg['variant'],cfg['parameters'])==(2,k,260972)
            assert read_json(root/'done.json')['ok']
            types=Counter(json.loads(line)['stage'] for line in (root/'epochs.jsonl').read_text().splitlines())
            assert types==dict(graph=18,budget=12,joint=6,**({'direct':12} if k=='full' else {}))
            if k=='full' or release['replay']['adopt'] and k in ('no_graph','no_state','plain'):
                assert (root/'replay/budget.pt').exists()
        assert (Path('runs/extension')/str(s)/'net/graph.pt').exists()
    assert len(allruns)==33
    if not path.exists():write_json(path,allruns)
    else:assert read_json(path)==allruns
    print('verified',len(allruns),'models and',sum(t['epochs'] for t in allruns),'segmentation epochs')
if __name__=='__main__':
    if '--inputs' in sys.argv:sources()
    elif '--preflight' in sys.argv:preflight()
    elif '--final' in sys.argv:final()
    else:released()
