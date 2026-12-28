"""Check the release matrix from ordinary files. No images, CUDA, packages or network required.
python code/completeness.py --verify     # read-only check on the unpacked release
python code/completeness.py --preview    # partial development snapshot, never writes a pass
After finishing all runs the producer invokes this without flags to save the reconciled totals.
"""
import argparse,csv,gzip,hashlib,json,math
from functools import lru_cache
from pathlib import Path
from collections import Counter,defaultdict
if not __debug__:raise RuntimeError('Please enable Python assertions (no -O).')
ROOT=Path(__file__).resolve().parents[1]
SEEDS=(42,3407,2026)
MAIN='segformer_x4_plain_real'
SEGS=['segformer','unet','unetpp','fpn','deeplab','cldice','scnp','geo','facs','upper_hr','finetune']
SCENES={'DeepCrack':237,'CRACK500':1124,'S2DS':93,'SZCrack':1407,'SegCODEBRIM':441,'UAV-CrackX':1200,'ID':1454,'OOD':3048,'ALL':4502,'PaveCrack1300':1299}
NEW={'Masonry':100,'YTU-CrackIS':469}
ADDITIONAL={'val':408,'dev':118}
QUAL=[0,25,50,75,100]
STATS='results/stats/'
def read(file):
    return json.loads((ROOT/file).read_text(encoding='utf-8'))
def table(file):
    p=ROOT/file
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig',newline='') as h:yield from csv.DictReader(h)
@lru_cache(maxsize=None)
def sha(file):
    path=(ROOT/file).resolve()
    assert path.is_relative_to(ROOT) and path.is_file(),file
    with path.open('rb') as f:
        result=hashlib.sha256()
        while k:=f.read(8<<20):result.update(k)
    return result.hexdigest()
def exist(path):
    file=ROOT/path
    assert file.is_file() and file.stat().st_size>0,path
def same(path,digest):
    assert sha(path)==digest,(path,digest,sha(path))
def data():
    a=read('data/index/manifest.json')
    assert len({v['id'] for v in a})==len(a)==8758
    assert len(read('data/index/exclusions.json'))==415
    assert Counter(r['split'] for r in a)=={'train':2431,'val':408,'dev':118,'test':1454,'external':4347}
    groups={}
    for r in a:
        assert groups.setdefault(r['group'],r['split'])==r['split'],r['id']
    test=[z for z in a if z['split'] in ('test','external')]
    assert Counter(z['ds'] for z in test)=={k:v for k,v in SCENES.items() if k not in ['ID','OOD','ALL']}
    assert len({z['group'] for z in test if z['ds']!='PaveCrack1300'})==1536
    unknown=read('data/index/uav_unlabeled.json')
    assert len(unknown)==300 and not any('mask' in r for r in unknown)
    d=read('results/audit/confirmation.json')
    assert len(d)==len({r['id'] for r in d})==569
    assert Counter(v['ds'] for v in d)==NEW
    assert len({r['group'] for r in d})==69
    assert not {v['id'] for v in d}&{v['id'] for v in a}
    v=read('logs/verify.json')
    assert v['conditions']==8758*3*7 and v['result']=='passed'
    for f in read('results/audit/reindex_test.json').values():assert f['ordered_equal']
    return dict(labelled_original=9173,excluded=415,retained=len(a),core_test=4502,core_groups=1536,
        supplemental=1299,confirmation=len(d),extra_groups=69,uav_unlabelled=300,synthetic_views=v['conditions'])
def frozen(partial):
    base='runs/crackpath2/release.json'
    pub=read(base)
    assert pub==read('logs/release.json')
    assert pub['protocol']==2 and len(pub['hashes'])==68
    assert list(SEEDS)==pub['seeds'] and set(pub['segmentation'])==set(SEGS)
    assert len(pub['transfers'])==len(set(pub['transfers']))==14
    records={}
    def check(label,d,prefix=''):
        for k,v in d.items():same(prefix+k,v)
        records[label]=len(d)
    check('primary',pub['hashes'])
    check('additional_risk',{'code/sensitivity_risk.py':read('runs/crackpath2/risk_plan.json')['file_sha256']})
    for key in ('context','observed'):
        v=read(f'runs/{key}/plan.json');check(key,v['code'],'code/')
        if key=='observed':same('data/index/manifest.json',v['index']);same(base,v['base'])
    v=read('runs/branchstudy/plan.json')
    check('branch_plan',v['files'],'code/')
    same('code/branch_plan.json',v['source']);same('data/index/manifest.json',v['index']);same(base,v['base_release'])
    for key in ['branchstudy','support']:
        check(key,read('runs/'+key+'/seal.json')['files'])
    w=read('runs/support/sensitivity.json')
    for field,key in [('images','results/audit/confirmation.json'),('source','code/confirm_sensitivity.py'),('prerequisite','runs/support/seal.json')]:
        same(key,w[field])
    v=read('runs/guard/seal.json')
    same('runs/guard/protocol.json',v['protocol'])
    check('guard',v['files']);check('guard_protocol',read('runs/guard/protocol.json')['source'])
    assert read('results/audit/guard_check.json')['outputs']==85132
    check('multi_plan',read('runs/multiscale/plan.json')['files'])
    g=read('runs/multiscale/graph_plan.json')
    check('multi_graph',g['code'],'code/')
    same('runs/multiscale/plan.json',g['plan'])
    for s,key in g['costs'].items():same('cache/pairs/segformer_'+s+'_x4_plain_real/cost_ms.json',key)
    if not partial or (ROOT/'runs/observed/seal.json').exists():
        v=read('runs/observed/seal.json')
        assert len(v['weights'])==12
        check('observed_weights',v['weights'])
        same('runs/observed/plan.json',v['plan']);same('code/anchor_eval.py',v['evaluation']);same('code/anchor_stats.py',v['stats'])
    if not partial or (ROOT/'runs/multiscale/seal.json').exists():
        v=read('runs/multiscale/seal.json')
        same('runs/multiscale/graph_plan.json',v['graph_plan'])
        check('multi_final',v['code'])
    if not partial or (ROOT/'results/audit/sensor_plan.json').is_file():
        s=read('results/audit/sensor_plan.json')
        assert s['datasets']==NEW and s['micro_batch']==8 and s['images']==sum(NEW.values())
        check('sensor',s['hashes'])
    cp='runs/complement/'
    for lab,file,field in [('complement_plan','plan','hashes'),('complement_fit','fit_lock','files'),('complement_choice','choice','hashes'),('complement_seal','seal','files')]:
        f=cp+file+'.json'
        if partial and not (ROOT/f).is_file():continue
        data=read(f)
        check(lab,data[field])
        if file=='fit_lock':same(cp+'plan.json',data['plan'])
        if file=='choice':
            same(cp+'fit_lock.json',data['fit_lock'])
            assert data['choice']==max(['appearance','gaps','both'],key=data['scores'].get)
            assert data['improved']==(data['scores'][data['choice']]>0)
        if file=='seal':same(cp+'choice.json',data['choice'])
    if not partial or (ROOT/'results/audit/grid_plan.json').exists():
        grid=read('results/audit/grid_plan.json')
        check('factor_grid',grid['hashes'])
        assert len(grid['extension'])==12 and len(grid['reference'])==9
        assert set(grid['extension']).isdisjoint(grid['reference'])
    for label in ['dam_plan','dam_seal']:
        fn='results/audit/'+label+'.json'
        if not partial or (ROOT/fn).is_file():
            g=read(fn)
            check(label,g['hashes'])
            if label=='dam_plan':assert g['design']==read('code/dam_plan.json')
            else:
                assert g['family']==read('code/dam_plan.json')['families'] and set(g['seeds'])==set(SEEDS)
                assert g['images']==len(read('results/audit/dam_manifest.json'))
    return records
def training(partial):
    tally=Counter()
    index=set()
    for s in SEEDS:
        for name in SEGS:
            p=Path('runs')/name/str(s)
            if partial and not (ROOT/p/'done.json').exists():continue
            ready=read(p/'done.json');c=read(p/'config.json')
            assert not c['smoke'] and c['seed']==s and c['input']==512 and c['batch_size']==4 and c['accumulation']==4
            assert c['optimizer']=='AdamW' and c['precision']=='AMP-bfloat16'
            assert c['encoder_lr']==6e-5 and c['decoder_lr']==6e-4
            n=6 if name=='finetune' else 16
            assert ready['epochs']==n and ready['n_train']==2431 and ready['n_val']==408
            with (ROOT/p/'epochs.jsonl').open(encoding='utf-8') as f:epochs=[json.loads(line) for line in f]
            assert [x['epoch'] for x in epochs]==list(range(1,n+1))
            assert all(math.isfinite(x['val_iou']) and math.isfinite(x['train_loss']) for x in epochs)
            assert 1<=ready['best_epoch']<=n and abs(ready['best']-max(x['val_iou'] for x in epochs))<1e-6
            index.add(c['data_id'])
            exist(p/'best.pt')
            tally['segmentation_models']+=1;tally['segmentation_epochs']+=n
        for v in ['full','no_state','no_I','matched','no_graph','plain']:
            p=Path('runs/crackpath2')/str(s)/v
            assert read(p/'done.json')['ok']
            c=read(p/'config.json')
            assert c['protocol']==2 and c['parameters']==260972 and c['variant']==v
            counts=Counter(json.loads(t)['stage'] for t in (ROOT/p/'epochs.jsonl').read_text().splitlines())
            assert counts==dict(graph=18,budget=12,joint=6,**({'direct':12} if v=='full' else {}))
            for tag in counts:exist(p/(tag+'.pt'))
            tally['graph_models']+=1
        for v in ('shared_standard','shared_guard','specialized_standard','specialized_guard'):
            p=Path('runs/branchstudy')/str(s)/v
            same(str(p/'joint.pt'),read(p/'done.json')['joint']);tally['branch_arms']+=1
        for v in ('plain_score','local_score','plain_counts','local_counts'):
            p=Path('runs/observed')/str(s)/v
            if partial and not (ROOT/p/'completed.json').exists():continue
            d=read(p/'completed.json')
            assert d['epoch']==18 and d['parameters']==300527
            same(str(p/'final.pt'),d['sha'])
            tally['observed_arms']+=1
        for v in ('native_bi','multi_bi','multi_sr'):
            p=Path('runs/multiscale')/v/str(s)
            if partial and not (ROOT/p/'done.json').exists():continue
            assert read(p/'done.json')['epochs']==6
            exist(p/'best.pt');tally['additional_segmentation_models']+=1
        for v in ('native','multi'):
            p=Path('runs/multiscale/graphs')/v/str(s)
            if partial and not (ROOT/p/'done.json').exists():continue
            d=read(p/'done.json')
            assert set(d['weights'])=={'graph','budget','joint','direct'}
            for k,v in d['weights'].items():same(str(p/(k+'.pt')),v)
            tally['additional_graph_models']+=1
        for v in ['appearance','gaps','both']:
            p=Path('runs/complement')/v/str(s)
            if partial and not (ROOT/p/'done.json').exists():continue
            cfg=read(p/'config.json');meta=read(p/'input.json')
            assert cfg['seed']==s and cfg['epochs']==6 and cfg['data_id'] in index and cfg['view']=='real'
            same('runs/complement/plan.json',meta['seal'])
            assert read(p/'done.json')['epochs']==6 and meta['arm']==v
            logs=[json.loads(a) for a in (ROOT/p/'epochs.jsonl').read_text().splitlines()]
            assert [r['epoch'] for r in logs]==list(range(1,7))
            exist(p/'best.pt');tally['complement_specialists']+=1
        if (ROOT/'runs/complement/choice.json').is_file():
            p=Path('runs/complement/graphs')/read('runs/complement/choice.json')['choice']/str(s)
            if not partial or (ROOT/p/'done.json').is_file():
                assert read(p/'config.json')['epochs']==[18,12,6,12]
                for name,h in read(p/'done.json')['weights'].items():same(str(p/(name+'.pt')),h)
                tally['complement_refits']+=1
    assert len(index)==1
    if not partial:
        assert tally==dict(segmentation_models=33,segmentation_epochs=498,graph_models=18,branch_arms=12,observed_arms=12,additional_segmentation_models=9,additional_graph_models=6,complement_specialists=9,complement_refits=3)
        assert len(read('results/audit/training.json'))==33
    return dict(tally,data_id=next(iter(index)))
def matrix():
    out={}
    def item(stem,n,methods):
        for s in SEEDS:
            dest=f'results/{stem}/{s}'
            assert dest not in out
            out[dest]=(n,methods)
    for key in ['dev','dev2']:item(key+'/'+MAIN,526,8)
    item('main/'+MAIN,6327,16)
    item('joint_sr',6327,9)
    item('joint_sr/integral',6327,21)
    item('cross',6327,21)
    for arm in ('fixed','joint'):item('joint_sr/refit/'+arm,6327,16)
    item('exchange',6327,10)
    item('background',6327,11)
    item('certified',6327,14)
    item('certified/closing',6327,8)
    for kind in ('facs','geo','scnp','cldice'):item('specialist/'+kind,6327,8)
    if (ROOT/'results/audit/capture_index.json').is_file():
        additions=read('results/audit/capture_index.json')
        item('acquisition',len(additions),24)
        item('acquisition/integral',len(additions),21)
        item('acquisition/cross',len(additions),21)
        for arm in ('fixed','joint'):item('acquisition/refit/'+arm,len(additions),16)
        item('capture_full',sum(r['ds']=='LSU' for r in additions),9)
        item('acquisition/exchange',len(additions),10)
        item('acquisition/background',len(additions),11)
        item('acquisition/certified',len(additions),14)
        item('acquisition/closing',len(additions),8)
        out['results/acquisition/csbsr/0']=(len(additions),4)
    for key in SEGS:item('segmentation/'+key,6327,1)
    for key in read('runs/crackpath2/release.json')['transfers']:
        pre=key if key in ['unet','unetpp','deeplab','fpn'] else 'segformer'
        deg=key if key in ['blur','noise','jpeg','dark','motion','compound'] else 'plain'
        scale=key if key in ('x1','x2','x8') else 'x4'
        rest='swin' if key=='swin' else 'real'
        item('transfer/'+f'{pre}_{scale}_{deg}_{rest}',6209 if key=='swin' else 5801,3)
    for n in (2,8):
        for d in ['blur','noise','jpeg','dark','motion','compound']:
            item(f'factor_grid/segformer_x{n}_{d}_real',5801,3)
    for tag,m in [('extension',6),('gap_filter',8),('iso_topology',28),('risk_sweep',5),('context',6),('dense',3),
                  ('branch_evaluation',9),('exhaustive',11),('observed',10),('support',10)]:item(tag,5801,m)
    for tag,m in [('observed_dev',10),('support_dev',10),('branch_development',9)]:item(tag,526,m)
    for method in ['extras','swinir']+[k for k in SEGS if k!='segformer']:
        item('controlled/'+method,5801,28 if method=='extras' else 4)
    for key,m in [('guard',6),('native',8),('multi',8),('complement',13)]:item('extended_fp/'+key,5801,1+3*m)
    for bs in (4,8):item('online/'+str(bs),4502,5)
    item('whole',200,3);item('uav_native',1200,3);item('confirmatory',569,10)
    for group,n in [('dev',526),('test',5801),('confirm',569)]:
        item('guard_'+group,n,10)
        item('complement_'+group,n,14)
        for v in ('native','multi'):item('multiscale_'+group+'/'+v,n,8)
    item('complement_screen',526,13)
    for k in read('code/noise_plan.json')['new_modes']:item('noise_shift/'+k,526,3)
    item('sensor_full',569,9);item('sensor_native',569,5)
    if (ROOT/'results/audit/dam_manifest.json').is_file():
        n=len(read('results/audit/dam_manifest.json'))
        for v in ['primary','multi','complement']:item('dam/'+v,n,6)
    return out
def audits(partial):
    m=matrix();seen={};totals=Counter();by=Counter();declared=read('results/audit/integrity_summary.json')
    for f in sorted((ROOT/'results/audit/integrity').glob('*.json')):
        d=read(f)
        name=d['folder'];x=name.split('/')[1]
        assert name not in seen and name in m,name
        assert (d['images'],len(d['methods']))==m[name],(name,m[name],d['images'],len(d['methods']))
        assert d['images']*len(d['methods'])==d['checked_rows']==d['unique_masks']+d['aliases']
        assert d['positive_paths']+d['negative_paths']+d['reverse_paths']==d['stored_paths']
        if x not in ('dev','dev2','dense','uav_native'):
            assert d['truth_replayed'] and d['checked_masks']==d['unique_masks'],name
        for part,sig in d['sha256'].items():same(name+'/'+part,sig)
        seen[name]=d['checked_rows']
        for k,v in d.items():
            if type(v)==int:totals[k]+=v
        by[x]+=1
    assert len(seen)==declared['folders']
    assert by==declared['by_experiment']
    for k,v in totals.items():assert declared[k]==v
    if not partial:assert set(seen)==set(m),sorted(set(m)-set(seen))
    return dict(expected_folders=len(m),validated_folders=len(seen),by_experiment=dict(by),**dict(totals))
def confirmation_checks(partial):
    head='results/audit/'
    summary={}
    if not partial or (ROOT/head/'statistical_checks.json').exists():
        proof=read(head+'statistical_checks.json')
        same('code/verify_statistics.py',proof['program'])
        for file,digest in proof['sha256'].items():same(STATS+file,digest)
        assert proof['counts']['summary_metrics']>0 and proof['counts']['p_holm_values']>0
        summary['statistics']=proof['counts']
    if not partial or (ROOT/'reports/training_weights.json').exists():
        t=read('reports/training_weights.json')
        # The preceding complete training review may remain in place during an extension.
        # Only --preview can recognise that older, checksummed snapshot.
        old=partial and t['counts']['epochs']==2508
        assert t['counts']['epochs']==(2508 if old else 3804) and t['counts']['segment_epochs']==498
        assert len(t['metadata'])==t['counts']['fits']==(216 if old else 327)
        assert sum('epoch' in v['checks'] for v in t['metadata'].values())==(213 if old else 324)
        if old:print('Historical training snapshot. Full training report must be rebuilt before release.')
        for file,meta in t['metadata'].items():
            same(file,meta['sha256'])
            same(meta['log'],meta['log_sha256'])
        for f in ['Training.html','training_epochs.csv','training_stages.csv']:exist('reports/'+f)
        summary['training_review']=t['counts']
    if not partial or (ROOT/head/'direct512_check.json').exists():
        direct=read(head+'direct512_check.json')
        assert (direct['seed_images'],direct['windows'],direct['mismatches'],direct['batch'])==(1707,24927,0,8)
        assert direct['cpu']['repeated'] and direct['cpu']['negative_cases']==5 and len(direct['cpu']['shapes'])==6
        for f,h in direct['files'].items():same(f,h)
        part=list(table(head+'direct512_masks.csv'))
        assert len(part)==len({(v['id'],v['seed']) for v in part})==1707
        ids={v['id'] for v in read(head+'confirmation.json')}
        for seed in SEEDS:
            sl=[v for v in part if int(v['seed'])==seed]
            assert {v['id'] for v in sl}==ids and sum(int(v['tiles']) for v in sl)==8309
            assert all(int(v['differing_pixels'])==0 and len(v['mask'])==64 for v in sl)
        summary['direct512']={k:direct[k] for k in ['seed_images','windows','mismatches','batch']}
    if not partial or (ROOT/head/'review_primary.json').exists():
        proof=read(head+'review_primary.json')
        assert (proof['images'],proof['groups'],proof['method'],proof['reference'])==(4502,1536,'crackpath','bicubic')
        assert set(proof['registered_metrics'])=={'iou','connected','new_break','false_link','utility'}
        assert sorted(r['seed'] for r in proof['records'])==sorted(SEEDS)
        for r in proof['records']:
            info=read(head+'integrity/main_'+MAIN+'_'+str(r['seed'])+'.json')
            assert r['all_image_records']==info['checked_rows']==6327*16
            assert r['primary_method_records']==4502*16
            assert r['primary_reference_paths']==103499 and r['path_stream_records']==info['stored_paths']
            assert r['checked_allocations']==4502*30
        for r in table(STATS+'paired_graph.csv'):
            if (r['experiment'],r['scope'],r['A'],r['B'])!=('repair','ALL','crackpath','bicubic'):continue
            x=proof['differences'][r['metric']]
            assert math.isclose(x['delta'],float(r['delta_A_minus_B']),abs_tol=2.e-8)
            assert math.isclose(x['reported_pratt_p'],float(r['p_paired_group_wilcoxon']),rel_tol=1.e-7,abs_tol=1.e-290)
            assert math.isclose(x['independent_pratt_p'],x['reported_pratt_p'],rel_tol=1.e-5,abs_tol=1.e-290)
        summary['primary_replay_allocations']=sum(r['checked_allocations'] for r in proof['records'])
    if not partial or (ROOT/head/'recomputed.json').exists():
        inv=read(head+'recomputed.json')
        items=inv['parts']
        for name,digest in inv['program'].items():same('code/'+name,digest)
        total=Counter()
        assert len(items)==len(matrix())
        for file,sig in items.items():
            name=head+'recomputed/'+file
            same(name,sig)
            part=read(name)
            audit=read(head+'integrity/'+file)
            assert part['folder']==audit['folder'] and part['exact']
            assert part['signature']['program']==inv['program'] and part['signature']['raw']==audit['sha256']
            if 'main_masks' in part['signature']:
                same('results/main/'+MAIN+'/'+Path(part['folder']).name+'/masks.zst',part['signature']['main_masks'])
            for k,col in [('images','images'),('rows','checked_rows'),('unique_masks','unique_masks'),('paths','stored_paths')]:
                assert part[k]==audit[col],(name,k)
                total[k]+=part[k]
            assert len(part['decoded_path_table_sha256'])==len(part['truth_digest'])==64
        total['folders']=len(items)
        for k,n in total.items():assert inv[k]==n
        summary['recomputed']=dict(total)
    return summary
def statistics(partial):
    # Unique (experiment, scope, method, quota, stratum, level, seed) observations.
    datasets=dict(graph=3360,segmentation=330,budget=1380,branch=990,observed=570,topology_fp=600,controlled=1800,
        uav_zoom=96,online=540,whole=9,context=180,risk_sweep=150,gap_filter=300,dense_paths=90,exhaustive=330,
        support=1800,support_dev=360,confirm=360,multiscale_dev=192,multiscale_test=960,multiscale_confirm=192,
          guard_test=1500,guard_dev=300,guard_confirm=300,sensor=84,
          complement_dev=204,complement_test=1020,complement_confirm=204,dam=81,extended_fp=3240,factor_grid=3780,noise_route=14784)
    datasets['joint_sr']=420
    counts={};total=0
    for name,target in datasets.items():
        fname=STATS+name+'_seeds.csv'
        if partial and not (ROOT/fname).exists():continue
        values=defaultdict(dict)
        for row in table(fname):
            key=tuple(row[c] for c in ('experiment','scope','method','budget','stratum','level'))
            s=int(row['seed'])
            assert s in SEEDS and s not in values[key],(name,key,s)
            g=row['scope'];exp=row['experiment'];n=int(row['n_images'])
            if g in SCENES and exp!='strata':
                if name=='uav_zoom' and not exp.endswith('zoomall'):assert n==400
                else:assert n==SCENES[g],(name,key,s,n)
            elif g in NEW:assert n==NEW[g]
            elif g in ADDITIONAL:assert n==ADDITIONAL[g]
            elif g=='CRACK500_full':assert n==200
            elif g=='DamCrack':assert name=='dam' and n==read('results/audit/dam_screen.json')['kept']
            else:assert exp=='strata' and 0<n<=SCENES[g]
            assert int(row['n_groups'])<=n
            assert math.isfinite(float(row['iou']))
            for k in ['iou','precision','recall','dice','cldice','boundary_f1','apls','connected','new_break','false_link']:
                if row[k]:assert 0.<=float(row[k])<=1.+1.e-9,(key,k)
            for k in ['fp','fn','length_error','longest_gap']:
                if row[k]:assert float(row[k])>=0.,(key,k)
            values[key][s]=float(row['iou'])
        records=0
        for row in table(STATS+name+'_summary.csv'):
            key=tuple(row[c] for c in ('experiment','scope','method','budget','stratum','level'))
            v=values.pop(key);records+=len(v)
            assert sorted(v)==sorted(SEEDS) and int(row['seed_count'])==3,(name,key)
            m=sum(v.values())/3
            sd=math.sqrt(sum((x-m)**2 for x in v.values())/2)
            for k,t in [('mean',m),('sd',sd),('lo95',m-4.30265273*sd/math.sqrt(3)),('hi95',m+4.30265273*sd/math.sqrt(3))]:
                assert abs(float(row['iou_'+k])-t)<1.e-7,(name,key,k)
        assert not values
        if not partial or name not in ('graph','segmentation'):assert records==target,(name,records,target)
        counts[name]=records;total+=records
    if not partial:
        for k in ['graph','segmentation','budget','context','support','confirm','observed','branch','controlled','equal_cost','system_cost','uav_zoom','whole','multiscale_test','multiscale_confirm','guard_test','guard_confirm','sensor','complement_test','complement_confirm','extended_fp','factor_grid','factor_grid_interactions','noise_route']:
            f=STATS+'paired_'+k+'.csv'
            pairs=0
            for r in table(f):
                assert math.isfinite(float(r['delta_A_minus_B']))
                assert int(r['n_original_groups'])<=int(r['n_complete_images'])
                if r['p_holm']:assert 0<=float(r['p_holm'])<=1
                pairs+=1
            assert pairs>0,f
        for f in ('primary','budget','transfer','segmentation','controlled'):
            exist(STATS+'expanded_tests_'+f+'.csv')
        assert sum(1 for row in table(STATS+'controlled_settings.csv'))==29*7*3
    return dict(rows=total,by_table=counts)
def deployment(partial):
    whole=read('results/audit/whole_execution.json')
    assert whole['groups']==176 and whole['unique_images']==200 and whole['base_disagreements']==0
    uv=read('results/audit/uav_predictions.json')
    assert len(uv)==3 and all(t['ground_truth_checks']==3600 and t['verified_predictions']==4500 for t in uv)
    field=read('results/audit/field_execution.json')
    assert field['images']==3 and field['verified_masks']==18 and not field['real_annotated']
    check=read('results/audit/allocation.json')
    assert len(check)==3 and all(v['n_selectors']==46 and not v['trial'] for v in check)
    rv=list(table(STATS+'online_wall.csv'));assert len(rv)==180
    tiles=0;sr=0
    for r in rv:
        n,q,t=map(int,[r['tiles'],r['budget'],r['observed_sr_images']])
        assert t==int(r['restored_tiles'])==(n*q+50)//100
        assert int(r['observed_calls'])==math.ceil(t/int(r['batch']))
        tiles+=n;sr+=t
    assert tiles==135060
    portable='results/audit/portable_test.json'
    if not partial or (ROOT/portable).is_file():
        z=read(portable)
        assert z['isolated'] and z['software_check_only'] and z['equal_base_scores'] and z['seed']==42
        assert z['shape']==[227,225] and z['compared_pixels']==227*225
        same('code/portable_test.py',z['program'])
        for m,(total,active) in {'infer':(4,2),'noise_live':(4,4),'direct512':(1,0)}.items():
            r=z['runs'][m]
            same('code/'+m+'.py',r['program'])
            assert (r['tiles'],r['restored'])==(total,active)
            for fname,h in r['models'].items():same(fname,h)
            if m=='noise_live':assert r['real']==r['crackpath']==2
    replay={}
    for key,expected in [('replay',6),('branch',15),('multiscale',12),('guard',18),('union',12),('complement',6),('regional',24)]:
        path=f'results/audit/infer_{key}.json'
        if partial and not (ROOT/path).is_file():continue
        parts=[x for x in read(path) if 'base_pixels_changed' in x]
        assert len(parts)==expected and all(x['base_pixels_changed']==x['final_pixels_changed']==[0]*x['images'] for x in parts)
        replay[key]=sum(v['images'] for v in parts)
    if not partial:
        for suffix in ['cpu','cuda','matched']:
            z=read('results/audit/infer_'+suffix+'.json')
            assert all(k['restored_tiles']==k['observed_sr_images'] for k in z)
        for s in SEEDS:
            folder=Path('results/efficiency')/str(s)
            profile=list(table(folder/'e2e.csv'))
            assert len(profile)==320
            assert set(int(v['bs']) for v in profile)=={1,4}
            assert set(Counter((v['method'],v['bs']) for v in profile).values())=={8}
            time_rows=list(table(folder/'measured_budgets.csv'))
            assert len(time_rows)==500 and all(float(v['total_ms'])>0 for v in time_rows)
            assert all(int(v['n'])==16 and float(v['wall_ms'])>0 for v in profile)
            q=read(folder/'variants/order.json')
            assert len(q['methods'])==len(set(q['methods']))==31 and q['ids']==read(folder/'e2e_ids.json')
            for model in q['methods']:
                src=folder/'variants'/model
                meta=read(src/'benchmark.json')
                same(src/'times.csv',meta['sha256'])
                for f,h in meta['weights'].items():same(f,h)
                v=list(table(src/'times.csv'))
                assert len(v)==16 and all(int(v0['observed_sr_images'])==int(v0['budget'])*16//100 and float(v0['wall_ms'])>0 for v0 in v)
        assert sum(1 for _ in table(STATS+'variant_runtime_seeds.csv'))==186
        assert sum(1 for _ in table(STATS+'variant_runtime_summary.csv'))==62
        assert sum(1 for _ in table(STATS+'paired_variant_runtime.csv'))==420
        assert {'timings','profile','algorithms_42','variants_42'}<={v['block'] for v in table('results/efficiency/hardware.csv') if v['phase']=='done'}
        assert sum(1 for _ in table(STATS+'inference_seeds.csv'))==120
        assert sum(1 for _ in table(STATS+'components_seeds.csv'))==51
        assert sum(1 for _ in table(STATS+'system_cost_settings.csv'))==3*2*17
        assert sum(1 for _ in table(STATS+'equal_cost_seeds.csv'))==360
        assert sum(1 for _ in table(STATS+'timing_seeds.csv'))==75
    return dict(whole_images=200,uav_all_checked=13500,uav_truth_checked=10800,field_masks=18,online_inputs=tiles,online_restorations=sr,photo_replay_examples=replay)
def figures(partial):
    figures={}
    for f in sorted((ROOT/'results/plots').glob('*.json')):
        d=read(f);name=f.stem
        assert not d['overflow'] and d['name']==name and d['svg_text_items']>0 and d['pdf_text_characters']>0
        assert name[:2] not in figures and name[2]=='_'
        for ext in ['.png','.svg','.pdf','_source.csv']:exist('results/plots/'+name+ext)
        figures[name[:2]]=name
    ex=read('results/cases/explorer.json')
    assert len(ex['cases'])==5 and sum(v['plans'] for v in ex['cases'])==65537
    examples=read('results/cases/path_examples.json')
    counts=examples['counts']
    assert counts['cases']==len(examples['cases'])==5
    samples={entry['id']:entry for entry in examples['cases'].values()}
    assert set(samples)=={t['id'] for t in ex['cases']}
    for file,name,total in [('images','outputs',80),('paths','stored_both',1941),('allocation','allocation_rows',230)]:
        group=list(table('results/cases/example_'+file+'.csv'))
        assert counts[name]==len(group)==total
        for row in group:
            c=samples[row['id']]
            if file=='images':
                assert c['alias'][row['method']]==row['path_key']
            elif file=='allocation':
                assert c['alias'][row['used_method']]==row['chosen_path_key']
            elif row['direction']=='gt':
                idx=int(row['route'])
                r=c['routes'][idx]
                assert [int(row[k]) for k in ['start_flat','end_flat','negative']]==[r[0],r[1],r[3]]
                q=c['masks'][row['key']]['data'][idx]
                assert [float(row[k]) for k in examples['columns'][:-1]]==q[:8]
    assert sum(len(v['alias'])*len(v['routes']) for v in samples.values())==counts['forward_expanded']==2192
    if not partial:
        assert sorted(figures)==[f'{i:02}' for i in range(31)]
        html=(ROOT/'reports/CrackPath.html').read_text(encoding='utf-8')
        assert '@@DATA@@' not in html
        payload=json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        assert payload['trace']==examples
        assert payload['plots']==list(figures.values()) and len(payload['pages'])==27
        assert len(payload['pages']['noise_switch']['entries'])==14784
        assert len(payload['blank_mix'])==135
        assert not payload['preview'] and payload['seeds']==list(SEEDS) and len(payload['performance'])==150
    return list(figures.values())
def mechanism():
    details=read('results/audit/exhaustive.json')
    assert set(details)=={str(s) for s in SEEDS}
    counts=Counter()
    for row in table(STATS+'search_seeds.csv'):counts[row['scope']]+=int(row['subsets'])
    assert counts['ALL']+counts['PaveCrack1300']==sum(z['enumerated'] for z in details.values())
    for s in SEEDS:
        assert read(f'results/operations/{s}/complete.json')['images']==5801
        exist(f'results/operations/{s}/candidates.npz');exist(f'results/operations/{s}/regions.zst')
    return dict(exact_primary=counts['ALL'],exact_supplement=counts['PaveCrack1300'],unit_subsets=read('results/audit/subset_check.json')['subsets'])
def additional_checks(partial):
    status={}
    fn='results/audit/anchor_stats_fix.json'
    if not partial or (ROOT/fn).is_file():
        v=read(fn)
        same('code/anchor_stats.py',v['original'])
        same('code/anchor_stats_fix.py',v['amendment'])
        pairs={str(s):read(f'results/operations/{s}/complete.json')['totals']['e'] for s in SEEDS}
        assert v['verified_edges']==pairs
        status['checked_edge_interactions']=sum(pairs.values())
    fn='results/audit/interactions/verification.json'
    if not partial or (ROOT/fn).is_file():
        v=read(fn)
        assert v['unit']==2275 and v['eps']==1.e-5
        for name,digest in v['hashes'].items():same(name,digest)
        assert len(v['seeds'])==3
        raw=read('results/audit/exhaustive.json')
        for s,item in v['seeds'].items():
            assert item['images']==5801 and item['subsets']==raw[s]['enumerated'] and item['max_abs_error']<5.e-13
        rows=list(table(STATS+'interaction_projection_seeds.csv'))
        assert len(rows)==30
        for r in rows:
            assert abs(sum(float(r[k+'_share']) for k in ('single','in_graph','missing','higher'))-1)<1.e-8
            assert float(r['graph_pair_coverage'])<=1 and int(r['included'])<=int(r['available'])
        status['contexts']=sum(q['direct_contexts'] for q in v['seeds'].values())
    fn='results/audit/interactions/parts_check.json'
    if not partial or (ROOT/fn).is_file():
        v=read(fn)
        for name,digest in v['sha256'].items():same(name,digest)
        assert v['images']==3*5801 and v['checked_fp_fn_vectors']==6*5801 and v['largest_variance_difference']<1.e-7
        assert v['exact_float32_reproduction']==sum(i['enumerated'] for i in read('results/audit/exhaustive.json').values())
        check=list(table(STATS+'utility_parts_seeds.csv'))
        assert len([z for z in check if z['subset']=='all'])==30
        for row in check:
            if float(row['both_variance'])>0:
                assert abs(sum(float(row[k+'_share']) for k in ['pixels','routes','twice_cov'])-1)<1.e-7
        status['components']=v['exact_float32_reproduction']
    fn='results/audit/interactions/support_limits.json'
    if not partial or (ROOT/fn).is_file():
        q=read(fn)
        assert q['images']==q['exact_optima']==3*5801
        assert q['test_cases']==1476 and q['max_abs_error']<1.e-12
        assert q['subsets']==sum(v['enumerated'] for v in read('results/audit/exhaustive.json').values())
        for key,value in q['sha256'].items():same(key,value)
        status['support_limit_checks']=q['exact_optima']
    fn='results/audit/sensor_execution.json'
    if not partial or (ROOT/fn).is_file():
        records=read(fn)
        for mode,expected,per_frame in [('full',8309,9),('native',116271,5)]:
            assert records[mode]==dict(rows=569*3*per_frame,references=569*3,tiles=expected*3)
            for s in SEEDS:
                c=read(f'results/sensor_{mode}/{s}/complete.json')
                assert c['sr_processed']==c['tiles']==expected and c['sensor_seal']==sha('results/audit/sensor_plan.json')
        assert len(list(table(STATS+'sensor_occupancy.csv')))==569
        status['sensor_grid']=records
    if not partial or (ROOT/'results/stats/extended_fp_seeds.csv').is_file():
        settings=list(table(STATS+'extended_fp_settings.csv'))
        assert len(settings)==35*7*3
        for r in settings:
            a=float(r['mix']);expected=(1-a)*float(r['low_fp'])+a*float(r['high_fp'])
            assert 0<=a<=1 and math.isclose(expected,float(r['target']),abs_tol=1.e-6)
        checked=0
        for k,m in [('guard',6),('multi',8),('native',8),('complement',13)]:
            for s in SEEDS:
                folder=f'results/extended_fp/{k}/{s}/'
                d=read(folder+'complete.json')
                assert not d['trial'] and d['verified_bins']==m*7 and d['verified_maps']==5801*m
                same(folder+'calibration.csv',d['calibration'])
                same(f'results/main/{MAIN}/{s}/complete.json',d['reference'])
                for st,h in d['origin'].items():
                    stem=f'multiscale_{st}/{k}' if k in ('native','multi') else f'{k}_{st}'
                    same(f'results/{stem}/{s}/complete.json',h)
                checked+=d['verified_maps']
        status['additional_iso_fp_maps']=checked
    if not partial or (ROOT/'results/stats/factor_grid_sources.csv').is_file():
        grid=read('results/audit/grid_plan.json')
        combos=set(grid['reference']+grid['extension'])
        expected={(name,s) for name in combos for s in SEEDS}
        for r in table(STATS+'factor_grid_sources.csv'):
            src=r['source'];s=int(r['seed'])
            cell=f"segformer_x{r['scale']}_{r['mode']}_real"
            expected.remove((cell,s))
            assert int(r['images'])==5801 and int(r['rows'])==17403
            same(src+'/complete.json',r['input_meta'])
            same(r['allocation'],r['sha256'])
            meta=read(src+'/complete.json')
            assert meta['condition']==cell and meta['seed']==s and meta['protocol']==2
            if cell in grid['extension']:
                assert not meta['trial'] and meta['grid_lock']==sha('results/audit/grid_plan.json')
            assert Counter(a['selector'] for a in table(r['allocation']))=={k:5801 for k in grid['half']}
        assert not expected
        assert len(list(table(STATS+'factor_grid_interactions_seeds.csv')))==1080
        status['all_scales_and_modes']=len(combos)
    fn='results/audit/dam_seal.json'
    if not partial or (ROOT/'results/stats/dam_seeds.csv').is_file():
        seals=read(fn)
        d=read('results/audit/dam_manifest.json')
        q=read('results/audit/dam_screen.json')
        assert len(d)==len({r['id'] for r in d})==len({r['rgb_sha256'] for r in d})==q['kept']==seals['images']
        assert q['previous']==10078 and q['new']==q['kept']+len(q['excluded'])
        assert not {r['rgb_sha256'] for r in d}&{r['rgb_sha256'] for r in read('data/index/manifest.json')+read('results/audit/confirmation.json')}
        assert all(r['ds']=='DamCrack' and r['split']=='external' for r in d)
        digests=set()
        for s in SEEDS:
            for v in seals['family']:
                path=f'results/dam/{v}/{s}/'
                q0=read(path+'complete.json')
                assert not q0['trial'] and q0['seal']==sha(fn) and q0['family']==v and q0['methods']==seals['methods']
                digests.add(q0['lr_digest'])
                seen=Counter();alloc=Counter()
                for r in table(path+'allocation.csv.gz'):
                    active=int(r['restored'])
                    assert r['method']==('graph' if active else 'bicubic') and int(r['budget'])==50
                    seen[r['selector']]+=1;alloc[r['selector']]+=active
                assert seen=={k:len(d) for k in ['random','direct_gain','budget']} and set(alloc.values())=={(len(d)+1)//2}
        assert len(digests)==1
        n=0
        for r in table(STATS+'paired_dam.csv'):
            a=[float(r['delta_seed_'+str(s)]) for s in SEEDS]
            assert math.isclose(sum(a)/3,float(r['delta_A_minus_B']),rel_tol=1.e-8,abs_tol=1.e-8*max(1.,*map(abs,a)))
            assert .25<=float(r['sign_flip_p'])<=1.
            n+=1
        assert n>0 and len(list(table(STATS+'dam_directions.csv')))==6
        status['dam']=dict(images=len(d),groups=q['groups'],pairs=n,sites=1,lr_digest=next(iter(digests)),
                           target=read('results/audit/dam_annotation.json')['target'])
    if not partial or (ROOT/'results/audit/transfer_support.json').is_file():
        proof=read('results/audit/transfer_support.json')
        assert (proof['settings'],proof['aliases'],proof['seeds'],proof['paired'])==(15,4185,135,75)
        assert len(proof['source_sha256'])==45
        for group in ['sha256','source_sha256']:
            for path,value in proof[group].items():same(path,value)
        status['transfer_support']={k:proof[k] for k in ('settings','aliases','seeds','paired','empty','positive')}
    if not partial or (ROOT/'results/audit/noise_verification.json').exists():
        verified=read('results/audit/noise_verification.json')
        for name,key in [('code/noise_verify.py','proof'),('results/audit/noise_grid.csv.gz','all_inputs'),('results/audit/noise_fit.csv.gz','training'),
                        ('results/stats/noise_route_sources.csv','input_sources'),('results/stats/noise_route_seeds.csv','statistics'),('results/audit/noise_gate.json','settings')]:
            same(name,verified[key])
        for k,h in read('results/audit/noise_lock.json')['hashes'].items():same(k,h)
        assert verified['n_fit']==51051 and verified['n_grid']==121821 and verified['full_raw_metrics']==59136
        same(STATS+'noise_cut_support.csv',verified['cut_support'])
        assert verified['cells']==sum(1 for _ in table(STATS+'noise_cut_support.csv'))==224
        assert verified['sources']==84 and verified['aliases']==63*5801+21*526 and verified['replay_images']==3840
        for k in read('code/noise_plan.json')['new_modes']:
            for s in SEEDS:
                f=read(f'results/noise_shift/{k}/{s}/complete.json')
                assert not f['trial'] and f['seed']==s and f['images']==526 and f['challenge']==k and f['scale']==4
                same('results/audit/noise_gate.json',f['learned_gate']);same('results/audit/noise_lock.json',f['noise_lock'])
        for r in table(STATS+'noise_route_sources.csv'):same(r['aliases'],r['sha256'])
        status['noise_check']=verified
    return status
def tolerance(partial):
    if partial and not (ROOT/STATS/'tolerance_summary.csv').exists():return {}
    directory='results/audit/path_tolerance/'
    plan=read('code/tolerance_plan.json')
    for name,digest in read(directory+'started.json')['source'].items():same('code/'+name,digest)
    totals=Counter()
    for seed in SEEDS:
        info=read(directory+str(seed)+'.json')
        assert info['seed']==seed and info['images']==5801 and len(info['methods'])==16 and info['exact']
        assert info['method_records']==16*(info['positive']+info['negative'])
        same(directory+str(seed)+'.npz',info['sha256'])
        for k in ('method_records','unique_records','positive','negative'):totals[k]+=info[k]
    primary={(r['scope'],r['method'],r['seed']):r for r in table(STATS+'graph_seeds.csv') if r['experiment']=='repair'}
    observed=set()
    for row in table(STATS+'tolerance_seeds.csv'):
        idx=(row['scope'],row['method'],row['seed'])
        tag=row['setting']
        assert tag in plan['settings'] and idx in primary and (tag,idx) not in observed
        observed.add((tag,idx))
        if tag=='default':
            ref=primary[idx]
            for key in plan['endpoints']:
                a,b=ref[key],row[key]
                assert a==b or (a and b and math.isclose(float(a),float(b),rel_tol=1.e-7,abs_tol=1.e-9)),(idx,key,a,b)
    assert len(observed)==16*16*10*3
    primary_tests=[r for r in table(STATS+'paired_tolerance.csv') if r['scope']=='ALL']
    assert len(primary_tests)>0 and all(r['p_holm_all_settings'] for r in primary_tests if r['p_paired_group_wilcoxon'])
    return dict(**dict(totals),settings=len(plan['settings']),seed_rows=len(observed),global_tests=len(primary_tests))
def guard_certificate():
    folder='results/audit/certified/'
    entry=read(folder+'validated.json')
    for k in ['verification','replay']:same(folder+k+'.json',entry[k])
    for k in ['design','seal','envelope_plan','envelope_seal']:
        for path,h in read(folder+k+'.json')['files'].items():same(path,h)
    proof=read(folder+'verification.json')
    same(folder+'seal.json',proof['seal'])
    for section in ['sources','paired_cubes','tables']:
        for path,h in proof[section].items():same(path,h)
    for name,h in proof['programs'].items():same('code/'+name,h)
    report=read(folder+'replay.json')
    for key,h in report['tables'].items():same(key,h)
    assert len(report['items'])==6
    for r in report['items']:
        same(r['results'],r['sha256'])
        same(r['source']+'/masks.zst',r['source_hash'])
        same(r['folder']+'/masks.zst',r['masks'])
        same(folder+'envelope_seal.json',r['seal'])
    status=entry['results']
    assert status['guarded_masks']==172296 and status['images']==21537 and status['violations']==0
    assert status['raw_rows']==301518 and status['contrasts']==2040
    return status
def allowance_certificate():
    p='results/audit/allowance/'
    item=read(p+'verified.json')
    for v in ('design','seal'):
        for f,h in read(p+v+'.json')['files'].items():same(f,h)
    for v in ['analysis','checked','replay','seal']:same(p+v+'.json',item[v])
    x=read(p+'analysis.json');r=read(p+'replay.json');a=read(p+'checked.json')
    assert x['seal']==r['seal']==a['seal']==item['seal']
    for name in ('files','tables'):
        for f,h in x[name].items():same(f,h)
    assert item['tests']==3120 and item['seed_cells']==1638
    assert item['images']==a['images']==r['images']==21537
    # verified.checked stores the receipt digest (verified above), checked.checked stores the count.
    assert a['checked']==a['images']*21==452277 and item['rows']==r['rows']==a['images']*22==473814
    assert item['integer_programs']==a['integer_programs']>0
    assert a['all_pixels']+a['no_blocks']+a['integer_programs']==a['checked']
    for k in ('broken','false','removed'):assert item[k]==a[k]
    assert r['paths']==item['paths'] and len(r['details'])==6
    for area,size in [('original',6327),('acquisition',852)]:
        truth=set()
        for s in SEEDS:
            key=area+'_'+str(s)
            f='results/allowance/'+area+'/'+str(s)+'/'
            d=r['details'][key]
            same(p+'integrity/'+key+'.json',d['proof']);same(p+'recomputed/'+key+'.json',d['replay'])
            for q,h in read(p+'integrity/'+key+'.json')['sha256'].items():same(f+q,h)
            cfg=read(f+'complete.json')
            assert cfg['images']==d['images']==size and cfg['seed']==s and not cfg['trial']
            assert cfg['image_method_rows']==d['rows']==22*size and d['exact'] and d['unique_masks']==cfg['stored_masks']
            assert cfg['seal']==item['seal'] and cfg['area']==area
            truth.add(d['truth_digest'])
        assert len(truth)==1
    case='results/cases/Quota/'
    proof=read(case+'example.json')
    assert proof['total']==13506 and proof['attempts']==133184 and proof['beats_both']==121
    for f,h in proof['files'].items():same(case+f,h)
    assert proof['retained']==151 and proof['extra']==47 and len(proof['marks'])==2
    return {**item,'checked_sha256':item['checked'],'checked':a['checked'],'example':proof['id']}
def laser_certificate():
    p='results/audit/laser/'
    precision=read(p+'precision.json')
    assert precision['rechecked']==168 and len(precision['details'])==3 and len(precision['raw'])==6
    for f,h in precision['raw'].items():same(f,h)
    for f,k in [('code/laser_precision.py','code'),('code/laser_verify.py','original'),(p+'analysis.json','analysis'),(p+'verified.json','verified')]:
        same(f,precision[k])
    resolution=read(p+'resolution.json')
    template=(ROOT/'code/cvm.html').read_text(encoding='utf8')
    html=(ROOT/'reports/Vector.html').read_text(encoding='utf8')
    a,b=template.split('@@DATA@@')
    assert html.startswith(a) and html.endswith(b)
    trace=json.loads(html[len(a):-len(b)])
    assert trace['digest']==sha(p+'resolution.json') and trace['totals']==resolution['totals']
    assert len(trace['cases'])==5 and sum(len(g['leaves']) for r in trace['cases'] for g in r['steps'])==18
    totals=resolution['totals']
    assert [totals[q] for q in ('missed','bound','attained','impossible','pairs','splits','cases','excluded_pixels')]==[10357,10,5,5,18,3,13,8]
    assert len(resolution['observations'])==10
    assert sum(t['recovered'] for t in resolution['observations'].values())==5
    exact=read(p+'uncapped.json')
    assert len(exact['entries'])==12
    assert [exact['summary'][k] for k in ('checked','certified_original','limited','identical','same_coverage','old_gain','optimal_gain')]==[2736,2724,12,8,12,1724,1724]
    for certificate in (resolution,exact):
        for f,h in certificate['files'].items():same(f,h)
    receipt=read(p+'verified.json')
    assert receipt['image_grids']==2736 and receipt['method_rows']==19152 and receipt['tiles']==51678
    assert receipt['comparisons']==471 and receipt['vector_comparisons']==51 and receipt['branch_images']==197
    assert receipt['branches']==20025 and receipt['vertices']==687729
    for k in ('analysis','geometry','replay','frozen'):same(p+k+'.json',receipt[k])
    for k in ('design','screen','annotation_amendment','seal','frozen'):
        for f,h in read(p+k+'.json')['files'].items():same(f,h)
    r=read(p+'registration.json')
    assert r['retained']==456 and r['distinct']==r['registered_groups']==353
    assert r['dataset_counts']=={'3DCrack':250,'IR-intensity':103,'IR-range':103}
    a=read(p+'analysis.json')
    assert a['frozen']==receipt['frozen'] and a['sizes']['effects']==471
    for k,h in a['sha256'].items():
        f=STATS+'laser_'+k+'.csv'
        same(f,h)
        assert a['sizes'][k]==sum(1 for x in table(f))
    replay=read(p+'replay.json');geo=read(p+'geometry.json')
    assert replay['frozen']==geo['frozen']==receipt['frozen']
    assert replay['images']==geo['images']==receipt['image_grids']
    assert replay['rows']==geo['masks']==receipt['method_rows']
    assert replay['paths']==receipt['paths'] and geo['tiles']==receipt['tiles']
    assert geo['branches']==receipt['branches'] and geo['vertices']==receipt['vertices']
    assert len(replay['details'])==len(geo['details'])==6
    for key in ('native','standard'):
        marks=set()
        for s in SEEDS:
            part=key+'_'+str(s)
            root='results/laser/'+key+'/'+str(s)+'/'
            d=replay['details'][part];g=geo['details'][part]
            same(p+'integrity/'+part+'.json',d['proof']);same(p+'recomputed/'+part+'.json',d['replay'])
            for f,h in read(p+'integrity/'+part+'.json')['sha256'].items():same(root+f,h)
            cfg=read(root+'complete.json')
            assert cfg['frozen']==receipt['frozen'] and not cfg['trial'] and cfg['grid']==key and cfg['seed']==s
            assert cfg['images']==d['images']==g['images']==456
            assert cfg['tiles']==g['tiles']==(16770 if key=='native' else 456)
            assert cfg['image_method_rows']==d['rows']==g['masks']==456*(8 if key=='native' else 6)
            assert d['exact'] and d['unique_masks']==cfg['stored_masks']
            marks.add(d['truth_digest'])
        assert len(marks)==1
    return receipt
def rater_certificate():
    d='results/audit/rater/'
    index=read(d+'index.json')
    for k,h in index['source'].items():same(k,h)
    assert len(index['pairs'])==56 and index['groups']==22 and index['kept']==52
    for key in ['maps_lock','maps','score_lock','scores','analysis','overlay','joint','case','reader']:
        for k,h in read(d+key+'.json')['files'].items():same(k,h)
    proof=read(d+'verified.json')
    same('code/rater_verify.py',proof['helper'])
    same(d+'analysis.json',proof['analysis'])
    same(d+'overlay.json',proof['overlay'])
    same('results/stats/rater_mechanisms.csv',proof['mechanism'])
    same('code/rater_stats.py',read(d+'analysis.json')['helper'])
    same(d+'maps_lock.json',read(d+'maps.json')['lock'])
    same(d+'score_lock.json',read(d+'scores.json')['lock'])
    out=proof['results']
    assert out['examples']==468 and out['subsets']==5945652 and out['actions']==68292
    assert out['paths']==31779 and out['library']==46510
    assert proof['paired_masks']==dict(original_round=30,original_floor=30,round_floor=43)
    case=read(d+'case.json');reader=read(d+'reader.json')
    assert reader['outcomes']==case['n']==147456 and reader['choices']==49152
    assert read(d+'joint.json')['scored']==936
    return dict(out,groups=index['groups'],images=index['kept'],case_scores=case['n'],paired_masks=proof['paired_masks'])
def cross_certificate():
    folder='results/audit/cross/'
    receipt=read(folder+'verified.json')
    same(folder+'analysis.json',receipt['analysis'])
    same('code/cross_verify.py',receipt['helper'])
    report=read(folder+'analysis.json')
    same(folder+'seal.json',report['seal'])
    for key in ('design','base','labels','fit','seal'):
        for f,h in read(folder+key+'.json')['files'].items():same(f,h)
    for part in ('sources','matrices','tables'):
        for f,h in report[part].items():same(f,h)
    out=receipt['results']
    assert out['source_networks']==9 and out['source_epochs']==144 and out['head_epochs']==648
    assert out['contrasts']==4230 and out['raw_rows']==452277 and out['seed_cells']==945
    assert out['scene_groups']==722 and out['examples']==23103 and out['controls']==86148
    assert out['heads']==18 and out['allocations']==129222
    dep=read(folder+'deploy.json')
    for f,h in dep['files'].items():same(f,h)
    same(folder+'seal.json',dep['seal'])
    assert len(dep['equal'])==36 and dep['images']==dep['ranks']==288 and all(z['mismatch']==[0,0] for z in dep['equal'])
    assert len(dep['shapes'])==18 and {z['device'] for z in dep['shapes']}=={'cpu','cuda'}
    return dict(out,validation_masks_equal=dep['images'],grid_checks=len(dep['shapes']))
def integral_certificate():
    folder='results/audit/integral/'
    receipt=read(folder+'verified.json')
    same(folder+'analysis.json',receipt['analysis'])
    same(folder+'test.json',receipt['test'])
    same('code/integral_verify.py',receipt['helper'])
    report=read(folder+'analysis.json')
    same(folder+'seal.json',report['seal'])
    for key in ('design','fit','seal'):
        for f,h in read(folder+key+'.json')['files'].items():same(f,h)
    for part in ('sources','matrices','tables'):
        for f,h in report[part].items():same(f,h)
    out=receipt['results']
    assert out['tuned_models']==12 and out['tuned_epochs']==72
    assert out['contrasts']==4230 and out['raw_rows']==452277
    assert out['trajectory_cells']==270 and out['probability_maps']==129222
    assert out['seed_cells']==945 and out['levels']==69120
    assert out['training_jumps']>out['route_train_observations']>0 and out['route_instances']>0
    dep=read(folder+'deploy.json')
    for f,h in dep['files'].items():same(f,h)
    same(folder+'seal.json',dep['seal'])
    assert len(dep['equal'])==60 and dep['images']==480 and all(z['mismatch']==[0,0] for z in dep['equal'])
    assert len(dep['shapes'])==24 and {z['device'] for z in dep['shapes']}=={'cpu','cuda'}
    return dict(out,validation_masks_equal=dep['images'],grid_checks=len(dep['shapes']))
def refit_certificate():
    folder='results/audit/refit/'
    record=read(folder+'validated.json')
    same(folder+'analysis.json',record['analysis'])
    same(folder+'replay.json',record['replay'])
    same('code/refit_replay.py',read(folder+'replay.json')['program'])
    proof=read(folder+'analysis.json')
    same('code/refit_verify.py',proof['helper'])
    same(folder+'seal.json',proof['seal'])
    for key in ('design','labels','fit','completion','seal'):
        for path,h in read(folder+key+'.json')['files'].items():same(path,h)
    for part in ['sources','projections','tables']:
        for path,h in proof[part].items():same(path,h)
    output=record['results']
    assert output['models']==12 and output['forests']==6 and output['stages']==36 and output['epochs']==432
    assert output['contrasts']==4050 and output['raw_rows']==689184 and output['decisions']==43074
    dep=read(folder+'deploy.json')
    for f,h in dep['files'].items():same(f,h)
    same(folder+'seal.json',dep['seal'])
    assert len(dep['equal'])==72 and dep['images']==576 and all(z['mismatch']==[0,0] for z in dep['equal'])
    assert len(dep['shapes'])==12
    return dict(output,validation_masks_equal=dep['images'],grid_checks=len(dep['shapes']))
def background_certificate():
    folder='results/audit/background/'
    record=read(folder+'validated.json')
    for key in ['verification','replay']:same(folder+key+'.json',record[key])
    for key in ('design','fit','seal'):
        for path,h in read(folder+key+'.json')['files'].items():same(path,h)
    proof=read(folder+'verification.json')
    same(folder+'seal.json',proof['seal'])
    for part in ['sources','paired_cubes','tables']:
        for path,h in proof[part].items():same(path,h)
    for f,h in proof['programs'].items():same('code/'+f,h)
    output=record['results']
    assert output['models']==9 and output['epochs']==162 and output['training_subsets']==87932140
    assert output['contrasts']==825 and output['raw_rows']==236907 and output['decisions']==129222
    return output
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify',action='store_true');cli.add_argument('--preview',action='store_true')
    a=cli.parse_args();partial=a.preview
    report=dict(complete=not partial,dataset=data(),frozen=frozen(partial),training=training(partial),raw=audits(partial),tables=statistics(partial),deployment=deployment(partial),mechanism=mechanism(),tolerance=tolerance(partial),figures=figures(partial))
    report['verification']=confirmation_checks(partial)
    report['additional']=additional_checks(partial)
    print('raw checks',report['raw']['validated_folders'],'of',report['raw']['expected_folders'],'folders',report['raw']['checked_rows'],'rows',report['raw']['stored_paths'],'stored paths')
    print('seed records',report['tables']['rows'],'figures',len(report['figures']),'primary protocol',report['frozen']['primary'])
    if partial:
        print('Development preview only. No completion signature written.')
        return
    if not partial:
        from journal_verify import run as journal_check
        report['journal']=journal_check(False)
        from capture_verify import run as capture_check
        report['acquisition']=capture_check(False)
        from frontier_read import verify as check_frontier
        report['frontier']=check_frontier(compact=True)
        from coherent_verify import verify as check_coherent
        status=check_coherent(compact=True)
        receipt=read('results/audit/coherent/verified.json')
        same('code/coherent_verify.py',receipt['program'])
        assert dict(status,full=True)==receipt['record']
        report['coherent']=receipt['record']
        from exchange_verify import run as check_exchange
        report['exchange']=check_exchange(False)
        from capture_groups import run as check_groups
        report['lsu_groups']=check_groups(False)
        from optical_verify import run as check_optical
        report['optical']=check_optical(False)
        from specialist_verify import run as check_specialist
        report['specialist']=check_specialist(False)
        from csbsr_verify import run as check_peer
        report['csbsr']=check_peer(False)
        report['background']=background_certificate()
        report['refit']=refit_certificate()
        report['integral']=integral_certificate()
        report['cross']=cross_certificate()
        report['rater']=rater_certificate()
        report['laser']=laser_certificate()
        report['allowance']=allowance_certificate()
        report['certified']=guard_certificate()
        from closure_verify import verify as check_closure
        report['closure']=check_closure()
        replay=read('results/audit/guard_portable.json')
        for name,value in replay['programs'].items():same('code/'+name,value)
        same('results/audit/guard_portable.npz',replay['fixtures_sha256'])
        assert replay['counts']['constructed']==321 and replay['counts']['from_model']==replay['counts']['from_fill']==72
        assert replay['counts']['invalid_rejected']==3
        report['portable']=replay['counts']
        from negative_verify import verify as check_negative
        report['negative']=check_negative()
        from relay import verify as relay_check
        report['relay']=relay_check(compact=True)
        from sharp import verify as check_sharp
        report['sharp']=check_sharp(False)
        prefix='results/audit/inspection/'
        proof=read(prefix+'validated.json')
        mark=read(prefix+'analysis.json')
        same(prefix+'analysis.json',proof['analysis'])
        same('code/inspection_verify.py',proof['program'])
        same(prefix+'seal.json',mark['seal'])
        same(prefix+'tests.json',mark['tests'])
        for section in ('files','tables'):
            for name,h in mark[section].items():same(name,h)
        for tag in ('design','seal'):
            for name,h in read(prefix+tag+'.json')['files'].items():same(name,h)
        cases=read(prefix+'missed.json')
        same(prefix+'missed.npz',cases['archive'])
        same('code/inspection_cases.py',cases['program'])
        assert len(cases['cases'])==2
        assert proof['result']==dict(images=7179,methods=6,certificates=129222,minimum_covers=258444,seed_cells=234,summaries=2106,contrasts=260)
        report['inspection']=proof['result']
        load=read(prefix+'workload.json')
        same(prefix+'workload_plan.json',load['plan'])
        for path,h in read(prefix+'workload_plan.json')['files'].items():same(path,h)
        for key in ('code','compact','tables'):
            for path,h in load[key].items():same(path,h)
        assert load['results']==dict(verified_seed_images=21537,policies=3,integer_fixtures=1792,rows=dict(caps=14625,controls=135,matched=1080,effects=1800))
        report['workload']=load['results']
        template=(ROOT/'code/inspection_view.html').read_text(encoding='utf8')
        before,after=template.split('@@ARCHIVE@@')
        tool=(ROOT/'reports/Inspection.html').read_text(encoding='utf8')
        assert tool.startswith(before) and tool.endswith(after)
        package=json.loads(tool[len(before):-len(after)])
        assert package['sources']==load['tables'] and len(package['cases'])==2
        assert len(package['groups'])==15 and package['groups']['ALL']['n']==4502
        for group in package['groups'].values():
            assert len(group['caps'])==5 and all(len(x)==65 for x in group['caps'])
        report['inspection_view']={name:sha(name) for name in ('reports/Inspection.html','code/inspection_view.py','code/inspection_view.html','code/inspection_view_test.py')}
        f='results/audit/negative/nearest/'
        for entry in ('design','algorithm','inventory','resolution'):
            for file,h in read(f+entry+'.json')['files'].items():same(file,h)
        validated=read(f+'verified.json')
        same('code/nearest_verify.py',validated['verifier'])
        same(f+'io_replay.json',validated['io'])
        same(f+'inventory.json',validated['inventory'])
        receipt=read(f+'io_replay.json')
        same('code/nearest_replay.py',receipt['check'])
        same(f+'inventory.json',receipt['archive'])
        same(f+'algorithm.json',receipt['seal'])
        book=read(f+'inventory.json')
        assert book['seal']==receipt['seal'] and receipt['unchanged']==book['files']
        from nearest_count import verify as recount
        tests=recount()
        assert tests['exhaustive']==5242880 and tests['valid']==1713185
        assert validated['exhaustive']==250 and len(validated['residuals'])==6
        note=read(f+'count_note.json')
        assert note['residuals']==validated['residuals'] and note['exhaustive']==tests['exhaustive']
        report['nearest_recount']=dict(counts=tests,receipt=sha(f+'count_note.json'))
        assert validated['verified_pixels']==book['counts']['samples']==478335
        assert validated['verified_candidates']==book['counts']['all']['candidates']==2853
        solved=read(f+'resolution.json')['results']
        assert solved==dict(six=15,all=63,searched=5,added=18)
        report['nearest_only']=dict(bounds=book['counts'],maxima=solved)
        rf=f+'rooted/'
        for k in ('plan','freeze','completion/seal'):
            for path,d in read(rf+k+'.json')['files'].items():same(path,d)
        bounded=read(rf+'verified.json')
        for part in ('files','only_large'):
            for path,d in bounded[part].items():same(path,d)
        assert bounded['counts']['exact']==21416 and bounded['counts']['other_wrong']==96
        cert=read(rf+'completion/certificate.json')
        for path,d in cert['files'].items():same(path,d)
        for panel in ('original','extra'):
            for s in SEEDS:
                item=read(rf+'completion/'+panel+'_'+str(s)+'.json')
                same(rf+'completion/seal.json',item['seal'])
                for path,d in item['files'].items():same(path,d)
        counts=cert['counts']
        assert counts['replayed']==21537 and counts['limited']==121 and counts['more_coverage']==0
        assert counts['recovered']==63 and counts['six']==15 and counts['other_wrong']==96
        report['rooted']=dict(full=counts,first_pass=bounded['counts'],overlay_paths=cert['path_overlay_rows'])
        for name,h in read('results/audit/negative/relay.json')['raw'].items():same(name,h)
    path='results/audit/completeness.json'
    if a.verify or (ROOT/path).is_file():assert report==read(path),'Release inventory differs from saved audit.'
    else:(ROOT/path).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Release matrix reconciled')
if __name__=='__main__':main()
