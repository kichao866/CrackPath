"""Reconstruct checkpoint decisions directly from every exported epoch log.
The producer inspects metadata of tensor checkpoints on the CPU via --weights.
The review archive can reproduce the curves, selections and tables with --verify
using the Python standard library, even when the model binaries are absent.
"""
import argparse,collections,csv,hashlib,io,json,math,sys
from pathlib import Path

if not __debug__:raise RuntimeError('Run this audit without -O')
SEEDS=(42,3407,2026)
SEG={'segformer':'SegFormer-B0','unet':'U-Net','unetpp':'U-Net++','fpn':'FPN','deeplab':'DeepLabV3+',
     'cldice':'SegFormer + clDice','scnp':'SegFormer + SCNP','facs':'FACS-Net','geo':'CrackGeoFM',
     'upper_hr':'高分辨率参照','finetune':'恢复图微调'}
HEADS={'full':'完整模型','plain':'无图且无状态','no_graph':'去图网络','no_state':'去路径状态','no_I':'去交互监督','matched':'等参数替代'}
G={'graph':18,'budget':12,'joint':6,'direct':12}
NAMES={'segment':'分割','fusion':'融合','edge':'边缘预训练','graph':'图网络','budget':'预算决策','joint':'联合优化','direct':'直接收益','observed':'局部连通'}
Z={'appearance':'外观增强','gaps':'漏检加权','both':'外观与漏检'}
def read(f):return json.loads(f.read_text(encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while part:=f.read(8<<20):h.update(part)
    return h.hexdigest()
def spec(root):
    def item(group,title,path,lengths,kind='head',log='epochs.jsonl'):
        return group,title,path,lengths,kind,log
    for k,v in SEG.items():yield item('基础与参照',v,k+'/@',{'segment':6 if k=='finetune' else 16},'segment')
    yield item('基础与参照','FACS 边缘网络','facs/@',{'edge':5},'edge','edge.jsonl')
    yield item('基础与参照','学习式融合','fusion/@',{'fusion':10},'fusion')
    for k,v in HEADS.items():
        yield item('CrackPath 主实验',v,'crackpath2/@/'+k,{a:b for a,b in G.items() if a!='direct' or k=='full'})
    yield item('开发记录','初版模型','crackpath/@/full',dict(graph=14,budget=10,joint=5,direct=10))
    yield item('开发记录','预算重放试验','crackpath2/@/full/replay',dict(budget=5,direct=5))
    yield item('开发记录','扩展候选试验','extension/@/net',dict(graph=6))
    yield item('恢复分支与目标','专用分支预训练','branchstudy/@/prejoint',dict(graph=18,budget=12))
    for k,t in [('shared','共享'),('specialized','专用')]:
        for l,v in [('standard','常规目标'),('guard','风险目标')]:
            yield item('恢复分支与目标',t+' · '+v,'branchstudy/@/'+k+'_'+l,dict(joint=6),'branch')
    for k,t in [('plain','基础特征'),('local','局部特征')]:
        for l,v in [('score','单分数'),('counts','计数分解')]:
            yield item('局部连通',t+' · '+v,'observed/@/'+k+'_'+l,dict(observed=18),'observed','epochs.json')
    for k,t in [('native_bi','固定尺度 · 双三次'),('multi_bi','混合尺度 · 双三次'),('multi_sr','混合尺度 · 恢复图')]:
        yield item('多尺度',t,'multiscale/'+k+'/@',dict(segment=6),'segment')
    for k,t in [('native','固定尺度 · 图与决策'),('multi','混合尺度 · 图与决策')]:
        yield item('多尺度',t,'multiscale/graphs/'+k+'/@',G)
    for k,v in Z.items():yield item('漏检研究',v,'complement/'+k+'/@',dict(segment=6),'segment')
    for k,v in [('fixed','冻结恢复器'),('joint','联合更新恢复器')]:
        yield item('恢复器反向传播',v,'journal/'+k+'/@',dict(segment=6),'segment')
    for k,t in [('empty','其他区域关闭'),('quarter','其他区域以 25% 概率开启'),('half','其他区域以 50% 概率开启')]:
        yield item('组合背景下的收益监督',t,'background/@/'+k,dict(graph=18),'background')
    for k,v in [('skeleton','软骨架'),('centre','端点固定'),('nearest','最近匹配'),('transition','状态加权')]:
        yield item('跨阈值的路径损失',v,'integral/'+k+'/@',dict(segment=6),'segment')
    for arm,a in [('fixed','冻结恢复器'),('joint','联合恢复器')]:
        for mode,b in [('isolated','单独收益'),('context','组合背景')]:
            yield item('更换分支后的重训',a+' · '+b,'refit/@/'+arm+'/'+mode,
                       dict(graph=18,budget=12,joint=6),'head','records.jsonl')
    for fold in range(3):
        yield item('按原图分组的交叉拟合','基础网络 · 留出第 '+str(fold+1)+' 折',f'cross/source{fold}/@',dict(segment=16),'segment')
    for arm,a in [('full','全量训练'),('seen','见过该组'),('held','留出该组')]:
        for mode,b in [('isolated','单独收益'),('context','组合背景')]:
            yield item('按原图分组的交叉拟合',a+' · '+b,'cross/heads/@/'+arm+'/'+mode,
                       dict(graph=18,budget=12,joint=6),'head','records.jsonl')
    choice=root/'runs/complement/choice.json'
    if choice.exists():
        arm=read(choice)['choice']
        yield item('漏检研究',Z[arm]+' · 图与决策','complement/graphs/'+arm+'/@',G)

def stable_text(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def csv_bytes(values):
    buf=io.StringIO(newline='')
    cols=list(dict.fromkeys(k for v in values for k in v))
    w=csv.DictWriter(buf,fieldnames=cols,lineterminator='\n')
    w.writeheader()
    for v in values:w.writerow(v)
    return buf.getvalue().encode('utf-8-sig')

def fields(kind,st,x):
    z={}
    if kind=='branch':
        a,b=x['train'],x['val']
        assert len(a)==len(b)==4 and x['loss'] in ('standard','guard')
        z.update(train_loss=a[0]+(a[1] if x['loss']=='guard' else 0.),val_loss=b[0]+(b[1] if x['loss']=='guard' else 0.),
                 val_main=b[0],val_guard=b[1],mean_actual=b[2],risk_gain=b[3])
    else:
        z['train_loss']=x.get('train_loss',x.get('loss'))
        for k in ('val_iou','val_iou50','thr','val_tp','val_fp','val_fn','val_loss','mean_actual','positive_fraction',
                  'half_actual','candidate_gain','region_weighted_mae'):
            if k in x:z[k]=x[k]
    if kind=='background':
        for k in ('node','edge','state','impact'):z[k]=x[k]
        assert math.isclose(z['train_loss'],z['node']+.65*z['edge']+.27*z['state']+z['impact'],rel_tol=3.e-6)
    if 'seconds' in x:z['seconds']=x['seconds']
    elif 'elapsed' in x:z['seconds']=x['elapsed']
    if 'lr' in x:
        if isinstance(x['lr'],list):
            assert len(x['lr']) in [2,3]
            z['lr_encoder'],z['lr_decoder']=x['lr'][:2]
            if len(x['lr'])==3:z['lr_sr']=x['lr'][2]
        else:z['lr']=x['lr']
    for k in ('train_seconds','peakMB','peak_mib','seg_loss','restoration_loss','structure_loss','val_rgb_psnr','val_rgb_mae'):
        if k in x:z[k]=x[k]
    if kind=='segment':
        t,p,n=(x['val_'+k] for k in ('tp','fp','fn'))
        assert 13<=z['thr']<=243 and t+p+n>0 and 0<=min(t,p,n)
        assert abs(z['val_iou']-t/(t+p+n))<1e-13
        assert z['val_iou']+1.e-13>=z['val_iou50']
        z['gain_vs_128']=z['val_iou']-z['val_iou50']
    if kind in ('fusion','segment'):
        assert 0<=z['val_iou']<=1 and 1<=z['thr']<=255
        z['criterion']=z['val_iou']
    if kind=='head':
        z['criterion']=z['val_loss']-(3.5*z['mean_actual'] if st in ('graph','joint') else 0.)-2*z.get('half_actual',0.)
    for k,v in z.items():
        assert type(v) in (int,float) and math.isfinite(v),(st,k,v)
    if 'seconds' in z:assert z['seconds']>0
    return z

def select(kind,st,records,done):
    vals=[fields(kind,st,x) for x in records]
    assert [x['epoch'] for x in records]==list(range(1,len(records)+1))
    rule='min' if kind=='head' else 'max' if kind in ('segment','fusion') else 'fixed'
    chosen=0
    for i,v in enumerate(vals):
        if rule=='fixed' or (rule=='max' and v['criterion']>vals[chosen]['criterion']) or (rule=='min' and v['criterion']<vals[chosen]['criterion']):chosen=i
        if kind=='head':assert chosen+1==records[i]['best_epoch'],(st,i,chosen)
    if rule=='max':assert done['best']==vals[chosen]['val_iou']
    if kind=='segment':
        assert done['best_epoch']==chosen+1 and done['epochs']==len(records)
        assert len(set(z['val_tp']+z['val_fn'] for z in vals))==1
    if kind in ('observed','background'):assert done['epoch']==chosen+1
    return rule,chosen,vals

def weight_read(path,kind,selected,epoch,seed):
    import torch
    obj=torch.load(path,map_location='meta',weights_only=True)
    assert isinstance(obj,dict)
    checks=[]
    if kind=='edge':
        assert 'model' in obj and obj['model'] and 'epoch' not in obj
        checks=['model_only']
    else:
        assert obj['epoch']==epoch
        checks=['epoch']
        if kind in ('segment','fusion','observed','background'):
            assert obj['seed']==seed and obj['model']
            checks.append('seed')
        if kind in ('segment','fusion'):
            for k in ('val_iou','thr')+(('val_iou50','val_tp','val_fp','val_fn') if kind=='segment' else ('loss','elapsed')):
                assert obj[k]==selected[k],(path,k)
                checks.append(k)
        if kind=='head':
            assert obj['stats'] and 'val_loss' in obj['stats']
            for k,v in sorted(obj['stats'].items()):
                assert v==selected[k],(path,k)
                checks.append(k)
    return dict(sha256=sha(path),checks=checks)
def run(a):
    root=a.root.resolve()
    if a.weights:
        import torch
        torch.set_num_threads(1)
    out=a.out if a.out else root/'reports'
    if a.preview:assert a.out and a.out.resolve()!=(root/'reports').resolve() and not a.verify
    if not a.verify and not a.preview:assert a.weights,'The producer must compare checkpoints with --weights'
    logs={};weights={};epochs=[];stages=[];families=[]
    for group,name,pattern,lengths,kind,log in spec(root):
        for stage in lengths:
            series=[]
            for seed in SEEDS:
                d=root/'runs'/pattern.replace('@',str(seed))
                log_file=d/log
                done_file=d/('completed.json' if kind=='observed' else 'done.json')
                if not done_file.exists() and a.preview:continue
                path=log_file.relative_to(root).as_posix()
                logs[path]=sha(log_file)
                done=read(done_file)
                data=read(log_file) if log.endswith('.json') else [json.loads(line) for line in log_file.read_text('utf8').splitlines()]
                assert collections.Counter(r.get('stage',stage) for r in data)==lengths,(path,lengths)
                rows=[x for x in data if x.get('stage',stage)==stage]
                rule,index,vals=select(kind,stage,rows,done)
                base=dict(group=group,method=name,family=pattern,stage=stage,seed=seed)
                opt=vals[index]
                key='best' if kind in ('fusion','segment') else 'final' if kind in ('observed','background') else stage
                binary=d/(key+'.pt')
                ref=binary.relative_to(root).as_posix()
                if a.weights:
                    proof=weight_read(binary,kind,rows[index],index+1,seed)
                    if kind in ['observed','branch']:assert proof['sha256']==done['sha' if kind=='observed' else 'joint']
                    if kind=='background':assert proof['sha256']==done['weights'] and logs[path]==done['curve']
                    weights[ref]=dict(log=path,log_sha256=logs[path],stage=stage,seed=seed,kept=index+1,**proof)
                duration=sum(v['seconds'] for v in vals) if all('seconds' in v for v in vals) else None
                item=dict(**base,criterion_rule=rule,n=len(vals),kept=index+1,at_end=int(index+1==len(vals)),
                          kept_criterion=opt.get('criterion'),final_criterion=vals[-1].get('criterion'),
                          kept_iou=opt.get('val_iou'),final_iou=vals[-1].get('val_iou'),kept_thr=opt.get('thr'),
                          total_epoch_seconds=duration,log=path,log_sha256=logs[path],weights=ref)
                stages.append(item)
                for j,row in enumerate(vals):epochs.append(dict(**base,epoch=j+1,kept=int(j==index),**row))
                series.append(dict(seed=seed,idx=index,log=path,weight=ref,values=vals))
            if series:families.append(dict(group=group,name=name,stage=stage,label=NAMES[stage],mode=kind,rule=rule,series=series))
    counts=dict(logs=len(logs),panels=len(families),fits=len(stages),epochs=len(epochs),
                segment_epochs=sum(1 for e in epochs if e['family'].split('/')[0] in SEG and e['stage']=='segment'),
                fixed=sum(s['criterion_rule']=='fixed' for s in stages),has_duration=sum(s['total_epoch_seconds'] is not None for s in stages))
    if not a.preview:
        assert counts==dict(logs=186,panels=109,fits=327,epochs=3804,segment_epochs=498,fixed=36,has_duration=324),counts
        actual={p.relative_to(root).as_posix() for filename in ('epochs.json','epochs.jsonl','edge.jsonl','records.jsonl') for p in (root/'runs').rglob(filename)}
        assert actual==set(logs),actual^set(logs)
    checkfile=out/'training_weights.json'
    if a.verify:
        original=read(checkfile)
        assert original['counts']==counts
        if a.weights:assert original['metadata']==weights
        weights=original['metadata']
        manifest=root/'MANIFEST.csv'
        inventory={}
        if manifest.exists():
            with manifest.open('r',encoding='utf-8-sig',newline='') as f:inventory={v['path']:v['sha256'] for v in csv.DictReader(f)}
        assert set(weights)=={x['weights'] for x in stages}
        for x in stages:
            p=x['weights'];meta=weights[p]
            assert all(meta[k]==x[k] for k in ('log','log_sha256','kept','seed','stage'))
            assert len(meta['sha256'])==64
            if x['stage']=='edge':assert meta['checks']==['model_only']
            else:assert 'epoch' in meta['checks']
            if p in inventory:assert inventory[p]==meta['sha256']
    if weights:assert len(weights)==len(stages)
    check=dict(counts=counts,metadata=weights)
    content={'training_weights.json':(json.dumps(check,indent=2,ensure_ascii=False)+'\n').encode('utf8'),
             'training_epochs.csv':csv_bytes(epochs),'training_stages.csv':csv_bytes(stages)}
    data=dict(counts=counts,panels=families,partial=a.preview,checked=bool(weights))
    template=Path(__file__).with_name('training_review.html')
    if template.is_file():
        markup=template.read_text(encoding='utf8')
        assert markup.count('__TRAINING_DATA__')==1
        content['Training.html']=markup.replace('__TRAINING_DATA__',stable_text(data).replace('<','\\u003c')).encode('utf8')
    else:assert a.preview
    if not a.verify:out.mkdir(exist_ok=True,parents=True)
    for name,b in content.items():
        if a.verify:assert (out/name).read_bytes()==b,name
        else:(out/name).write_bytes(b)
    print('Preview only' if a.preview else 'Verified' if a.verify else 'Built',counts)
    print('Checkpoint metadata',len(weights),'tables and documents',len(content))
    return check
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path)
    p.add_argument('--weights',action='store_true',help='Read every saved checkpoint on the meta device using PyTorch.')
    p.add_argument('--verify',action='store_true',help='Rebuild all tables and the training review in memory and check their bytes.')
    p.add_argument('--preview',action='store_true',help='Skip unfinished training and write a trial only to an explicit output directory.')
    run(p.parse_args())
