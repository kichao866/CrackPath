"""Matched paired specialists. Prepare fitting and development views without loading held-out images."""
from multi_train import ROOT_M,ORDER,FITS,ARMS,folder,freeze,now,fingerprint,MANIFEST
from common import *
from protocol import PROTOCOL
from branch_data import transfer_lut
from networks import checkpoint
from paired import encode,pack,unpack,cachekey,directory
from restore import restore_model,restore_rgb
from examples import one,collate
from learn import stage,BudgetNet,gain_labels,create,load_heads
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import sys,torch,cv2,gzip,csv
EXPOSURES=['native','multi']
PARTS=['fit','test','confirm']
def data_folder(ex,s):return ROOT_M/'graphs'/ex/str(s)
def cache_path(ex,s):return Path('cache/multiscale')/ex/str(s)
def graph_lock():
    plan=freeze()
    src=['multi_graph.py','branch_data.py','paired.py','examples.py','metrics.py','operations.py','learn.py','crackpath.py']
    obj=dict(plan=plan,protocol=PROTOCOL,code={k:fingerprint(Path('code')/k) for k in src},
        costs={str(s):fingerprint(directory('segformer',s)/'cost_ms.json') for s in ORDER},
        text='Match 18,12,6 graph, gate, joint steps. Train independent direct predictor for 12 epochs at fixed graph. Select by primary validation loss criterion. Use the same per-image measured cost targets since the two networks have identical compute.')
    where=ROOT_M/'graph_plan.json'
    if where.exists():
        saved=read_json(where);saved.pop('locked_utc');assert saved==obj
    else:
        assert not any((ROOT_M/'graphs').glob('*/*/graph.pt'))
        write_json(where,dict(locked_utc=now(),**obj))
    return fingerprint(where)
def stages(part):
    if part=='confirm':
        groups=read_json(MANIFEST)
        return [[(r,True) for r in groups]]
    rows=select(['val','dev','test','external'])
    # Hold the batch shape and its within-batch index constant for the reference FT model.
    pool=[(r,(r['split'] in ('val','dev'))==(part=='fit')) for r in rows]
    return ([[(r,True) for r in select('train')]] if part=='fit' else [])+[pool]
def pair_input(t):
    r,active,new=t
    if not active:return None,None
    x,_=read_pair(r)
    a=degrade(x,r['id'])
    if new:return up(a),a
    b=cv2.cvtColor(cv2.imread('cache/sr/real/'+r['id']+'.png'),cv2.COLOR_BGR2RGB)
    return up(a),b
def get_model(ex,arm,s,trial):
    base=folder(ex+'_'+arm,s) if not trial else (Path('runs/segformer')/str(s) if arm=='bi' else folder('native_sr',s))
    assert (base/'done.json').is_file()
    net,m=checkpoint('segformer',s,run=base)
    return net.to(memory_format=torch.channels_last),m,fingerprint(base/'best.pt')
@torch.inference_mode()
def build_pairs(ex,s,part,trial=False):
    assert ex in EXPOSURES and part in PARTS
    assert not trial or part=='fit'
    if not trial:
        if part!='fit':
            from multi_eval import seal
            seal()
        plan=graph_lock()
    else:plan='trial'
    torch_setup(s,.16)
    base=(Path('tmp/multi_graph')/str(s)) if trial else cache_path(ex,s)
    base.mkdir(parents=True,exist_ok=True)
    net_a,a,ha=get_model(ex,'bi',s,trial);net_b,b,hb=get_model(ex,'sr',s,trial)
    lut=transfer_lut(a['thr'],b['thr'])
    info=dict(plan=plan,seed=s,exposure=ex,thr=a['thr'],post_threshold=b['thr'],epoch=a['epoch'],post_epoch=b['epoch'],
        scale=4,mode='plain',restore='real',checkpoint=ha,second=hb,mapping=lut.tolist(),bs=8)
    if (base/'meta.json').is_file() and not trial:assert info==read_json(base/'meta.json')
    else:write_json(base/'meta.json',info)
    ext=part=='confirm'
    sr=restore_model('real') if ext else None
    work=stages(part)
    if trial:work=[[(r,True) for r,keep in stream if keep][:64] for stream in work]
    t=time.monotonic();n=0
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as writer:
        tasks=[]
        for rows in work:
            for i in range(0,len(rows),128):
                block=rows[i:i+128]
                if not any(k and (trial or not (base/cachekey(r)).exists()) for r,k in block):continue
                space(11)
                inp=pool.map(pair_input,[(r,k,ext) for r,k in block])
                for j in range(0,len(block),8):
                    group=block[j:j+8]
                    data=[next(inp) for _ in group]
                    if not any(k for r,k in group):continue
                    exemplar=next(q for q in data if q[0] is not None)
                    x,y=zip(*(q if q[0] is not None else exemplar for q in data))
                    x=torch.as_tensor(np.stack(x),device='cuda')
                    y=torch.as_tensor(np.stack(y),device='cuda')
                    if ext:y=restore_rgb(sr,'real',y)
                    p,f=encode(net_a,x);q,h=encode(net_b,y)
                    p,q,f,h=[v.cpu().numpy() for v in (p,q,f,h)]
                    for pos,(r,active) in enumerate(group):
                        if not active:continue
                        u=base/cachekey(r)
                        mapped=lut[q[pos]]
                        assert np.array_equal(mapped>=a['thr'],q[pos]>=b['thr'])
                        if not trial and u.exists():continue
                        tasks.append(writer.submit(pack,u,p[pos],mapped,f[pos],h[pos]))
                        if len(tasks)>20:tasks.pop(0).result()
                        n+=1
                if i%640==0:print('pair',ex,s,part,n,round(time.monotonic()-t,2),flush=True)
        for w in tasks:w.result()
    assert all((base/cachekey(r)).is_file() for rows in work for r,k in rows if k)
    if not trial:
        output=data_folder(ex,s)/'paired_meta.json'
        if output.exists():assert read_json(output)==info
        else:write_json(output,info)
    print('paired',ex,s,part,n,flush=True)
def prepare(ex,s,trial=False):
    if not trial:graph_lock()
    base=(Path('tmp/multi_graph')/str(s)) if trial else cache_path(ex,s)
    dest=base/'labels' if trial else data_folder(ex,s)
    dest.mkdir(exist_ok=True,parents=True)
    cfg=read_json(base/'meta.json')
    cost=read_json(directory('segformer',s)/'cost_ms.json')
    for split in ['train','val','dev']:
        if not trial and (dest/(split+'.npz')).exists():continue
        if trial and split=='dev':continue
        rows=select(split)
        if trial:rows=[r for r in rows if (base/cachekey(r)).exists()][:48]
        assert len(rows)>0
        t=time.monotonic()
        files=dest/(split+'_paths.csv.gz');temp=dest/(split+'.gz.part')
        seq=[];paths=0;size=len(rows)
        with ProcessPoolExecutor(5) as pool,gzip.open(temp,'wt',compresslevel=4) as f:
            w=csv.writer(f);w.writerow('image path_id start_index end_index length negative state max_gap_before max_gap_after'.split())
            for j,(g,p) in enumerate(pool.map(one,[(r,base,cfg,cost[r['id']]) for r in rows],chunksize=5)):
                seq.append(g);w.writerows(p);paths+=len(p)
                if j%500==499:print('labels',ex,s,split,j+1,size,round(time.monotonic()-t,2),flush=True)
        temp.replace(files)
        data=collate(seq)
        assert len(seq)==len(rows) and int(data['state_counts'].sum())==paths
        np.savez_compressed(dest/'examples.part.npz',id=np.array([r['id'] for r in rows]),**data)
        write_json(dest/(split+'_info.json'),dict(n=len(rows),paths=paths,seconds=time.monotonic()-t,nodes=int(data['n'].sum()),
                  edges=int(data['e'].sum()),sets=int(data['s'].sum()),positive=int((data['inter']>1.e-5).sum()),negative=int((data['inter']< -1.e-5).sum()),
                  transitions=data['state_counts'].sum(0).tolist()))
        (dest/'examples.part.npz').replace(dest/(split+'.npz'))
        print('prepared',ex,s,split,len(rows),paths,flush=True)
def dataset(dest,split,trial):
    with np.load(dest/(split+'.npz')) as obj:
        if not trial:assert obj['id'].tolist()==[r['id'] for r in select(split)]
        return {k:torch.from_numpy(obj[k]).cuda() for k in obj if k!='id'}
def fit(ex,s,trial=False):
    if trial:dest=Path('tmp/multi_graph')/str(s)/'labels'
    else:dest=data_folder(ex,s)
    if not trial and (dest/'done.json').is_file():return
    stamp='trial' if trial else graph_lock()
    torch_setup(s,.14)
    train=dataset(dest,'train',trial);valid=dataset(dest,'val',trial)
    net=create('full').cuda();net.fit_norm(train)
    policy=BudgetNet().cuda();policy.fit_norm(train)
    lengths=(1,1,1,1) if trial else (18,12,6,12)
    cfg=dict(exposure=ex,seed=s,plan=stamp,stages=['graph','budget','joint','direct'],epochs=list(lengths),
        precision='AMP-bfloat16',batch_size=4,accumulation=4,optimizer='AdamW',lr=[.0006,.0006,.00015,.0006],protocol=PROTOCOL,
        n=len(train['n']),val=len(valid['n']),parameters=sum(p.numel() for p in net.parameters()),
        policy_parameters=sum(p.numel() for p in policy.parameters()))
    write_json(dest/'config.json',cfg)
    # Use the same initialization and the same validation rule as the released protocol.
    stage('graph',net,None,train,valid,dest,lengths[0])
    for g in (train,valid):g['gain']=gain_labels(net,g)
    stage('budget',net,policy,train,valid,dest,lengths[1])
    stage('joint',net,policy,train,valid,dest,lengths[2],lr=.00015)
    direct=BudgetNet(direct=True).cuda();direct.fit_norm(train)
    for g in (train,valid):g['gain']=gain_labels(net,g)
    stage('direct',net,direct,train,valid,dest,lengths[3])
    write_json(dest/'done.json',dict(ok=True,plan=stamp,finished=now(),
        weights={name:fingerprint(dest/(name+'.pt')) for name in cfg['stages']}))
def load(ex,s,trial=False):
    folder=Path('tmp/multi_graph')/str(s)/'labels' if trial else data_folder(ex,s)
    blob=torch.load(folder/'joint.pt',map_location='cpu',weights_only=True)
    other=torch.load(folder/'direct.pt',map_location='cpu',weights_only=True)
    net=create('full');gate=BudgetNet();direct=BudgetNet(direct=True)
    net.load_state_dict(blob['graph']);gate.load_state_dict(blob['policy']);direct.load_state_dict(other['policy'])
    return net.eval(),gate.eval(),direct.eval()
if __name__=='__main__':
    cmd,ex,num=sys.argv[1:4];s=int(num)
    assert s in ORDER and ex in EXPOSURES and PROTOCOL==2
    if cmd=='lock':print(graph_lock())
    elif cmd=='trialpairs':build_pairs(ex,s,'fit',True)
    elif cmd=='triallabels':prepare(ex,s,True)
    elif cmd=='trialfit':fit(ex,s,True)
    elif cmd=='labels':prepare(ex,s)
    elif cmd=='train':fit(ex,s)
    elif cmd in PARTS:build_pairs(ex,s,cmd)
    else:raise ValueError(cmd)
