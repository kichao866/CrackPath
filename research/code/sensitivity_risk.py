"""No retraining. Evaluate the four fixed auxiliary-risk strengths present in the development grid.
Use only frozen predictions and graph features generated before the retrospective scoring stage.
"""
from common import *
from operation_review import labels,edited
from protocol import RUN_ROOT,PROTOCOL
from budgets import main_folder
from predictions import Reader
from raw import Output,evaluate_rows
from policy import choose
from learn import load_heads
from concurrent.futures import ProcessPoolExecutor
import sys,pandas as pd,torch,cv2
DEST=Path('results/risk_sweep')
POLICIES={'crackpath':0.,'risk025':.25,'risk065':.65,'risk125':1.25}
META=Path('runs/crackpath2/risk_plan.json')
def freeze():
    assert not (RUN_ROOT/'release.json').exists()
    assert not any(Path('results/main').glob('*/*/complete.json'))
    cfg=read_json(RUN_ROOT/'search.json');assert cfg['safety']==0.
    records=[]
    for name,value in POLICIES.items():
        c=dict(cfg,safety=value)
        row=next(r for r in read_json(RUN_ROOT/'grid.json') if r['params']==c)
        for s in SEEDS:
            for split in ['val','dev']:
                with np.load(RUN_ROOT/str(s)/('cal_'+split+'.npz')) as z:
                    a=z['actions'][:,0];b=z['actions'][:,1+row['key']]
                    d=b-a
                    records.append(dict(seed=s,method=name,safety=value,key=row['key'],split=split,
                        delta_U=d[:,0].mean(),delta_iou=d[:,1].mean(),delta_dice=d[:,2].mean(),
                        delta_connected=d[a[:,3]>=0,3].mean(),delta_false_link=d[a[:,4]>=0,4].mean(),
                        fraction_edited=(z['choices'][:,row['key']]!=0).mean()))
    t=pd.DataFrame(records)
    t.to_csv('results/development_report/risk_sweep.csv',index=False)
    print(t.groupby(['method','split'])[['delta_connected','delta_false_link','delta_iou','delta_U']].mean().round(6).to_string())
    content=dict(utc=time.strftime('%F %T',time.gmtime()),protocol=2,base=cfg,grid=POLICIES,
                 purpose='Exploratory trade-off between preserving foreground overlap and reconnecting routes. No post-test calibration.',
                 file_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if META.exists():assert read_json(META)['grid']==POLICIES
    else:write_json(META,content)
@torch.inference_mode()
def predict(d,seed):
    torch.set_num_threads(1)
    cfg=read_json(META)
    assert cfg['grid']==POLICIES and cfg['base']==read_json(RUN_ROOT/'search.json')
    head,_=load_heads(seed)
    bits=[]
    for i in range(0,len(d['n']),32):
        args={k:torch.from_numpy(d[k][i:i+32]) for k in ('x','edge','pair','n','e','sub')}
        z=head.encode(**{k:t for k,t in args.items() if k!='sub'})
        bits.append(torch.stack([choose(head,args,dict(cfg['base'],safety=value),z)[0] for value in POLICIES.values()],1).numpy())
    bits=np.concatenate(bits)
    diff=(bits[:,0]!=d['plan'][:,0])
    # Batched CPU arithmetic can alter close ties. Re-evaluate any discrepancy at the original batch size.
    for i in np.flatnonzero(diff):
        args={k:torch.from_numpy(d[k][i:i+1]) for k in ('x','edge','pair','n','e','sub')}
        bits[i]=[int(choose(head,args,dict(cfg['base'],safety=v))[0].item()) for v in POLICIES.values()]
    assert (bits[:,0]==d['plan'][:,0]).all()
    return bits,int(diff.sum())
def init(seed,offset):
    global READER,OFFSET,F
    READER=Reader(main_folder(seed));OFFSET=offset
    F=open(f'results/operations/{seed}/regions.zst','rb')
    cv2.setNumThreads(0)
def score(args):
    i,r,bits=args
    a=READER.read(r['id'],'bicubic')
    regions=labels(F,OFFSET,i)
    masks={'bicubic':a}
    info=dict(id=r['id'],ds=r['ds'],split=r['split'],group=r['group'],n_nodes=int(regions.max()),chosen_nodes=int(bits[0]).bit_count())
    for name,value in zip(POLICIES,bits):
        masks[name]=edited(a,regions,int(value))
        info['bits_'+name]=int(value)
    assert np.array_equal(masks['crackpath'],READER.read(r['id'],'crackpath'))
    x,y=read_pair(r)
    return evaluate_rows(r,x,y,masks,'bicubic',meta=info)
def run(seed):
    assert PROTOCOL==2 and (RUN_ROOT/'release.json').exists()
    dest=DEST/str(seed)
    if (dest/'complete.json').exists():return
    rows=select(['test','external'])
    with np.load(f'results/operations/{seed}/candidates.npz') as data:
        assert data['id'].tolist()==[r['id'] for r in rows]
        d={k:data[k] for k in ('x','edge','pair','n','e','sub','plan')}
        offset=data['offset']
    bits,redone=predict(d,seed)
    del d
    with Output(dest) as output,ProcessPoolExecutor(5,initializer=init,initargs=(seed,offset)) as pool:
        for i,v in enumerate(pool.map(score,zip(range(len(rows)),rows,bits),chunksize=5)):
            output.write(v)
            if i%500==0:print(seed,i,len(rows),round(space(10.),2),flush=True)
        assert output.count==len(rows)
        output.finish(dict(seed=seed,policies=POLICIES,recomputed_at_batch1=redone,exploratory=True))
def analyse():
    from analysis_tables import load,write,formal_pvalues,pair_frame,from_df,summarise
    x=load(DEST)
    summarise(list(from_df(x,'risk_sweep')),'risk_sweep')
    pairs=[]
    for name in list(POLICIES)[1:]:
        pairs.extend(pair_frame(x,name,['crackpath','bicubic'],'risk_sweep'))
    write(formal_pvalues(pairs),'paired_risk_sweep')
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='freeze':freeze()
        elif cmd=='analyse':analyse()
        elif cmd=='batch':
            for s in (3407,42,2026):
                while not Path(f'results/iso_topology/{s}/complete.json').exists():time.sleep(30)
                run(s)
            analyse()
        else:run(int(cmd))
