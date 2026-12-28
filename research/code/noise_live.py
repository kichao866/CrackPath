"""Blind choice of restored or original graph output, conditional on the unchanged recovery policy.
Run python code/noise_live.py photo.png pred --budget 50 --grid native. Experimental.
"""
from pathlib import Path
CALLER=Path.cwd()
from noise_gate import *
import torch,tempfile,argparse,collections
from infer import Engine,process,ticks
from predictions import Reader
class NoiseEngine(Engine):
    def __init__(self,seed,bs,device,cut=None):
        if cut is None:
            gate=read_json(WEIGHT);cut=gate['cut_ticks']
            assert sha(SEAL)==gate['seal'] and sha('code/noise_gate.py')==read_json(SEAL)['hashes']['code/noise_gate.py']
        super().__init__(seed,bs,'primary',device)
        self.cut=int(cut);self.route_rows=[]
        self.sources.extend([str(WEIGHT),str(SEAL)])
    @torch.inference_mode()
    def edit(self,lr,p0,f0,p1,f1,idx):
        # Preserve execution of the graph and its candidate set for all restored tiles.
        # Replace its score map only when the pre-restoration input passed the switch.
        merged,bits=super().edit(lr,p0,f0,p1,f1,idx)
        for i,j in enumerate(idx):
            if self.gate_on[j]:
                merged[j]=p1[i]
                bits[i]=0
        return merged,bits
    def cohort(self,lr,count,selector,sequence):
        scores=[noise_ticks(t) for t in lr];self.gate_on=[s>=self.cut for s in scores]
        base,final,flags,stats=super().cohort(lr,count,selector,sequence)
        for i,score in enumerate(scores):
            source=('real' if self.gate_on[i] else 'crackpath') if i in flags else 'bicubic'
            self.route_rows.append(dict(tile=len(self.route_rows),cohort=sequence,noise_ticks=score,threshold=self.cut,
                selected=int(i in flags),source=source))
        return base,final,flags,stats
def save(engine,image,grid,budget,selector,group,target):
    if target.exists():raise FileExistsError(target)
    target.parent.mkdir(exist_ok=True,parents=True)
    required=image.shape[0]*image.shape[1]*(16 if grid=='x4' else 1)*6+2**20
    if shutil.disk_usage(target.parent).free<required:raise OSError('Insufficient space for outputs')
    engine.route_rows.clear()
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='cp_tile_') as t:
        dest=Path(t)/'result'
        info=process(engine,image,grid,budget,selector,group,dest)
        counts=collections.Counter(r['source'] for r in engine.route_rows)
        assert counts['crackpath']+counts['real']==info['observed_sr_images']==info['restored_tiles']
        assert counts['bicubic']+info['restored_tiles']==len(engine.route_rows)==info['tiles']
        with (dest/'routes.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(engine.route_rows[0]))
            w.writeheader();w.writerows(engine.route_rows)
        info.update(variant='noise_route',input_rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),noise_cut_ticks=engine.cut,
            sources_used=dict(counts),models={p:sha(p) for p in engine.sources},output_sha256={p.name:sha(p) for p in dest.iterdir()},
            note='Experimental. The high-frequency switch is only applied to already restored tiles. Use routes.csv for the source.')
        write_json(dest/'summary.json',info)
        if target.exists():raise FileExistsError(target)
        dest.rename(target)
        return info
def replay(seed,device='cuda'):
    from grid_eval import location
    from noise_shift import records
    cut=load_gate();torch_setup(seed,.18)
    engine=NoiseEngine(seed,8,device);checks=[]
    try:
        for mode in ['plain','noise','compound',*MODES_EXTRA]:
            challenge=mode in MODES_EXTRA
            folder=ROOT_OUT/mode/str(seed) if challenge else location(4,mode,seed)
            rows=records(False)[:32] if challenge else (records(True) if mode=='plain' else select(['test','external'])[:32])
            lr=np.stack([(extra if challenge else lambda x,u,k:degrade(x,u,4,k))(photo(r),r['id'],mode) for r in rows])
            with Reader(folder) as reader:
                for quota,selector in [(100,'budget'),(50,'budget'),(50,'direct_gain'),(0,'direct_gain')]:
                    engine.route_rows.clear()
                    first,both,plans,meta=engine.cohort(lr,ticks(len(rows),quota),selector,0)
                    assert len(plans)==meta['observed_sr_images']==ticks(len(rows),quota)
                    count=collections.Counter();bdelta=delta=0
                    for i,r in enumerate(rows):
                        uid=r['id']
                        target=route(lr[i],cut) if i in plans else 'bicubic'
                        assert engine.route_rows[i]['source']==target
                        before=reader.read(uid,'bicubic')
                        want=reader.read(uid,target)
                        bdelta+=int((before!=(first[i]>=engine.thr)).sum())
                        delta+=int((want!=(both[i]>=engine.thr)).sum())
                        count[target]+=1
                    audit=dict(seed=seed,mode=mode,images=len(rows),ids=[r['id'] for r in rows],quota=quota,selector=selector,
                        chosen=sorted(plans),counts=dict(count),base_pixels_changed=bdelta,final_pixels_changed=delta)
                    checks.append(audit)
                    print('replayed',seed,mode,quota,selector,len(plans),bdelta,delta,flush=True)
                    assert bdelta==delta==0,audit
    finally:engine.close()
    counts=collections.Counter()
    for r in checks:counts.update(r['counts'])
    assert all(counts[k]>0 for k in ('real','crackpath','bicubic'))
    write_json('results/audit/noise_live_'+str(seed)+'.json',dict(measured=checks,totals=dict(counts),
        programs={p:sha(p) for p in ['code/noise_live.py','code/noise_gate.py','code/infer.py','code/deployment.py',str(WEIGHT)]}))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',nargs='?',type=Path);p.add_argument('output',nargs='?',type=Path)
    p.add_argument('--seed',type=int,choices=SEEDS,default=42)
    p.add_argument('--batch',type=int,default=8,choices=[1,2,4,8])
    p.add_argument('--cohort',type=int,default=32)
    p.add_argument('--grid',choices=['native','x4','simulate'],default='native')
    p.add_argument('--selector',choices=RULE['rankings'],default='budget')
    p.add_argument('--budget',type=int,default=50)
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    p.add_argument('--replay',action='store_true')
    a=p.parse_args()
    if a.replay:
        if a.input or a.output:p.error('Replay uses the archived reference set.')
        return replay(a.seed)
    if not a.input or not a.output or not 0<=a.budget<=100 or a.cohort<0:p.error('Supply input, a new output path, budget 0..100, cohort >= 0.')
    src=(CALLER/a.input).resolve();target=(CALLER/a.output).resolve()
    if target.exists():raise FileExistsError(target)
    img=cv2.imdecode(np.fromfile(src,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:raise ValueError('Could not decode input image')
    x=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda':torch_setup(a.seed,.18)
    engine=NoiseEngine(a.seed,a.batch,device)
    try:print(json.dumps(save(engine,x,a.grid,a.budget,a.selector,a.cohort,target)))
    finally:engine.close()
if __name__=='__main__':main()
