"""One 128x128 observation, 512x512 binary output. Uses the graph and both forward passes.
This is the supplementary count-constrained experiment, full restoration only.
"""
from pathlib import Path
CALLER=Path.cwd()
from common import *
from exchange import deploy
from exchange_test import components,preservation
from infer import Engine,save_png,digest_file
from protocol import PROTOCOL
import cv2,torch,argparse

def single(engine,lr):
    if lr.shape!=(128,128,3) or lr.dtype!=np.uint8:raise ValueError('Input must be 128 x 128 RGB')
    with torch.inference_mode():
        p,f=engine.segment(up(lr)[None])
        q,h=engine.segment(lr[None],True)
        m,detail=deploy(engine.graph,p[0],q[0],f[0],h[0],lr,engine.thr)
    a=np.uint8(p[0]>=engine.thr)
    assert preservation(components(a),components(m))
    assert int(m.sum())-int(a.sum())==detail['signed_area']
    return dict(bicubic=a,real=np.uint8(q[0]>=engine.thr),exchange=m),detail

def main():
    assert PROTOCOL==2 and __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--seed',type=int,choices=SEEDS,default=42)
    p.add_argument('--prepare-x4',action='store_true',help='Standardize an HR sample to 512x512, then reduce to 128x128 by area.')
    args=p.parse_args()
    path=(CALLER/args.input).resolve(strict=True)
    out=(CALLER/args.output).resolve()
    if out.exists():raise FileExistsError('Choose a fresh output directory')
    b=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if b is None:raise ValueError('Unreadable image')
    x=cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
    if args.prepare_x4:
        x=cv2.resize(x,(512,512),interpolation=cv2.INTER_AREA if min(x.shape[:2])>=512 else cv2.INTER_CUBIC)
        x=degrade(x,'single')
    if x.shape[:2]!=(128,128):raise ValueError('Supply a 128x128 observation or use --prepare-x4 on a source photograph')
    if args.device=='cuda':torch_setup(args.seed,.16)
    engine=Engine(args.seed,bs=1,workers=2,device=args.device)
    try:
        results,info=single(engine,x)
        assert engine.events==[1]
        out.mkdir(parents=True)
        for k,y in results.items():save_png(out/(k+'.png'),y*255)
        info.update(seed=args.seed,device=args.device,input_sha256=digest_file(path),input_shape=list(b.shape),
            generated_observation=args.prepare_x4,threshold=engine.thr,sr_calls=len(engine.events),partition_verified=True,
            weights={k:digest_file(k) for k in engine.sources if k.endswith('joint.pt') or 'segformer/' in k or k.endswith('.pth')},
            purpose='Prediction only. The shared-foreground relation is checked. True change in errors is unknown.')
        write_json(out/'decision.json',info)
        print(info['bits'],info['predicted_margin'],info['signed_area'])
    finally:engine.close()
if __name__=='__main__':main()
