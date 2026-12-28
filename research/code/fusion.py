"""Supervised late fusion of a pair of probability maps, fitted and selected only on source splits."""
from common import *
import cv2,torch,sys,torch.nn.functional as F
from torch import nn
from paired import directory,unpack,cachekey
from networks import bcedice
from concurrent.futures import ThreadPoolExecutor
class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(5,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,1,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,probs):
        p,q=(probs.float()/255).chunk(2,dim=1)
        feat=torch.cat([p,q,q-p,p*(1-p),q*(1-q)],dim=1)
        return self.net(feat).float()+torch.logit(p,eps=.002)
def load(seed,device='cpu'):
    blob=torch.load(Path('runs/fusion')/str(seed)/'best.pt',weights_only=True,map_location='cpu')
    model=Fusion();model.load_state_dict(blob['model'])
    return model.eval().to(device),blob['thr']
def data(seed,split):
    d=directory('segformer',seed)
    def pair(r):
        p,q,*_=unpack(d/cachekey(r))
        _,y=read_pair(r)
        return np.stack([p,q]),y[None]
    with ThreadPoolExecutor(4) as pool:
        v=list(pool.map(pair,select(split)))
    return torch.utils.data.DataLoader(v,batch_size=4,shuffle=split=='train',pin_memory=True,num_workers=2,persistent_workers=True)
def fit(seed):
    path=Path('runs/fusion')/str(seed);path.mkdir(parents=True,exist_ok=True)
    if (path/'done.json').exists():return
    torch_setup(seed,.13)
    net=Fusion().to('cuda',memory_format=torch.channels_last)
    train=data(seed,'train');valid=data(seed,'val')
    epochs=10
    opt=torch.optim.AdamW(net.parameters(),lr=6e-4,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=6e-5)
    best=-1.
    write_json(path/'config.json',dict(seed=seed,bs=4,accumulation=4,input=512,epochs=epochs,optimizer='AdamW',lr=.0006,amp='bf16',input_channels=['P_bicubic','P_real']))
    for e in range(epochs):
        t=time.monotonic();losses=0;net.train()
        for i,(x,y) in enumerate(train):
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True).float()
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x)
            loss=bcedice(z,y)
            (loss/min(4,len(train)-i//4*4)).backward()
            if i%4==3 or i+1==len(train):
                opt.step();opt.zero_grad(set_to_none=True)
            losses+=loss.detach()
        scheduler.step();net.eval()
        hist=torch.zeros(512,device='cuda',dtype=torch.float64)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for x,y in valid:
                pred=net(x.cuda()).float().sigmoid()
                idx=(pred*255).round().long()+256*y.cuda().long()
                hist+=torch.bincount(idx.flatten(),minlength=512)
        a,b=hist.cpu().numpy().reshape(2,-1)
        tp=b[::-1].cumsum()[::-1];fp=a[::-1].cumsum()[::-1]
        iou=tp/(fp+b.sum());cut=int(np.argmax(iou[1:]))+1
        stats=dict(epoch=e+1,loss=losses.item()/len(train),val_iou=float(iou[cut]),thr=cut,elapsed=time.monotonic()-t)
        record(path/'epochs.jsonl',**stats)
        if iou[cut]>best:
            best=float(iou[cut]);save_weights(path/'best.pt',net,seed=seed,**stats)
    write_json(path/'done.json',dict(best=best))
if __name__=='__main__':fit(int(sys.argv[1]))
