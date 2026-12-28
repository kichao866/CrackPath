"""Mini training on DeepCrack training data only, including internal group holdout. No evaluation images."""
from common import *
import sys,torch,cv2
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights
sys.path.insert(0,'vendor/FACS')
from facs.model import FACSNet
from facs.losses import EdgeNetwork,SEMEDALoss,SoftCTSLoss,edge_cross_entropy,binary_distribution,semantic_edges
torch_setup(42,.49)
p=Path('data/raw/DeepCrack');test={i.stem.split('-')[0] for i in (p/'test_img').glob('*.jpg')}
rows=[dict(img=str(i),mask=str(p/'train_lab'/(i.stem+'.png')),id='DeepCrack_'+i.stem,group=i.stem.split('-')[0]) for i in sorted((p/'train_img').glob('*.jpg')) if i.stem.split('-')[0] not in test]
train=train_views([r for r in rows if digest(r['group'])%5!=0])
val=train_views([r for r in rows if digest(r['group'])%5==0])
loader=lambda v,aug:torch.utils.data.DataLoader(Data(v,aug),batch_size=4,shuffle=aug,num_workers=2,pin_memory=True,drop_last=aug)
edge=EdgeNetwork().cuda()
oe=torch.optim.AdamW(edge.parameters(),lr=.0006)
for epoch in range(3):
    for _,y in loader(train,True):
        y=y.cuda().float();z=edge(binary_distribution(y))
        loss=edge_cross_entropy(z,semantic_edges(y))
        oe.zero_grad(set_to_none=True);loss.backward();oe.step()
    print('SEMEDA',epoch,loss.item(),flush=True)
edge.eval().requires_grad_(False)
weights='IMAGENET1K_V2'
from memory import memory_facs
model=memory_facs(FACSNet(cnn_weights=weights)).cuda()
se=SEMEDALoss(edge,layer_weights=(0,1,0)).cuda()
ct=SoftCTSLoss(iterations=10).cuda()
enc=list(model.cnn_encoder.parameters())+list(model.mix_transformer.parameters())
ids={id(x) for x in enc}
opt=torch.optim.AdamW([dict(params=enc,lr=.00006),dict(params=[v for v in model.parameters() if id(v) not in ids],lr=.0006)],fused=True)
trainload=loader(train,True);valid=loader(val,False)
for epoch in range(10):
    start=time.monotonic(); model.train(); total=0;opt.zero_grad(set_to_none=True)
    for step,(x,y) in enumerate(trainload):
        x=input_tensor(x.cuda());y=y.cuda().float()
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(x)
        out=out.float()
        loss=.5*F.binary_cross_entropy_with_logits(out,y)+.25*ct(out,y)+.25*se(out,y)
        (loss/4).backward();total+=loss.detach()
        if step%4==3 or step==len(trainload)-1:
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();opt.zero_grad(set_to_none=True)
        if step%25==0:print(epoch,step,loss.item(),torch.cuda.max_memory_allocated()/1e9,flush=True)
    model.eval();tp=union=0
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for x,y in valid:
            pred=model(input_tensor(x.cuda()))>0;y=y.cuda().bool()
            tp+=(pred&y).sum();union+=(pred|y).sum()
    record('logs/pilot.jsonl',epoch=epoch+1,train=len(train),val=len(val),loss=total.item()/len(trainload),iou=(tp/union).item(),seconds=time.monotonic()-start,peakMB=int(torch.cuda.max_memory_allocated()/1e6))
    if Path('tmp/finish_pilot').exists():break
