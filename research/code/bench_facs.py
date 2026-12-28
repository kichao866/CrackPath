"""Measure real batches of the auxiliary architecture, never writes learned parameters."""
from common import *
import torch,sys
from networks import Segment,Objective
from facs.losses import EdgeNetwork
from collections import OrderedDict,defaultdict
def run():
    torch_setup(42,.55)
    m=Segment('facs').cuda().to(memory_format=torch.channels_last)
    if 'cache' in sys.argv:
        for op in m.modules():
            if type(op).__name__ in ('EfficientMSA','ConvUpsample','ResNetEncoder','FPCM') and hasattr(op.forward,'__wrapped__'):
                op.forward=op.forward.__wrapped__
    m.train()
    edge=EdgeNetwork().cuda()
    loss=Objective('facs',edge.eval().requires_grad_(False)).cuda()
    train=Data(train_views(select('train')[:12]))
    tests=torch.utils.data.DataLoader(train,batch_size=4)
    events=[]
    def add(name):
        e=torch.cuda.Event(enable_timing=True);e.record()
        events.append((name,e))
    def handler(name):
        def f(*args):
            add(name)
        return f
    for k,v in m.net.named_children():v.register_forward_hook(handler(k))
    loss.ct.register_forward_hook(handler('cts'))
    loss.se.register_forward_hook(handler('semeda'))
    opt=torch.optim.AdamW(m.groups(),fused=True)
    scores=defaultdict(list)
    for epoch in (0,1,2):
        for i,(x,y) in enumerate(tests):
            m.zero_grad(set_to_none=True)
            events.clear();add('start')
            x=input_tensor(x.cuda());y=y.cuda().float()
            with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x,aux=True)
            val=loss(out,y);add('loss')
            val.backward();add('backward')
            opt.step();add('step')
            torch.cuda.synchronize()
            print(epoch,i,round(val.item(),5),round(events[0][1].elapsed_time(events[-1][1]),2),round(torch.cuda.max_memory_allocated()/1e6),flush=True)
            if epoch>0:
                for (_,a),(k,b) in zip(events,events[1:]):scores[k].append(a.elapsed_time(b))
    for k,numbers in scores.items():print(k,round(float(np.median(numbers)),2))
if __name__=='__main__':run()
