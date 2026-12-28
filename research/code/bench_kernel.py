"""Optional operator profile for a single optimisation micro-batch."""
from common import *
from networks import Segment,Objective
import torch,sys
from facs.losses import EdgeNetwork
from torch.profiler import profile,ProfilerActivity
def run():
    torch_setup(42,.5)
    m=Segment('facs').cuda().to(memory_format=torch.channels_last)
    m.train()
    edge=EdgeNetwork().cuda()
    loss=Objective('facs',edge.eval().requires_grad_(False)).cuda()
    train=Data(train_views(select('train')[:4]))
    x,y=next(iter(torch.utils.data.DataLoader(train,batch_size=4)))
    x=input_tensor(x.cuda());y=y.cuda().float()
    def step():
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x,aux=True)
        val=loss(out,y)
        val.backward()
        torch.cuda.synchronize()
        print('step',val.item(),torch.cuda.max_memory_allocated()/1e6,flush=True)
    step()
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,profile_memory=False) as prof:step()
    print(prof.key_averages().table(sort_by="self_cuda_time_total",row_limit=28,max_name_column_width=55))
if __name__=='__main__':run()
