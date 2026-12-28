"""One-pixel mirror padding preserving channels-last for the high-resolution FACS layers."""
import torch,types
from torch.nn import functional as F
class Mirror(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        b,c,h,w=x.shape
        assert h>2 and w>2
        out=torch.empty((b,c,h+2,w+2),device=x.device,dtype=x.dtype,memory_format=torch.channels_last)
        out[:,:,1:-1,1:-1].copy_(x)
        out[:,:,1:-1,0].copy_(x[:,:,:,1])
        out[:,:,1:-1,-1].copy_(x[:,:,:,-2])
        out[:,:,0].copy_(out[:,:,2])
        out[:,:,-1].copy_(out[:,:,-3])
        return out
    @staticmethod
    def backward(ctx,g):
        x=g[:,:,1:-1,1:-1].clone(memory_format=torch.channels_last)
        x[:,:,1,:].add_(g[:,:,0,1:-1])
        x[:,:,-2,:].add_(g[:,:,-1,1:-1])
        x[:,:,:,1].add_(g[:,:,1:-1,0])
        x[:,:,:,-2].add_(g[:,:,1:-1,-1])
        for y,ty in ((0,1),(-1,-2)):
            for j,tj in ((0,1),(-1,-2)):
                x[:,:,ty,tj].add_(g[:,:,y,j])
        return x
def _conv(self,x):
    # Reflect in the original input dtype without promotion to fp32 by autocast during padding.
    x=Mirror.apply(x)
    return F.conv2d(x,self.weight,self.bias,self.stride,0,self.dilation,self.groups)
def efficient_padding(m):
    for op in m.modules():
        if not isinstance(op,torch.nn.Conv2d) or op.padding_mode!='reflect':continue
        if op.padding==(0,0):op.padding_mode='zeros'
        elif op.padding==(1,1) and op.in_channels>=16:op.forward=types.MethodType(_conv,op)
    return m
def verify():
    for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        for h,w in ((4,4),(3,5),(5,9),(32,17)):
            x=torch.randn(2,16,h,w,dtype=torch.float64,device=device,requires_grad=True)
            a=F.pad(x,(1,1,1,1),mode='reflect')
            b=Mirror.apply(x)
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            delta=torch.randn_like(a)
            da=torch.autograd.grad(a,x,delta)[0]
            db=torch.autograd.grad(b,x,delta)[0]
            torch.testing.assert_close(da,db,atol=1e-12,rtol=1e-12)
        print('padding forward and gradient pass',device,flush=True)
if __name__=='__main__':verify()
