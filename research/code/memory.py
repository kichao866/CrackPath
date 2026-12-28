"""Equivalent memory-saving execution of the official FACS and DINO blocks."""
import torch, functools, types, contextlib
from torch.utils.checkpoint import checkpoint
def _overlap(self,x):
    h=self.embedding
    return torch.nn.functional.conv2d(x,h.weight.reshape(h.out_channels,-1,self.kernel,self.kernel),h.bias,stride=self.stride,padding=self.padding)
def _noweights(module,args,kwargs):
    kwargs['need_weights']=False
    return args,kwargs
@contextlib.contextmanager
def _replay(module):
    bn=[m for m in module.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    state=[(m.running_mean.clone(),m.running_var.clone(),m.num_batches_tracked.clone()) for m in bn]
    try:yield
    finally:
        with torch.no_grad():
            for m,(a,b,n) in zip(bn,state):
                m.running_mean.copy_(a);m.running_var.copy_(b);m.num_batches_tracked.copy_(n)
def _wrap(module):
    fn=module.forward
    @functools.wraps(fn)
    def call(*xs,**kw):
        if not module.training or not torch.is_grad_enabled():return fn(*xs,**kw)
        return checkpoint(fn,*xs,**kw,use_reentrant=False,context_fn=lambda:(contextlib.nullcontext(),_replay(module)))
    module.forward=call
def memory_facs(m):
    for layer in m.modules():
        typ=type(layer).__name__
        if typ=='OverlapPatchEmbedding':layer.forward=types.MethodType(_overlap,layer)
        if isinstance(layer,torch.nn.MultiheadAttention):layer.register_forward_pre_hook(_noweights,with_kwargs=True)
        # Recomputation is most effective in the two wide feed-forward stages.
        if typ in ('MixFFN','ResNetEncoder'):_wrap(layer)
    from reflect import efficient_padding
    return efficient_padding(m)
def memory_geo(m):
    for block in m.backbone.backbone.blocks[6:]:_wrap(block)
    return m
