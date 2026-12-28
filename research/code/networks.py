"""Segmentation dispatch. Models keep the official parameters and load from immutable local files."""
from common import *
import torch,sys,types
import torch.nn.functional as F
from torch import nn
from memory import memory_facs,memory_geo
from restore import class_from_official
for path in ['FACS','CrackGeoFM','clDice']:
    sys.path.insert(0,str(ROOT/'vendor'/path))
MODELS=['segformer','unet','unetpp','fpn','deeplab','facs','geo','cldice','scnp']
SEG=['segformer','cldice','scnp']
def _attn(self,hidden_states,height,width,output_attentions=False):
    """Algebraically identical to the no-attention-output path in transformers 4.55.4."""
    assert not output_attentions
    B,N,C=hidden_states.shape
    def heads(x):
        return x.reshape(B,-1,self.num_attention_heads,self.attention_head_size).transpose(1,2)
    q=heads(self.query(hidden_states))
    if self.sr_ratio>1:
        x=self.sr(hidden_states.transpose(1,2).reshape(B,C,height,width))
        hidden_states=self.layer_norm(x.flatten(2).transpose(1,2))
    z=F.scaled_dot_product_attention(q,heads(self.key(hidden_states)),heads(self.value(hidden_states)),dropout_p=self.dropout.p if self.training else 0.)
    return (z.transpose(1,2).reshape(B,N,C),)
def make_seg(pretrain=True):
    from transformers import SegformerConfig,SegformerForSemanticSegmentation
    cfg=SegformerConfig.from_pretrained('weights/mit-b0',local_files_only=True)
    cfg.num_labels=1
    m=SegformerForSemanticSegmentation(cfg)
    if pretrain:
        w=torch.load('weights/mit-b0/pytorch_model.bin',map_location='cpu',weights_only=True)
        w={k[len('segformer.'):]:v for k,v in w.items() if k.startswith('segformer.')}
        m.segformer.load_state_dict(w,strict=True)
    for mod in m.modules():
        if type(mod).__name__=='SegformerEfficientSelfAttention':
            mod.forward=types.MethodType(_attn,mod)
    return m
def make_geo():
    from crackgeofm.model import CrackGeoFM
    # 512 plus 10-pixel reflection padding on each side. 532 gives 38x38 tokens.
    from unittest.mock import patch
    hub_load=torch.hub.load
    def local(repo,name,*args,**kw):
        assert repo=='facebookresearch/dinov2' and name=='dinov2_vitl14'
        return hub_load('vendor/dinov2-HEAD',name,source='local')
    with patch('torch.hub.load',local):
        m=CrackGeoFM(backbone_name='dinov2_vitl14',image_size=532,normalize=False)
    return memory_geo(m)
class Segment(nn.Module):
    def __init__(self,kind,pretrain=True):
        super().__init__();self.kind=kind
        if kind in SEG:self.net=make_seg(pretrain)
        elif kind=='facs':
            from facs.model import FACSNet
            self.net=memory_facs(FACSNet(cnn_weights='IMAGENET1K_V2' if pretrain else None))
        elif kind=='geo':self.net=make_geo()
        else:
            import segmentation_models_pytorch as smp
            cls={'unet':smp.Unet,'unetpp':smp.UnetPlusPlus,'fpn':smp.FPN,'deeplab':smp.DeepLabV3Plus}[kind]
            self.net=cls(encoder_name='resnet34',encoder_weights=None,in_channels=3,classes=1,activation=None)
            if pretrain:
                w=torch.load('cache/torch/hub/checkpoints/resnet34-b627a593.pth',map_location='cpu',weights_only=True)
                self.net.encoder.load_state_dict(w,strict=True)
    def groups(self,scale=1.):
        enc=[];dec=[]
        for k,p in self.net.named_parameters():
            if not p.requires_grad:continue
            if k.startswith(('encoder.','segformer.','mix_transformer.','cnn_encoder.','backbone.')):enc.append(p)
            else:dec.append(p)
        assert enc and dec
        return [dict(params=enc,lr=6e-5*scale),dict(params=dec,lr=6e-4*scale)]
    def forward(self,x,aux=False,features=False):
        sz=x.shape[-2:];feature=None
        if self.kind in SEG:
            z=self.net(x,output_hidden_states=features)
            logits=z.logits
            if features:feature=z.hidden_states[-1]
        elif self.kind=='geo':
            g=self.net(F.pad(x,(10,10,10,10),mode='reflect'))
            g={k:v[:,:,10:-10,10:-10] for k,v in g.items()}
            logits=torch.logit(g['mask'].float(),eps=1e-6)
            if aux:return logits,g
        else:
            if features:
                feats=self.net.encoder(x)
                feature=feats[-1];logits=self.net.segmentation_head(self.net.decoder(feats))
            else:logits=self.net(x)
        if logits.shape[-2:]!=sz:logits=F.interpolate(logits,sz,mode='bilinear',align_corners=False)
        if features:
            # Scale-free descriptors transferable between encoders, not probabilities.
            f=feature.float()
            summary=torch.stack([f.mean(1),f.std(1),f.abs().amax(1),f.relu().mean(1)],1)
            return logits.float(),F.adaptive_avg_pool2d(summary,(16,16))
        if aux:return logits.float(),None
        return logits.float()
    def exported(self):
        return {k:v for k,v in self.state_dict().items() if not k.startswith('net.backbone.backbone.')}
    def load_exported(self,state):
        result=self.load_state_dict(state,strict=False)
        assert not result.unexpected_keys and all(k.startswith('net.backbone.backbone.') for k in result.missing_keys),result
def checkpoint(kind,seed,run=None,device='cuda'):
    path=Path(run) if run else Path('runs')/kind/str(seed)
    blob=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
    model=Segment(kind,False);model.load_exported(blob['model'])
    return model.to(device).eval(),blob
def bcedice(z,y,weight=2.):
    p=z.sigmoid()
    bce=F.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor(weight))
    t=(2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)
    return .5*bce+.5*(1-t.mean())
class Objective(nn.Module):
    def __init__(self,kind,edge=None):
        super().__init__();self.kind=kind
        if kind=='geo':
            from crackgeofm.losses import CrackGeoFMLoss
            self.special=CrackGeoFMLoss()
        elif kind=='facs':
            from facs.losses import SoftCTSLoss,SEMEDALoss
            self.ct=SoftCTSLoss()
            self.se=SEMEDALoss(edge,layer_weights=(0.,1.,0.))
        elif kind=='cldice':
            from cldice_loss.pytorch.cldice import soft_cldice
            self.special=soft_cldice()
        elif kind=='scnp':
            path=next(Path('vendor').glob('SCNP-*/SCNP/scnp_example.py'))
            self.special=class_from_official(path,'SCNP')('2D',3)
    def forward(self,output,target):
        z,g=output
        y=target[:,:1]
        if self.kind=='geo':
            return self.special(g['mask'].float(),g['skeleton'].float(),g['log_var'].float(),y,target[:,1:])['total']
        if self.kind=='facs':
            return .5*F.binary_cross_entropy_with_logits(z,y)+.25*self.ct(z,y)+.25*self.se(z,y)
        loss=bcedice(z,y)
        if self.kind=='cldice':return .5*loss+.5*self.special(y,z.sigmoid())
        if self.kind=='scnp':return .5*(loss+bcedice(self.special(z,y),y))
        return loss
