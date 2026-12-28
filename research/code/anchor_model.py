"""Two-layer GINEConv model with measured image connectivity and coherent pixel counts.
The empirical conditioning experiment leaves the primary weights and protocol unchanged.
"""
from anchor_data import SIDE,C,D_X,D_E,LOCAL,GLOBAL,MAX_N,MAX_E,CACHE,ROOT_A,ARMS
from crackpath import *
from learn import load_data
from examples import collate
from common import *
from policy import choose
TILE=C*SIDE*SIDE
def add_features(source,extra):
    # Keep byte patches compact until the current batch has been gathered.
    dest={**source,**extra}
    dest['x']=torch.cat((dest['x'],dest['gl'][:,None].expand(-1,MAX_N,-1),dest['ax']),-1)
    dest['edge']=torch.cat((dest['edge'],dest['ae']),-1)
    for name in ['gl','ax','ae']:del dest[name]
    return dest
def load(seed,split,device='cuda'):
    assert split in ['train','val','dev']
    with np.load(CACHE/str(seed)/(split+'.npz')) as meta:
        assert meta['id'].tolist()==[r['id'] for r in select(split)]
        extra={k:torch.from_numpy(meta[k]).to(device) for k in ['gl','ax','ae','patch','truth']}
    return add_features(load_data(seed,split,device),extra)
def real(g,ext,device='cpu'):
    src=collate(g,False)
    src={k:torch.from_numpy(v).to(device) for k,v in src.items()}
    added={k:torch.from_numpy(np.stack([r[k] for r in ext])).to(device) for k in ['gl','ax','ae','patch']}
    return minibatch(add_features(src,added),slice(None))
def minibatch(d,idx):
    out={k:v[idx] for k,v in d.items()}
    out['x']=torch.cat((out['x'],out.pop('patch').flatten(2).float()),-1)
    return out
def pair_reduce(t,pair):
    return t.gather(1,pair[:,:,0])+t.gather(1,pair[:,:,1])
def update(raw,amount,scale):
    estimate=invgain(raw[...,0],scale)+amount
    return torch.stack([transform(estimate,scale),raw[...,1].float()],-1)
def weight_jd(hit,area,true):
    den=area+true
    d=2.*hit/den.clamp_min(1.e-6)
    j=hit/(den-hit).clamp_min(1.e-6)
    return torch.where(den>0,.45*d+.15*j,d.new_tensor(.60))
def parts(a,sign,hard,ft,miss,r):
    # Stable foreground, disjoint positive/negative operations, and stable background.
    pos=(sign<0).float()
    actual=a*r
    t=actual.sum(1,keepdim=True)+ft+miss
    h=(actual*pos).sum(1,keepdim=True)+ft
    area=(a*pos).sum(1,keepdim=True)+hard
    return dict(h=h,area=area,labelled=t,dh=sign*actual,da=sign*a,base_area_score=weight_jd(h,area,t))
def shift(z,dh,da):
    return weight_jd(z['h']+dh,z['area']+da,z['labelled'])-z['base_area_score']
def area_set(z,m):
    # The relatively small area terms are sensitive to mixed-precision summation.
    with torch.autocast(device_type=m.device.type,enabled=False):
        dh=(m.float()*z['dh'][:,None]).sum(-1)
        da=(m.float()*z['da'][:,None]).sum(-1)
        return shift(z,dh,da)
class LocalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(C,16,3,2,1,bias=False),nn.GroupNorm(4,16),nn.SiLU(),
                nn.Conv2d(16,24,3,2,1,bias=False),nn.GroupNorm(6,24),nn.SiLU(),
                nn.Conv2d(24,32,3,2,1,bias=False),nn.GroupNorm(8,32),nn.SiLU())
        self.mlp=mlp(D_X+64,H,H,.08)
    def forward(self,x):
        b,n,_=x.shape
        patch=x[...,D_X:].reshape(-1,C,SIDE,SIDE).contiguous(memory_format=torch.channels_last)
        z=self.stem(patch).float()
        h=torch.cat([z.mean((-1,-2)),z.amax((-1,-2))],-1).view(b,n,64)
        return self.mlp(torch.cat([x[:,:,:D_X],h],-1))
class AnchorGraph(PathGraph):
    def __init__(self,arm):
        super().__init__()
        assert REVISION and arm in ARMS
        self.arm=arm;self.visual=arm.startswith('local');self.analytic=arm.endswith('counts')
        self.node_in=LocalEncoder()
        self.edge_in=mlp(D_E,64,H)
        self.regions=mlp(H,48,1,.07)
        self.static=mlp(H+GLOBAL,64,2,.08)
        self.xmu=torch.zeros(D_X+TILE);self.xsd=torch.ones(D_X+TILE)
        self.edgemu=torch.zeros(D_E);self.edgesd=torch.ones(D_E)
    @torch.no_grad()
    def fit_norm(self,d):
        x=d['x'];sel=mask_counts(d['n'],MAX_N)
        self.xmu[:D_X],self.xsd[:D_X]=masked_norm(x,sel)
        self.xmu[D_X:]=127.5;self.xsd[D_X:]=127.5
        self.edgemu[:],self.edgesd[:]=masked_norm(d['edge'],mask_counts(d['e'],MAX_E))
    def encode(self,x,edge,pair,n,e):
        if not self.visual:
            # Identical parameter inventory and computation; mean input for local context and anchor descriptors.
            x=torch.cat((x[:,:,:56+GLOBAL],self.xmu[56+GLOBAL:].expand(*x.shape[:2],-1)),2)
            edge=torch.cat((edge[:,:,:14],self.edgemu[14:].expand(*edge.shape[:2],-1)),2)
        z=super().encode(x,edge,pair,n,e)
        gl=x[:,0,56:56+GLOBAL]
        std=((gl-self.xmu[56:56+GLOBAL])/self.xsd[56:56+GLOBAL]).clamp(-6.,6.)
        pool=z['h'].sum(1)/n[:,None].float().clamp_min(1.)
        raw=self.static(torch.cat([pool,std],1)).float()
        r0=((x[...,10]+x[...,11])*.5).clamp(.025,.975)
        local_logit=torch.logit(r0)+self.regions(z['h']).squeeze(-1).float()
        pos_logit=torch.logit(gl[:,2:3].clamp(.025,.975))+raw[:,:1]
        m_log=(gl[:,3:4]+raw[:,1:2]).clamp_min(0.)
        m_log=torch.minimum(m_log,gl[:,1:2])
        a=x[...,1].expm1().round()*z['valid']
        sign=x[...,0]*z['valid']
        hard=gl[:,0:1].expm1().round()
        hit=hard*torch.sigmoid(pos_logit)
        pix=parts(a,sign,hard,hit,m_log.expm1(),torch.sigmoid(local_logit))
        single=shift(pix,pix['dh'],pix['da'])*z['valid']
        both=shift(pix,pair_reduce(pix['dh'],pair),pair_reduce(pix['da'],pair))
        inter=(both-pair_reduce(single,pair))*z['edge_valid']
        z.update(pixel=pix,p_gain=single,p_inter=inter,owner=local_logit,a=a,f=hard,
                 stable_logit=pos_logit,m_log=m_log,node_before=z['node'],edge_before=z['inter'])
        if self.analytic:
            z['node']=update(z['node'],single,N_GAIN)
            z['inter']=update(z['inter'],inter,E_GAIN)
        return z
    def combine(self,z,bits):
        out=super().combine(z,bits)
        if self.analytic:
            m=((bits.long()[...,None]>>torch.arange(MAX_N,device=bits.device))&1).float()
            prior=area_set(z['pixel'],m)
            out['joint']=update(out['joint'],prior,M_GAIN)
            out['group']=invgain(out['joint'][...,0],M_GAIN)
        return out
def objective(net,z,b):
    original=graph_loss(net,z,b)
    y=b['truth'].float()
    r=y[:,2:]/z['a'].clamp_min(1.)
    r0=y[:,0:1]/z['f'].clamp_min(1.)
    bce=F.binary_cross_entropy_with_logits
    own=masked_mean(bce(z['owner'],r,reduction='none'),z['valid'])
    pos=masked_mean(bce(z['stable_logit'],r0,reduction='none'),z['f']>0)
    miss=F.smooth_l1_loss(z['m_log'],torch.log1p(y[:,1:2]),beta=.65)
    # The supplementary supervision and hyperparameters are shared by both scoring rules.
    return original+.50*own+.23*pos+.11*miss
def read_net(seed,arm,device='cpu'):
    path=ROOT_A/str(seed)/arm/'final.pt'
    model=AnchorGraph(arm)
    obj=torch.load(path,map_location='cpu',weights_only=True)
    assert obj['arm']==arm and obj['epoch']==18 and obj['seed']==seed
    model.load_state_dict(obj['model'])
    return model.to(device).eval()
@torch.no_grad()
def count_check(d):
    # Identity check using target ownership. During inference, only predicted ownership is used.
    err_area=err_hits=err_u=0.
    for lo in range(0,len(d['n']),64):
        b={k:v[lo:lo+64] for k,v in d.items() if k in ['x','n','s','sub','pair','truth','rewards']}
        y=b['truth'].double()
        area=b['x'][...,1].expm1().round().double()
        sign=b['x'][...,0].double()
        F0=b['x'][:,0,56:57].expm1().round().double()
        pix=parts(area,sign,F0,y[:,:1],y[:,1:2],y[:,2:]/area.clamp_min(1.))
        m=incidence(b['sub'],b['pair'])[0].double()
        valid=mask_counts(b['s'],MAX_SETS)
        allhits=pix['h']+(m*pix['dh'][:,None]).sum(-1)
        allarea=pix['area']+(m*pix['da'][:,None]).sum(-1)
        delta=area_set(pix,m)
        meas=b['rewards'].double()
        value=.45*meas[:,:,2]+.15*meas[:,:,1]
        err_u=max(err_u,float(abs(delta-(value-value[:,:1]))[valid].max()))
        err_hits=max(err_hits,float(abs((pix['labelled']-allhits)-meas[:,:,8])[valid].max()))
        err_area=max(err_area,float(abs((allarea-allhits)-meas[:,:,7])[valid].max()))
    assert max(err_hits,err_area)<1.e-8 and err_u<1.e-6,(err_hits,err_area,err_u)
    return dict(images=len(d['s']),subsets=int(d['s'].sum()),max_fp_error=err_area,max_fn_error=err_hits,max_area_score_error=err_u)
