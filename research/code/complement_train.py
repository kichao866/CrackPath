"""Matched SR fine-tuning study. Preserve the established trainer, sampler and original checkpoints."""
from common import *
import sys,datetime,cv2,torch,train as trainer,argparse
import torch.nn.functional as F
from networks import Objective
from paired import unpack,cachekey,directory
from concurrent.futures import ThreadPoolExecutor
from skimage.morphology import skeletonize
CP=Path('runs/complement')
RAW=Path('code/complement_plan.json')
CFG=read_json(RAW)
ORDER=CFG['seeds'];ARMS=CFG['order']
def now():return datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def folder(arm,s):
    assert arm in ARMS and s in ORDER
    return (Path('runs/finetune') if arm=='regular' else CP/arm)/str(s)
def stamp():
    files=[RAW,Path('runs/crackpath2/release.json'),Path('data/index/manifest.json')]
    files+=[Path('code')/name for name in ['complement_train.py','common.py','train.py','networks.py','paired.py']]
    for s in ORDER:
        for q in [folder('regular',s),Path('runs/segformer')/str(s)]:
            files+=[q/name for name in ['best.pt','done.json','config.json']]
    split=select(['train','val'],DOMAINS)
    assert len(split)==2431+408 and len(select('train',DOMAINS))==2431
    # Order in the training identity is train then val.
    info=dict(hashes={str(q):sha(q) for q in files},config=CFG,
              training_id=trainer.data_id(select('train',DOMAINS)+select('val',DOMAINS)))
    for s in ORDER:
        cfg=read_json(folder('regular',s)/'config.json')
        assert cfg['epochs']==6 and cfg['data_id']==info['training_id'] and cfg['view']=='real'
    f=CP/'plan.json'
    if f.exists():
        old=read_json(f);old.pop('locked_utc');assert old==info
    else:
        assert not any(CP.glob('*/*/best.pt'))
        write_json(f,dict(**info,locked_utc=now()))
    return sha(f)
def appearance(x,gen):
    # Extra transformations use an independent generator, keeping identical
    # rotations, reflections and brightness offsets in the control and treatment.
    if gen.random()>=.65:return x
    c=np.ascontiguousarray(x)
    if gen.random()<.50:
        # Contrast near the width of local texture, without changing geometry.
        sigma=float(gen.uniform(2.,14.))
        low=cv2.GaussianBlur(c,(0,0),sigmaX=sigma,sigmaY=sigma)
        a=float(gen.uniform(.52,1.82))
        c=cv2.addWeighted(c,a,low,1.-a,0.)
    else:
        lab=cv2.cvtColor(c,cv2.COLOR_RGB2LAB)
        l=lab[...,0]
        result=cv2.createCLAHE(clipLimit=float(gen.uniform(1.3,3.5)),tileGridSize=(8,8)).apply(l)
        alpha=float(gen.uniform(.3,.95))
        lab[...,0]=cv2.addWeighted(l,1-alpha,result,alpha,0)
        c=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    grey=cv2.cvtColor(c,cv2.COLOR_RGB2GRAY)
    sat=float(gen.choice([0.,.4,.7,1.,1.3]))
    c=cv2.addWeighted(c,sat,cv2.cvtColor(grey,cv2.COLOR_GRAY2RGB),1.-sat,0.)
    gamma=float(np.exp(gen.uniform(-.58,.58)))
    lut=np.rint((np.arange(256)/255.)**gamma*255).astype('uint8')
    return cv2.LUT(c,lut)
class RestoreData(Data):
    arm='both'
    def __getitem__(self,i):
        x,y=super().__getitem__(i)
        if not self.training:return x,y
        if self.arm in ['appearance','both']:
            if not hasattr(self,'rng'):self.rng=np.random.default_rng(torch.initial_seed() ^ 61231)
            x=appearance(x,self.rng)
        if self.arm in ['gaps','both']:
            y=y[0].transpose(2,0,1).copy()
        return x,y
def augmented_views(rows,kind,s):
    assert kind=='real'
    if rows[0]['split']=='val':
        assert all(r['split']=='val' for r in rows)
        return train_views(rows,kind)
    assert all(r['split']=='train' and r['ds'] in DOMAINS for r in rows)
    def one(r):
        _,y=read_pair(r)
        path=Path('cache/sr/real')/(r['id']+'.png')
        x=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        pre=unpack(directory('segformer',s)/cachekey(r))[0]
        thin=skeletonize(y)
        assert np.all(thin<=y) and pre.shape==y.shape==(512,512)
        return x,np.stack([y,thin,pre],axis=2).astype('uint8')
    with ThreadPoolExecutor(5) as pool:return list(pool.map(one,rows))
def gap_loss(z,y,thin,prior):
    # Every occupied 16 x 16 skeleton cell votes once. Upweight poorly
    # represented parts using *pre* probabilities; no prior is needed by the post network.
    dim=(1,2,3)
    def pool(x):return F.avg_pool2d(x,16,16)*256
    def divide(x,y):return x/y.clamp_min(1e-6)
    support=pool(thin)
    w=thin*(.2+.8*(1-prior).square())
    c=divide(pool(w*F.softplus(-z)),support)
    weight=divide(pool(w),support)
    hit=divide(c.sum(dim),weight.sum(dim))
    # Include hard negatives from both branches with stopped weights.
    neg=(1-y)*(.002+.5*prior.square()+.5*z.detach().sigmoid().square())
    miss=divide((neg*F.softplus(z)).sum(dim),neg.sum(dim))
    return (.55*hit+.45*miss).mean()
class GapObjective(Objective):
    def forward(self,output,target):
        assert target.shape[1]==3
        extra=gap_loss(output[0],target[:,:1],target[:,1:2],target[:,2:3]/255.)
        return .8*super().forward(output,target)+.2*extra
def fit(s,arm,trial=False):
    assert arm in ARMS[1:] and s in ORDER
    plan='trial' if trial else stamp()
    where=folder(arm,s)
    if not trial and (where/'done.json').exists():
        assert read_json(where/'input.json')['seal']==plan
        return
    cfg=argparse.Namespace(model='segformer',seed=s,epochs=6,view='real',init='runs/segformer',scale=1/3,
                           tag='complement/'+arm,smoke=trial)
    RestoreData.arm=arm
    trainer.Data=RestoreData
    if arm in ['gaps','both']:
        trainer.Objective=GapObjective
        trainer.train_views=lambda rows,kind:augmented_views(rows,kind,s)
    else:
        trainer.Objective=Objective
        trainer.train_views=train_views
    if not trial:
        write_json(where/'input.json',dict(seal=plan,appearance=arm in ['appearance','both'],gaps=arm in ['gaps','both'],
            lr=[2.e-5,2.e-4],seed=s,arm=arm))
    trainer.run(cfg)
    if trial:return
    assert (where/'done.json').is_file()
    a=read_json(where/'config.json');b=read_json(folder('regular',s)/'config.json')
    for k in ['model','seed','view','epochs','init','scale','input','data_id','optimizer','batch_size','accumulation','schedule','precision','encoder_lr','decoder_lr']:
        assert a[k]==b[k]
    e=[json.loads(t) for t in (where/'epochs.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in e]==list(range(1,7))
    print('complement complete',arm,s,sha(where/'best.pt'),flush=True)
def unit():
    cv2.setNumThreads(0);torch.set_num_threads(1)
    torch.manual_seed(2211)
    z=torch.randn(3,1,32,32,requires_grad=True)
    truth=torch.zeros_like(z);truth[1]=1;truth[2,:,:,8:10]=1
    thin=truth.clone();thin[1]=0;thin[1,:,:,6]=1
    prior=torch.rand_like(z)
    gold=gap_loss(z,truth,thin,prior)
    gold.backward()
    assert torch.isfinite(gold) and torch.isfinite(z.grad).all()
    assert (z.grad[thin.bool()]<0).all() and (z.grad[truth==0]>0).all()
    # Explicit cell means for an independent reference.
    values=[]
    for i in range(len(z)):
        n=d=0.
        for y in [0,16]:
            for x in [0,16]:
                k=np.s_[i,0,y:y+16,x:x+16]
                m=thin[k].bool()
                if not m.any():continue
                v=(.2+.8*(1-prior[k][m])**2)
                d+=v.mean().item();n+=(v*torch.log1p(torch.exp(-z.detach()[k][m]))).mean().item()
        neg=truth[i]==0
        fn=0.
        if neg.any():
            u=z.detach()[i][neg]
            w=.002+.5*prior[i][neg]**2+.5*u.sigmoid()**2
            fn=float((w*torch.log1p(torch.exp(u))).sum()/w.sum())
        values.append(.55*n/max(d,1e-6)+.45*fn)
    np.testing.assert_allclose(float(gold.detach()),np.mean(values),atol=1.e-7)
    # Same transforms on RGB, truth and cached priors. The appearance RNG
    # does not change the original trainer's sequence.
    toy=np.random.default_rng(909)
    x=toy.integers(0,255,(512,512,3),dtype='uint8')
    y=toy.integers(0,2,(512,512),dtype='uint8')
    temp=RestoreData([(x,np.stack([y,y,255*y],axis=2))],True)
    raw=Data([(x,y)],True)
    random.seed(45)
    outputs=[raw[0] for _ in range(13)]
    for arm in ['gaps','both']:
        temp.arm=arm;random.seed(45)
        for old,m in outputs:
            rgb,a=temp[0]
            assert np.array_equal(m,a[:1]) and np.array_equal(a[0],a[1]) and np.array_equal(a[2],255*a[0])
            if arm=='gaps':assert np.array_equal(rgb,old)
    print('CPU unit checks passed',float(gold.detach()))
def queue(gpu):
    stamp()
    for s in ORDER:
        for arm in ARMS[1:]:
            if (folder(arm,s)/'done.json').exists():continue
            while True:
                mem=int(subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
                if mem>=8200 and shutil.disk_usage(ROOT).free>12*2**30:break
                time.sleep(30)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CP_PROTOCOL='2',CP_LIMIT='.18')
            print(now(),'start',s,arm,'gpu',gpu,'free MB',mem,flush=True)
            subprocess.run([sys.executable,'-u','code/complement_train.py','fit',arm,str(s)],env=env,check=True)
            assert (folder(arm,s)/'done.json').is_file()
    print('complement training complete',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='unit':unit()
    elif sys.argv[1]=='lock':print(stamp())
    elif sys.argv[1]=='queue':queue(int(sys.argv[2]))
    elif sys.argv[1]=='trial':fit(3407,'both',True)
    else:
        assert sys.argv[1]=='fit'
        fit(int(sys.argv[3]),sys.argv[2])
