"""Paired exploratory summaries of how another reference changes training labels.
Uses only NumPy and the portable files of the review archive. The scene bootstrap
resamples all images within a selected scene and all three seeds together.
"""
from journal_verify import ROOT,read,rows,sha
import csv,math,sys,json
from collections import defaultdict,Counter
from itertools import combinations,product
import numpy as np
P='results/audit/rater/'
S='results/stats/rater_'
plan=read('code/rater_plan.json')
refs=plan['references']
arms=plan['arms']
seeds=plan['seeds']
cmp=list(combinations(refs,2))
kinds='restoration node edge joint context_first context_edge context_linear'.split()
tols=plan['tolerances']
state='p00 p01 p10 p11 n00 n01 n10 n11'.split()
def counts():
    idx=read(P+'index.json')
    sel={r['id']:r for r in idx['pairs'] if r['eligible']}
    keys=sorted({d['group'] for d in sel.values()})
    assert len(sel)==52 and len(keys)==22
    return sel,keys
def sample(G):
    rng=np.random.default_rng(plan['seed_for_bootstrap'])
    return rng.multinomial(G,np.full(G,1/G),size=plan['replicates']).astype('float64')
def ratio(a,b):return float(a)/b if b else None
def summary(mx,name,a,b):
    ok=b>0
    if ok.any():lo,hi=np.quantile(a[ok]/b[ok],[.025,.975]).tolist()
    else:lo=hi=None
    mx.update({name+'_lower':lo,name+'_upper':hi,name+'_valid':int(ok.sum())})
def frame(k):return rows(P+k+'.csv.gz')
def sign_tables(ids,keys,w):
    # Last dimensions index the original or revised signs in minus, zero, plus order.
    data=np.zeros((len(arms),len(kinds),len(keys),len(seeds),len(tols),len(cmp),3,3),'int64')
    values=list(frame('actions'));g=np.array([keys.index(t['group']) for t in values])
    a=np.array([arms.index(t['arm']) for t in values]);s=np.array([seeds.index(int(t['seed'])) for t in values])
    h=np.array([kinds.index(t['kind']) for t in values])
    v=np.array([[float(t[n]) for n in refs] for t in values])
    assert np.isfinite(v).all()
    for j,t in enumerate(tols):
        q=(v>t).astype(int)-(v< -t).astype(int)+1
        for m,(u,b) in enumerate(cmp):
            np.add.at(data,(a,h,g,s,j,m,q[:,refs.index(u)],q[:,refs.index(b)]),1)
    assert data.sum()==len(values)*len(cmp)*len(tols)
    codes=['nn','nz','np','zn','zz','zp','pn','pz','pp']
    for i,arm in enumerate(arms):
        for j,name in enumerate(kinds):
            for k,tol in enumerate(tols):
                for p,(source,target) in enumerate(cmp):
                    mat=data[i,j,:,:,k,p]
                    rec=dict(arm=arm,kind=name,tol=tol,source=source,target=target)
                    def stats(x):
                        tab=dict(zip(codes,map(int,x.ravel()),strict=True))
                        n=sum(tab.values())
                        active=tab['nn']+tab['np']+tab['pn']+tab['pp']
                        reverse=tab['np']+tab['pn']
                        return dict(targets=n,active=active,flips=reverse,flip_active=ratio(reverse,active),
                            flip_all=ratio(reverse,n),disagree=ratio(n-tab['nn']-tab['zz']-tab['pp'],n),**tab)
                    rec.update(stats(mat.sum((0,1))))
                    for o,seed in enumerate(seeds):
                        z=stats(mat[:,o].sum(0))
                        for r in ('targets','active','flips','flip_active','flip_all'):rec[r+'_'+str(seed)]=z[r]
                    x=mat.sum(1)
                    f=x[:,0,2]+x[:,2,0];b=f+x[:,0,0]+x[:,2,2];c=x.sum((1,2))
                    rec['groups']=int((c>0).sum());rec['groups_active']=int((b>0).sum())
                    rec['groups_flip']=int((f>0).sum())
                    boot=w@np.stack([f,b,c],axis=1)
                    summary(rec,'active_ci',boot[:,0],boot[:,1])
                    summary(rec,'all_ci',boot[:,0],boot[:,2])
                    yield rec
def rates(ids,keys,w):
    data=defaultdict(list)
    for t in frame('outcomes'):data[t['arm'],t['mark']].append(t)
    for arm,mark in product(arms,refs):
        records=data[arm,mark]
        assert len(records)==156
        out=dict(arm=arm,mark=mark,images=len(records))
        for k in state:out[k]=sum(int(r[k]) for r in records)
        for j,name in zip('pn',['positive','negative'],strict=True):
            out[name]=sum(out[k] for k in state if k.startswith(j))
            for key in state:
                if key.startswith(j):out[key+'_rate']=ratio(out[key],out[name])
        for k in ('utility','iou','dice'):
            for setting in ('before','restored'):
                f=setting+'_'+k
                out[f]=float(np.mean([float(t[f]) for t in records]))
            out['delta_'+k]=out['restored_'+k]-out['before_'+k]
        yield out
def winners(ids,keys,w):
    v={(t['arm'],t['space'],int(t['seed']),t['id'],t['mark']):t for t in frame('choices')}
    assert len(v)==468*2*3
    for arm,space in product(arms,['library','all']):
        for src,dst in [*cmp,*[(b,a) for a,b in cmp]]:
            q=Counter()
            costs=[]
            for s,i in product(seeds,ids):
                a,b=(v[arm,space,s,i,k] for k in (src,dst))
                x=float(a[src]);y=float(a[dst]);z=float(b[dst])
                assert x>=0. and z>=0. and z>=y and x>=float(b[src])
                diff=z-y
                q.update(same_bits=int(a['bits']==b['bits']),no_loss=int(diff<=1.e-5),harm=int(y< -1.e-5),
                    improve=int(y>1.e-5),positive_source=int(x>1.e-5),strict_reversal=int(y< -1.e-5 and x>1.e-5))
                costs.append((keys.index(ids[i]['group']),s,x,y,z,diff))
            out=dict(arm=arm,space=space,source=src,target=dst,n=len(costs),**dict(q))
            vals=np.array(costs)
            for j,name in enumerate(['own_gain','transferred_gain','possible_gain','regret'],2):
                out[name]=float(vals[:,j].mean())
            out['fraction_lost']=ratio(out['regret'],out['possible_gain'])
            for s in seeds:out['regret_'+str(s)]=float(vals[vals[:,1]==s,5].mean())
            mat=np.zeros((len(keys),4));np.add.at(mat,vals[:,0].astype(int),
                   np.column_stack([vals[:,5],vals[:,4],vals[:,3]< -1.e-5,np.ones(len(vals))]))
            b=w@mat
            for field,j,k in [('loss_ci',0,1),('regret_ci',0,3),('harm_ci',2,3)]:summary(out,field,b[:,j],b[:,k])
            yield out
def fidelity(ids,keys,w):
    for src,dst in cmp:
        block=[t for t in frame('agreement') if (t['source'],t['target'])==(src,dst)]
        assert len(block)==len(ids)
        v=dict(source=src,target=dst,n=len(block),groups=len(keys))
        for k in ('area_source','area_target','components_source','components_target','iou','dice','cldice','boundary_f1'):
            x=np.array([float(t[k]) for t in block])
            v.update({k:x.mean(),k+'_median':np.median(x),k+'_min':x.min(),k+'_max':x.max()})
        g=[keys.index(t['group']) for t in block];mat=np.zeros((len(keys),2))
        np.add.at(mat,g,[[float(t['iou']),1] for t in block])
        a,b=(w@mat).T
        summary(v,'iou_ci',a,b)
        yield v
def run(save=False):
    ids,keys=counts()
    W=sample(len(keys))
    paths={};nums={}
    for name,fn in [('signs',sign_tables),('rates',rates),('choices',winners),('agreement',fidelity)]:
        rec=list(fn(ids,keys,W))
        file=S+name+'.csv';p=ROOT/file
        assert len(rec)=={'signs':189,'rates':9,'choices':36,'agreement':3}[name]
        if save and not p.exists():
            with p.open('x',newline='',encoding='utf8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rec[0]))
                writer.writeheader();writer.writerows(rec)
        for row,archive in zip(rec,rows(file),strict=True):
            assert set(row)==set(archive)
            for k,x in row.items():
                if x is None:assert not archive[k]
                elif isinstance(x,(float,np.floating)):
                    assert math.isclose(float(archive[k]),x,rel_tol=2.e-10,abs_tol=3.e-12),(name,k,archive[k],x)
                else:assert archive[k]==str(x)
        paths[file]=sha(file);nums[name]=len(rec)
        print(name,nums[name],flush=True)
    report=dict(rows=nums,files=paths,score=sha(P+'scores.json'),helper=sha('code/rater_stats.py'))
    p=ROOT/(P+'analysis.json')
    if save and not p.exists():p.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    assert read(P+'analysis.json')==report
    return nums
if __name__=='__main__':run('--write' in sys.argv)
