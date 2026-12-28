"""Pre-specified post-primary contrasts and full 8-bit route curves."""
from integral_lock import *
from analysis_tables import aggregate,intervals,TABLE
from certified_stats import partitions
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
import pandas as pd,warnings
MET=PLAN['metrics']
IN=['bicubic']+['sr_'+k for k in ARMS]
PAIRS=[(pre+'_'+a,pre+'_'+b) for pre in PLAN['methods'] for a,b in PLAN['contrasts']]
for arm in ARMS:
    PAIRS.extend([('sr_'+arm,'bicubic'),('transfer_'+arm,'sr_'+arm),('transfer_'+arm,'union_'+arm)])
assert len(PAIRS)==len(set(PAIRS))==47
T=4.302652729696142
def signs(z):
    # Common independent signs per parent group. Undefined columns have no contribution.
    present=np.isfinite(z)
    size=present.sum(0)
    a=np.nan_to_num(z);k=len(a)
    observed=np.abs(a.sum(0))
    rng=np.random.default_rng(335117)
    exact=k<=16
    n=(1<<k) if exact else 19999
    counts=np.zeros(z.shape[1],np.int64)
    sequence=hashlib.sha256()
    for j in range(0,n,1024):
        r=min(1024,n-j)
        bits=((np.arange(j,j+r)[:,None]>>np.arange(k))&1).astype(np.int8) if exact else rng.integers(0,2,(r,k),dtype=np.int8)
        sequence.update(np.packbits(bits,bitorder='little').tobytes())
        delta=(bits*2-1).astype(np.float64)@a
        counts+=(np.abs(delta)>=observed-1.e-11*np.maximum(1.,np.abs(a).sum(0))).sum(0)
    correction=int(not exact)
    prob=(counts+correction)/(n+correction)
    prob[size==0]=1.
    adj=multipletests(prob,method='holm')[1]
    return counts,n,prob,adj,size,sequence.hexdigest()


def curves(path,x):
    src=x[x.method=='bicubic']
    counts=src[['positive_paths','negative_paths']].to_numpy(dtype=np.int32)
    with np.load(path/'levels.npz') as z:
        assert z['method'].tolist()==IN and z['id'].tolist()==src.id.tolist()
        packed=z['state']
    n=len(src)
    assert packed.shape==(n,6,36,32) and packed.dtype==np.uint8
    values=[]
    hist=np.zeros((n,6,2,256),np.uint8)
    for i in range(0,n,128):
        count=counts[i:i+128]
        before=np.arange(24)<count[:,0,None]
        after=np.arange(12)<count[:,1,None]
        valid=np.concatenate([before,after],axis=1)
        state=np.unpackbits(packed[i:i+128],bitorder='little',axis=-1)
        assert np.all(state[:,:,:,0]==valid[:,None,:])
        assert not (state&~valid[:,None,:,None]).any()
        # Descend from 255 to 1. Exclude only the tautological status at threshold 0.
        fall=(state[:,:,:,2:]>state[:,:,:,1:-1]).sum(-1)
        rise=(state[:,:,:,2:]<state[:,:,:,1:-1]).sum(-1)+state[:,:,:,255]
        assert np.all(rise>=fall) and np.all((rise-fall)==state[:,:,:,1])
        hist[i:i+128,:,0]=state[:,:,:24].sum(2)
        hist[i:i+128,:,1]=state[:,:,24:].sum(2)
        source=np.moveaxis(np.stack([(fall[:,:,:24]>0).sum(2),(fall[:,:,24:]>0).sum(2),
             fall[:,:,:24].sum(2),fall[:,:,24:].sum(2),rise[:,:,:24].sum(2),rise[:,:,24:].sum(2)]),0,-1)
        values.append(source)
    events=np.concatenate(values)
    complete=read_json(path/'complete.json')
    for j,key in enumerate(IN):
        arm='bicubic' if j==0 else ARMS[j-1]
        for k,cut in [(key,'thr')]+([('fp_'+arm,'fp')] if j else []):
            q=x[x.method==k]
            c=complete['branches'][arm][cut]
            assert np.array_equal(q.id,src.id)
            assert np.array_equal(hist[:,j,0,c],q.p01+q.p11)
            assert np.array_equal(hist[:,j,1,c],q.n01+q.n11)
    den=counts[:,None,:]
    score=hist[:,:,:,1:].mean(-1)
    errors=np.stack([den[:,:,0]-score[:,:,0],score[:,:,1]],axis=-1)
    rate=errors/np.maximum(1,den)
    avg=rate.mean(-1)
    assert avg.shape==(n,6) and np.all((avg>=0)&(avg<=1))
    return counts,hist,events,rate,avg
def grouped_curves(label,s,out,ix):
    count,hist,events,rate,avg=[a[ix] for a in out]
    totals=hist.sum(0)
    m=count.sum(0);have=(count>0).sum(0)
    meta=dict(scope=label,seed=s,n_images=len(avg),positive_n=m[0],negative_n=m[1],
              positive_images=have[0],negative_images=have[1])
    results=[];detail=[]
    for j,k in enumerate(IN):
        q=dict(meta,method=k,balanced_error=avg[:,j].mean(),
            mean_missed=rate[:,j,0].sum()/max(1,have[0]) if have[0] else np.nan,
            mean_false=rate[:,j,1].sum()/max(1,have[1]) if have[1] else np.nan,
            irregular_frames=int(np.any(events[:,j,:2]>0,axis=1).sum()))
        q.update(zip(['nonmonotone_pos','nonmonotone_neg','falls_pos','falls_neg','rises_pos','rises_neg'],events[:,j].sum(0),strict=True))
        results.append(q)
        for threshold in range(256):
            detail.append(dict(scope=label,seed=s,method=k,threshold=threshold,
                pass_pos=totals[j,0,threshold],pass_neg=totals[j,1,threshold]))
    return results,detail
def effects(scope,groups,w):
    contrasts=np.stack([w[:,:,NAMES.index(a)]-w[:,:,NAMES.index(b)] for a,b in PAIRS],axis=2).reshape(len(w),3,-1)
    assert np.array_equal(np.isfinite(contrasts),np.broadcast_to(np.isfinite(contrasts[:,:1]),contrasts.shape))
    d=contrasts.mean(1)
    values=pd.DataFrame(d).groupby(groups.to_numpy(),sort=True).mean().to_numpy()
    f,r,p,adj,size,h=signs(values)
    rec=[]
    for j,(a,b) in enumerate(PAIRS):
        for u,metric in enumerate(MET):
            pos=j*len(MET)+u
            choose=np.isfinite(d[:,pos])
            z=contrasts[choose,:,pos].mean(0) if choose.any() else np.full(3,np.nan)
            delta=z.mean();sd=z.std(ddof=1);step=T*sd/np.sqrt(3)
            enabled=bool(size[pos])
            rec.append(dict(scope=scope,A=a,B=b,metric=metric,n_images=int(choose.sum()),n_groups=size[pos],
                delta=delta,sd=sd,lo95=delta-step,hi95=delta+step,scene_delta=np.nanmean(values[:,pos]) if enabled else np.nan,
                **{'seed_'+str(s):z[i] for i,s in enumerate(SEEDS)},flips=r,extreme=f[pos],
                p_two=p[pos] if enabled else np.nan,p_holm=adj[pos] if enabled else np.nan))
    return rec,h
def directions(raw,curve):
    out=[]
    for scope in ('ALL','Concrete400_validation','LSU_test'):
        summary=raw[raw.scope==scope].groupby('method')[MET].mean()
        path=curve[curve.scope==scope].groupby('method').balanced_error.mean()
        for k in ('transition','nearest'):
            a='sr_'+k;d=summary.loc[a]-summary.loc['sr_pixel']
            e=path[a]-path['sr_pixel']
            checks=dict(iou_up=d.iou>0,utility_up=d.utility>0,connectivity_maintained=d.connected>=0,
                false_link_not_increased=d.false_link<=0,integral_down=e<0)
            out.append(dict(scope=scope,method=a,**d.to_dict(),balanced_error=e,**checks,passtest=all(checks.values())))
    return pd.DataFrame(out)
def train():
    rows=[]
    for s in SEEDS:
        path=trained(s,'pixel')
        original=[json.loads(t) for t in (path/'epochs.jsonl').read_text().splitlines()]
        for arm in ARMS:
            d=trained(s,arm)
            r=read_json(d/'done.json')
            z=[json.loads(t) for t in (d/'epochs.jsonl').read_text().splitlines()]
            assert len(z)==len(original)==6
            for prior,row in zip(original,z,strict=True):
                assert all(prior[k]==row[k] for k in ['order','augmented_lr','epoch','lr'])
                keep=int(row['epoch']==r['best_epoch'])
                row['structure_loss']=row.get('structure_loss',0.)
                assert abs(row['train_loss']-row['seg_loss']-.5*row['restoration_loss']-.1*row['structure_loss'])<2.e-5
                rows.append(dict(seed=s,arm=arm,epoch=row['epoch'],kept=keep,**{k:row[k] for k in ['train_loss','seg_loss',
                    'restoration_loss','structure_loss','val_iou','thr','fp_cut','val_fp','fp_goal','val_rgb_psnr','seconds','order','augmented_lr']}))
    return pd.DataFrame(rows)
def analyze(trial):
    mark='trial' if trial else seal()
    all_seeds=[];all_orders=[];all_curves=[];all_tests=[]
    sources={};signatures={};compact={};tables={}
    for extra in (False,True):
        code='extra' if extra else 'original'
        y=[];w=[];parts=[]
        for s in SEEDS:
            path=target(s,extra) if not trial else Path('tmp/integral_eval')/('extra' if extra else 'main')
            meta=read_json(path/'complete.json')
            assert meta['seal']==mark and bool(meta['trial'])==trial
            assert meta['methods']==NAMES and (trial or meta['seed']==s)
            assert sha(path/'levels.npz')==meta['trajectories']
            for key in ('complete.json','images.csv.gz','levels.npz','decisions.csv.gz'):
                sources[str(path/key)]=sha(path/key)
            x=pd.read_csv(path/'images.csv.gz')
            x['seed']=s
            ids=x[x.method=='bicubic'][['id','ds','group','split']].reset_index(drop=True)
            if not y:ref=ids
            else:assert ref.equals(ids)
            assert len(x)==meta['images']*21 and x.method.tolist()==NAMES*len(ids)
            assert np.array_equal(x.id.to_numpy(),np.repeat(ids.id.to_numpy(),21))
            y.append(x)
            w.append(x[MET].to_numpy().reshape(len(ids),21,len(MET)))
            parts.append(curves(path,x))
        all_data=pd.concat(y,ignore_index=True)
        input_vals=np.stack(w,axis=1)
        if not trial:
            file=DIR/(code+'.npz')
            np.savez_compressed(file,values=input_vals,**{k:np.array(ref[k].tolist()) for k in ref.columns})
            compact[str(file)]=sha(file)
        for label,ix in ([(code,np.ones(len(ids),bool))] if trial else partitions(ref,extra)):
            use=ref[ix]
            raw=all_data[all_data.id.isin(use.id)]
            mask=np.asarray(ix)
            for j,s in enumerate(SEEDS):
                agg,orders=grouped_curves(label,s,parts[j],mask)
                all_orders.extend(orders);all_curves.extend(agg)
                data=raw[raw.seed==s]
                for k,g in data.groupby('method',sort=False):
                    summary=aggregate(g)
                    summary['restored_fraction']=0. if k=='bicubic' else 1.
                    all_seeds.append(dict(scope=label,seed=s,method=k,**summary))
            rec,h=effects(label,use.group,input_vals[mask]);all_tests.extend(rec)
            signatures[label]=h
    runs=pd.DataFrame(all_seeds);summary=intervals(runs,['scope','method'])
    curve=pd.DataFrame(all_curves);order=pd.DataFrame(all_orders)
    tests=pd.DataFrame(all_tests)
    scopes=2 if trial else 15
    assert len(runs)==scopes*63 and len(curve)==scopes*18 and len(order)==scopes*18*256
    assert len(summary)==scopes*21 and len(tests)==scopes*282
    print(len(runs),len(summary),len(curve),len(order),len(tests))
    if trial:
        print('curve replay and paired shapes passed')
        return
    direction=directions(runs,curve);training=train()
    for tag,tbl in [('seeds',runs),('summary',summary),('effects',tests),('trajectory',curve),('levels',order),
                         ('checks',direction),('training',training)]:
        f=TABLE/('integral_'+tag+'.csv');tbl.to_csv(f,index=False,float_format='%.16g')
        tables[str(f)]=sha(f)
    write_json(DIR/'analysis.json',dict(seal=mark,matrices=compact,sources=sources,tables=tables,signs=signatures,
          methods=NAMES,fields=MET))
    print(direction.to_string(index=False))
    print(runs[(runs.scope=='ALL')&runs.method.isin(IN)].groupby('method')[MET].mean().to_string())
if __name__=='__main__':analyze('--trial' in sys.argv)
