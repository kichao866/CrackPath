"""Verify paired training and probability replay, then summarize the controlled SR experiment."""
from common import *
from journal_lock import PLAN,ARMS,BASE,folder,sha,lock_weights,MAIN,RAW
from journal_fit import model,calibration
from journal_eval import METHODS
from analysis_tables import write,intervals,load,reduce_frame,aggregate,pair_frame,formal_pvalues,scopes
from predictions import Reader
import pandas as pd,torch,sys
CORE=['iou','connected','false_link','new_break','utility','cldice','fp','fn']
def traces(s):
    selected={};order={};cal=[]
    reference,original,weights=model('fixed',s,device='cpu')
    val_area=None
    for arm in ARMS:
        path=folder(arm,s);c=read_json(path/'config.json');d=read_json(path/'done.json')
        seg,sr,b=model(arm,s,device='cpu',trained=True)
        assert b['seed']==s and c['arm']==b['arm']==arm
        rows=[json.loads(v) for v in (path/'epochs.jsonl').read_text().splitlines()]
        assert len(rows)==6 and [r['epoch'] for r in rows]==list(range(1,7))
        idx=np.argmax([r['val_iou'] for r in rows])
        best=rows[idx]
        assert d['best_epoch']==b['epoch']==best['epoch'] and d['best']==b['val_iou']==best['val_iou']
        assert sha(path/'best.pt')==d['sha256'] and sha(path/'hist.npz')==d['histogram']
        counts=np.load(path/'hist.npz')['hist']
        assert counts.sum()==408*512**2
        assert int(counts[1].sum())==weights['val_tp']+weights['val_fn']
        vals=calibration(counts,weights['val_fp'])
        assert all(b[k]==best[k]==v for k,v in vals.items())
        for r in rows:
            assert math.isclose(r['train_loss'],r['seg_loss']+.5*r['restoration_loss'],rel_tol=2.e-5)
        order[arm]=[(r['order'],r['augmented_lr']) for r in rows]
        def change(net,start):
            diff=[(v.float()-start.state_dict()[k].float()).square().sum().item() for k,v in net.state_dict().items() if v.is_floating_point()]
            return math.sqrt(sum(diff))
        delta=change(sr,original)
        assert (delta>0)==(arm=='joint')
        movement=change(seg,reference)
        assert movement>0
        cal.append(dict(seed=s,arm=arm,epoch=best['epoch'],**vals,restorer_l2=delta,segmentation_l2=movement,
            val_rgb_psnr=best['val_rgb_psnr'],val_rgb_mae=best['val_rgb_mae'],wall_s=sum(r['seconds'] for r in rows),
            peakMB=max(r['peakMB'] for r in rows)))
        selected[arm]=dict(thr=b['thr'],fp_cut=b['fp_cut'],epoch=b['epoch'])
    assert order['fixed']==order['joint'] and len(set(order['joint']))==6
    return selected,cal
def validate(s,choices,seal):
    d=RAW/str(s);info=read_json(d/'complete.json')
    assert info['images']==6327 and info['methods']==METHODS and info['seal']==seal and not info['trial']
    for arm in ARMS:
        v=info[arm]
        assert v['thr']==choices[arm]['thr'] and v['matched']==choices[arm]['fp_cut'] and v['epoch']==choices[arm]['epoch'] and v['val_hist_check']
    t=pd.read_csv(d/'images.csv.gz')
    cuts={'bicubic':read_json(MAIN/str(s)/'complete.json')['threshold']}
    for arm in ARMS:
        for m in ['sr','fp','transfer','union']:
            cuts[m+'_'+arm]=choices[arm]['thr'] if m=='sr' else choices[arm]['fp_cut'] if m=='fp' else cuts['bicubic']
    f=np.load(d/'hist.npz')
    group=t.groupby(['ds','split','method'])[['tp','fp']].sum()
    assert len(group)==len(f['keys'])
    hist={k:np.zeros((2,256),np.int64) for k in ARMS}
    for (ds,split,method),counts in zip(f['keys'],f['counts'],strict=True):
        fp,tp=counts[:,cuts[method]:].sum(1)
        assert (tp,fp)==tuple(group.loc[(ds,split,method)])
        if split=='val' and method.startswith('sr_'):hist[method[3:]]+=counts
    for arm in ARMS:assert np.array_equal(hist[arm],np.load(folder(arm,s)/'hist.npz')['hist'])
    # Recheck stored binary predictions independently of graph outputs and inference.
    with Reader(d) as masks, Reader(MAIN/str(s)) as original:
        for uid in t.id.unique():
            a=masks.read(uid,'bicubic')
            assert np.array_equal(a,original.read(uid,'bicubic'))
            for arm in ARMS:
                y=masks.read(uid,'sr_'+arm)
                union=masks.read(uid,'union_'+arm)
                edit=masks.read(uid,'transfer_'+arm)
                assert np.array_equal(union,a|y)
                assert ((edit==a)|(edit==y)).all()
                z=masks.read(uid,'fp_'+arm)
                assert ((z<=y).all() if cuts['fp_'+arm]>cuts['sr_'+arm] else (y<=z).all())
    return len(group)
def pixel_quality(seed):
    x=pd.read_csv(RAW/str(seed)/'decisions.csv.gz')
    assert len(x)==6327 and x.id.is_unique
    for arm in ARMS:
        assert x[arm+'_nodes'].between(0,14).all() and x[arm+'_edges'].between(0,42).all()
        assert x[arm+'_selection'].between(0,2**x[arm+'_nodes']-1).all()
        for lab,g in scopes(x[x.split.isin(['test','external'])]):
            n=len(g)*512**2*3
            sse=int(g[arm+'_sse'].sum())
            sae=int(g[arm+'_sae'].sum())
            assert sse>0 and sse>=sae
            yield dict(seed=seed,scope=lab,arm=arm,n_images=len(g),pooled_psnr=10*np.log10(255.**2*n/sse),
                pooled_mae=sae/n,changes=(g[arm+'_selection']>0).sum()/len(g),nodes=g[arm+'_nodes'].mean())
def merge():
    x=load(RAW);ref=load(MAIN)
    group=load(Path('results/branch_evaluation'))
    key=['id','group','ds','seed']
    match=['tp','fp','fn','p01','n01','p10','n10','iou','false_link','connected']
    for table in [group,ref]:
        a=table.query("method=='bicubic'").set_index(key)[match].sort_index()
        b=x.query("method=='bicubic'").set_index(key)[match].sort_index()
        pd.testing.assert_frame_equal(a,b)
    a=group.query("method=='finetune'").set_index(key)
    b=load(Path('results/segmentation/finetune')).set_index(key)
    assert (a[['tp','fp','fn']].sort_index()==b[['tp','fp','fn']].sort_index()).all().all()
    x=pd.concat([x,ref[ref.method.isin(['crackpath','union','real','learned_fusion'])],a.reset_index()],ignore_index=True)
    assert len(x)==5801*3*14 and not x.duplicated(key+['method']).any()
    for combo in ['p00 p01','p10 p11','n00 n01','n10 n11']:
        assert x[combo.split()].sum(1).groupby([x.id,x.seed]).nunique().eq(1).all()
    return x
def report():
    seal=lock_weights()
    identity=[];result=[];hists=0
    for s in SEEDS:
        c,v=traces(s);identity.extend(v)
        hists+=validate(s,c,seal);result.extend(pixel_quality(s))
        print(s,'weights, histogram and graph decisions checked',flush=True)
    t=pd.DataFrame(result)
    write(pd.DataFrame(identity),'joint_sr_calibration')
    write(t,'joint_quality_seeds')
    write(intervals(t,['scope','arm']),'joint_quality_summary')
    x=merge()
    out=[];checks=[]
    for seed,g in x.groupby('seed'):out.extend(reduce_frame(g,seed,'joint_sr'))
    tab=pd.DataFrame(out)
    assert len(tab)==420
    write(tab,'joint_sr_seeds')
    write(intervals(tab),'joint_sr_summary')
    for a,others in PLAN['evaluation']['contrast_families'].items():checks.extend(pair_frame(x,a,others,'joint_sr',CORE))
    pair=formal_pvalues(checks)
    assert pair.query("scope=='ALL'").shape[0]==8*13
    write(pair,'paired_joint_sr')
    print(tab.query("scope=='ALL'").groupby('method')[CORE].mean().round(5).to_string(),flush=True)
    print(t.query("scope=='ALL'").groupby('arm').mean(numeric_only=True).round(5).to_string(),flush=True)
    write_json('results/audit/joint_sr.json',dict(seal=seal,training_rows=36,matched_epochs=18,n_models=len(identity),
        histogram_groups=hists,mask_ids=6327*3,binary_union_checks=6327*3*2,score_pairs=len(pair),full_mask_count=6327*3*9,
        tables={k:sha('results/stats/'+k+'.csv') for k in ['joint_sr_calibration','joint_quality_seeds','joint_quality_summary',
                'joint_sr_seeds','joint_sr_summary','paired_joint_sr']}))
if __name__=='__main__':
    torch.set_num_threads(1)
    if '--check' in sys.argv:
        print('expected comparisons',sum(map(len,PLAN['evaluation']['contrast_families'].values())))
        assert len(METHODS)==9
        k=['tp','fp','fn','connected','false_link']
        q=load(Path('results/branch_evaluation')).query("method=='finetune'").set_index(['id','seed'])[k].sort_index()
        z=load(Path('results/segmentation/finetune')).set_index(['id','seed'])[k].sort_index()
        pd.testing.assert_frame_equal(q,z);print('checked original finetune',len(q))
    else:report()
