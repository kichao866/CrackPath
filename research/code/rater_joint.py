"""Post hoc shared-choice bound in three raster scenarios. This selector has reference access.
Full verification enumerates every feasible mask. --compact checks the candidate
witnesses and paired summaries. Use rater_reader.py for full enumeration of the displayed counterexample.
"""
from rater_stats import *
from collections import defaultdict
import gzip
FILE=P+'common.csv.gz'
CP='results/stats/rater_common.csv'
def generate():
    opt=defaultdict(dict)
    for r in frame('choices'):
        opt[r['id'],int(r['seed']),r['arm'],r['space']][r['mark']]=r
    with np.load(ROOT/(P+'cube.npz')) as z:u=z['u'];offset=z['offset']
    group=counts()[0];idx=0
    for s in seeds:
        with np.load(ROOT/(P+f'images_{s}.npz')) as z:d={k:z[k] for k in z.files}
        for i,k in enumerate(d['id']):
            arm=d['arm'][i]
            n=int(d['n'][i]);total=1<<n
            lib=np.sort(d['sub'][i,:d['s'][i]].astype('int64'))
            gain=u[offset[idx]:offset[idx+1]]-u[offset[idx]]
            idx+=1
            assert gain.shape==(total,3)
            for space,ids in [('all',np.arange(total)),('library',lib)]:
                q=gain[ids];best=q.max(0)
                r=opt[k,s,arm,space]
                assert all(best[j]==float(r[t][t]) for j,t in enumerate(refs))
                first=int(r['original']['bits'])
                feasible=np.all(q>=0,axis=1)
                assert feasible[0] and ids[0]==0 and (best>=0).all()
                # Constrained minimax additive regret with integer tie-break.
                regret=np.max(best-q,axis=1)
                first_r=(best-gain[first]).max()
                chosen=ids[feasible][regret[feasible].argmin()]
                achieved=gain[chosen]
                worst=(best-achieved).max()
                eligible=ids[feasible]
                assert (achieved>=0).all() and worst>=0
                # A second check enumerates the simultaneous lower bound on each coordinate.
                # Use subtraction on both sides to preserve the same floating-point ties.
                loss=best.reshape(3,1)-q.T
                assert not np.logical_and.reduce((loss<worst),axis=0)[feasible].any()
                assert np.logical_and.reduce((loss<=worst),axis=0)[feasible].nonzero()[0][0]==np.searchsorted(eligible,chosen)
                row=dict(id=k,group=group[k]['group'],seed=s,arm=arm,space=space,n=len(ids),admissible=int(feasible.sum()),
                     first=first,chosen=int(chosen),first_harm=int(gain[first].min()<-1.e-5),first_regret=first_r,
                     regret=worst,none=int(chosen==0),same=int(first==chosen),unanimous=int(worst<=1.e-5))
                for j,t in enumerate(refs):row.update({t+'_best':best[j],t+'_achieved':achieved[j],t+'_first':gain[first,j]})
                yield row
    assert idx==468
def save_table(name,table,write):
    path=ROOT/name
    if write and not path.exists():
        with (gzip.open if name.endswith('.gz') else open)(path,'xt',encoding='utf8',newline='') as g:
            writer=csv.DictWriter(g,list(table[0]))
            writer.writeheader();writer.writerows(table)
    for a,b in zip(table,rows(name),strict=True):
        assert set(a)==set(b)
        for k,v in a.items():
            if isinstance(v,(float,np.floating)):assert math.isclose(float(b[k]),float(v),abs_tol=1.e-11,rel_tol=1.e-10)
            else:assert str(v)==b[k]
def audit(compact,write):
    assert not write or not compact
    if not compact:save_table(FILE,list(generate()),write)
    opts={(r['id'],int(r['seed']),r['arm'],r['space'],r['mark']):r for r in frame('choices')}
    totals=list(rows(FILE));assert len(totals)==936
    variations=defaultdict(list)
    for r in totals:
        who=(r['id'],int(r['seed']),r['arm'],r['space'])
        old=opts[who+('original',)]
        first=int(old['bits'])
        assert first==int(r['first'])
        best=np.array([float(opts[who+(k,)][k]) for k in refs])
        original=np.array([float(old[k]) for k in refs])
        assert all(float(r[k+'_best'])==best[i] and float(r[k+'_first'])==original[i] for i,k in enumerate(refs))
        common=np.array([float(r[k+'_achieved']) for k in refs])
        assert np.all((common>=0)&(common<=best))
        assert (best-common).max()==float(r['regret'])
        assert (best-original).max()==float(r['first_regret'])
        assert int(r['first_harm'])==int(original.min()<-1.e-5)
        assert int(r['none'])==int(int(r['chosen'])==0)
        assert int(r['same'])==int(int(r['chosen'])==first)
        assert int(r['unanimous'])==int(float(r['regret'])<=1.e-5)
        if int(r['same']):assert np.all(original==common)
        if int(r['none']):assert not common.any()
        if np.min(original)>=0:assert float(r['regret'])<=float(r['first_regret'])
        variations[r['arm'],r['space']].append(r)
    ids,g=counts()
    boot=sample(len(g))
    output=[]
    for arm,area in product(arms,['all','library']):
        seq=variations[arm,area]
        assert len(seq)==156==len(set((r['id'],r['seed']) for r in seq))
        rec=dict(arm=arm,space=area,observations=len(seq))
        group=[g.index(r['group']) for r in seq]
        def col(k):return np.array([float(q[k]) for q in seq])
        for f in ['n','admissible','first_harm','none','same','unanimous']:rec[f]=int(col(f).sum())
        for f in ['first_regret','regret']:
            rec[f]=col(f).mean();rec[f+'_max']=col(f).max()
            summary(rec,f+'_ci',boot@np.bincount(group,col(f)),boot@np.bincount(group))
        for m in refs:
            best=col(m+'_best');gain=col(m+'_achieved')
            rec[m+'_best']=best.mean()
            rec[m+'_achieved']=gain.mean()
            rec[m+'_kept']=gain.sum()/best.sum()
            summary(rec,m+'_ci',boot@np.bincount(group,gain),boot@np.bincount(group,best))
        output.append(rec)
    save_table(CP,output,write)
    audit=read(P+'verified.json')
    assert sum(t['n'] for t in output)==audit['results']['subsets']+audit['results']['library']
    keep=[FILE,CP,P+'verified.json','code/rater_joint.py']
    result=dict(status='Post hoc sensitivity analysis with three related reference scenarios, exact scores required at choice time.',
      files={k:sha(k) for k in keep},scored=936,settings=len(output))
    doc=ROOT/(P+'joint.json')
    if write and not doc.exists():doc.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    assert result==read(P+'joint.json')
    print(len(totals),'checked choices',len(output),'summaries')
if __name__=='__main__':audit('--compact' in sys.argv,'--write' in sys.argv)
