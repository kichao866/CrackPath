"""Budget selection and factorial contrasts. Figures 4 and 6."""
from figure_comparisons import *
from budgets import POLICIES,QUOTAS
LINE=dict(random=('o','--'),low_confidence=('v','-.'),direct_gain=('D',':'),local_entropy=('P','-.'),global_entropy=('^','--'),budget=('s','-'))
def mark(method):
    marker,ls=LINE[method]
    return dict(color=PALETTE[method],marker=marker,linestyle=ls,linewidth=1.5 if method=='budget' else 1.,
                markersize=4.2 if method=='budget' else 3.5,markeredgewidth=.4,markeredgecolor='white',zorder=4 if method=='budget' else 2)
def lines(ax,values,order,offset=False):
    for k,method in enumerate(order):
        q=values[values.method==method].groupby('budget').value.mean().sort_index()
        assert q.index.tolist()==QUOTAS
        offset_x=(k-2.5)*.8 if offset else 0.
        ax.plot(q.index+offset_x,q.values,**mark(method))
    ax.set_xticks(QUOTAS);ax.set_xlim(-4,104)
    ax.grid(axis='y');ax.set_xlabel('Restoration budget (%)')
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
def budget():
    data=table('random_expectation')
    order=['random','low_confidence','global_entropy','local_entropy','direct_gain','budget']
    assert set(order)==set(POLICIES)
    fig=figure(145)
    gs=fig.add_gridspec(2,2,left=.107,right=.965,top=.839,bottom=.105,wspace=.32,hspace=.64)
    sources=[]
    for j,scope in enumerate(['ID','OOD']):
        sub=data[(data.scope==scope)&(data.metric=='utility')].copy()
        sub['value']=1000*sub.advantage
        sub['panel']='ab'[j];sources.append(sub)
        a=fig.add_subplot(gs[0,j])
        title(a,'ab'[j],SHORT[scope]+' selection benefit')
        a.axhline(0,color=INK,lw=.65)
        lines(a,sub,order)
        a.set_ylabel('ΔU vs random expectation  × 1,000',labelpad=3,fontsize=6.55)
    c=fig.add_subplot(gs[1,0])
    title(c,'c','Paired benefit at 50%')
    order2=order[::-1]
    y=rows(c,order2,False,.7)
    focus=data[(data.scope=='ALL')&(data.metric=='utility')&(data.budget==50)].copy()
    focus['value']=1000*focus.advantage;focus['panel']='c';sources.append(focus)
    c.axvline(0,color=INK,lw=.65)
    for i,m in enumerate(order2):
        vals=focus[focus.method==m].sort_values('seed').value
        assert len(vals)==3
        col=PALETTE[m]
        errbar(c,vals,y[i],col,LINE[m][0])
        c.scatter(vals,y[i]+.24+np.array([-.05,0,.05]),c=col,s=5.,edgecolors='none',alpha=.8,zorder=3)
    c.set_yticks(y,[str(order.index(m)+1) for m in order2]);c.set_ylabel('Policy (legend order)')
    c.set_xlabel('ΔU vs random expectation  × 1,000')
    d=fig.add_subplot(gs[1,1]);title(d,'d','Measured time per observation')
    t=table('timing')
    t=t[t.bs==4].rename(columns={'selector':'method'})
    extremes=t[t.budget.isin([0,100])].copy()
    assert len(extremes)==6 and (extremes.method=='budget').all()
    t=pd.concat([t]+[extremes.assign(method=m) for m in order if m!='budget'],ignore_index=True)
    t['value']=t.mean_ms;t['panel']='d';sources.append(t)
    lines(d,t,order)
    d.set_ylabel('Wall time (ms per image)')
    handles=[Line2D([],[],label=f'{i+1}  {DISPLAY[x]}',**mark(x)) for i,x in enumerate(order)]
    row_legend(fig,handles,.982,3)
    save(fig,'04_budget',pd.concat(sources,ignore_index=True),'Priority ranking and time at equal numbers of restored images.',
       'Utility minus the exact finite-population expectation for random selection within each dataset. Random is the realised fixed-seed draw. Zero and full recovery give identical choices. Lines connect the means of three seeds. Panel c shows all six sets pooled, individual seeds above paired means with 95% Student t intervals. Panel d measures actual conditional inference on common validation cohorts with batch size four. Shared GPU load affects timing.',
       source='random_expectation_seeds.csv and timing_seeds.csv')
def ablation():
    controls=['no_state','no_graph','plain','no_I','matched','separate','independent','pair']
    x=one_frame(table('graph'),['crackpath']+controls)
    # Positive values indicate a higher score for the full model throughout both rows.
    d=contrasts(tidy(x),controls,'crackpath')
    for f in COLS:d['delta_'+f]*=-1
    upper=d[['seed','method','budget','scope']].copy()
    upper['section']='full_minus_control'
    for f in ['iou','connected','false_link','utility']:upper[f]=d['delta_'+f]
    factors=['S','G','D','SG','SD','GD','SGD']
    f=table('factorial')
    f=f[(f.scope=='ALL')&(f.budget==50)].copy().rename(columns={'effect':'method'})
    assert len(f)==21 and set(f.method)==set(factors)
    f['section']='factorial_effect'
    fig=figure(157)
    gs=fig.add_gridspec(2,3,left=.239,right=.973,wspace=.26,top=.87,bottom=.172,hspace=.36,height_ratios=[8,7])
    metrics=['iou','connected','false_link']
    titles=['Mask overlap','Connection','False links']
    for i,(data,methods) in enumerate([(upper,controls),(f,factors)]):
        for j,key in enumerate(metrics):
            a=fig.add_subplot(gs[i,j])
            title(a,'abcdef'[i*3+j],titles[j]+('  /  full' if i==0 else '  /  half'))
            y=rows(a,methods,j==0,.6);a.axvline(0,c=INK,lw=.65)
            a.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1.,2.,2.5,5.,10.]))
            for m,v in zip(methods,y):
                values=data[data.method==m].sort_values('seed')[key]
                assert len(values)==3
                errbar(a,100*values,v,[BLUE,TEAL,RED][j],'osD'[j],3.55)
            if i==1:a.set_xlabel('Marginal effect (pp)')
            else:a.axhline(2.5-.0,c=LIGHT,lw=.55)
            if i==1 and j==0:a.set_yticks(y,['State (S)','Graph (G)','Decision (D)','S × G','S × D','G × D','S × G × D'])
    fig.text(.038,.966,'Full model minus each control',fontsize=8.2,weight='bold',va='top')
    fig.text(.974,.966,'100% restoration   /   4,502 images',fontsize=6.75,color=GRAY,va='top',ha='right')
    fig.text(.038,.08,'Bottom row     Balanced factorial effects at 50% restoration',fontsize=7.2,weight='bold')
    fig.text(.038,.041,'Points show means with 95% intervals over three seeds. A positive change in false links indicates more errors.',color=GRAY,fontsize=6.5)
    save(fig,'06_ablation',pd.concat([upper,f[upper.columns]],ignore_index=True),
         'Removal contrasts and factor effects answer different questions about the three modules.',
         'a–c, full model minus control, in percentage points. d–f, difference between the positive and negative cells of each signed factorial contrast, using the eight design cells at 50% allocation. D absent means random allocation. Higher values favour the full model for IoU and connectivity, whereas increased false links are harmful. Two-sided Student t intervals reflect three starts.',
         source='graph_seeds.csv and factorial_seeds.csv, six primary test domains')
if __name__=='__main__':
    for k in sys.argv[1:] or ['budget','ablation']:globals()[k]()
