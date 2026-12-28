"""Interpretable diagnostics of bounded search, interaction prediction, transition heads and post-branch training."""
from figure_comparisons import *
from interaction_audit import LABELS
def mlegend():
    return [Line2D([],[],marker=k,label=lab,ls='',ms=4.2,color=c) for k,c,lab in [('o',TEAL,'Estimated score'),('s',GOLD,'Uses reference labels')]]
def search():
    x=table('exhaustive');s=table('search')
    g=x[x.scope=='ALL'].copy()
    data=g[g.method!='ideal_iou'].copy()
    base=g[g.method=='bicubic'].set_index('seed').utility
    data['gain']=1000*(data.utility-data.seed.map(base))
    f=figure(159)
    a=f.add_axes([.242,.596,.335,.296])
    title(a,'a','Utility gain over base')
    labels={'independent':'Independent','pair':'Pair search','exact_pair':'Exact pair search','crackpath':'CrackPath',
            'exact_multi':'Exact full search','ideal_singles':'True singletons','ideal_edges':'True edge terms',
            'ideal_library':'Best in library','ideal_full':'Best of all subsets'}
    order=list(labels)
    points=rows(a,[labels[m] for m in order],True,.69)
    li=points[4]-.5
    a.axhline(li,lw=.8,color=GRAY)
    a.axvline(0,lw=.6,color=INK)
    for m,y in zip(order,points):
        t=data[data.method==m];ref=m.startswith('ideal_')
        col=GOLD if ref else TEAL
        errbar(a,t.gain,y,col,'s' if ref else 'o',size=3.9)
    a.set_xlabel('ΔU × 1,000')
    d=s[s.scope=='ALL']
    ax=f.add_axes([.711,.596,.245,.296])
    title(ax,'b','Exact search')
    series=['pair_search_error','search_error','exact_help_fraction','exact_harm_fraction']
    lab=['Pair miss','Full miss','Improved','Worsened']
    yy=rows(ax,lab,True,.63)
    for j,(key,y) in enumerate(zip(series,yy)):
        errbar(ax,d[key]*100,y,[BLUE,TEAL,TEAL,RED][j])
    ax.axhline(yy[1]-.5,lw=.65,color=GRAY)
    ax.set_xlabel('Images (%)')
    row_legend(f,mlegend(),.985)
    cols=['true_linear','true_pair','true_other','true_switch']
    meaning=['Singletons','Modelled edges','Other terms','Net effect']
    doms=['ID','OOD','ALL']
    sources=[]
    for j,sc in enumerate(doms):
        ax=f.add_axes([.216+j*.257,.145,.215,.273])
        title(ax,'cde'[j],SHORT[sc])
        yy=rows(ax,meaning,j==0,.65)
        if j:ax.tick_params(axis='y',labelleft=False)
        ax.axvline(0,color=GRAY,ls='--',lw=.7)
        ax.axhline(yy[2]-.5,lw=.6,color=LIGHT)
        v=s[s.scope==sc]
        for i,(key,y) in enumerate(zip(cols,yy)):
            avalues=v[key].to_numpy()*1000
            colour=[BLUE,GOLD,PURPLE,TEAL][i]
            errbar(ax,avalues,y,colour,'D' if i==3 else 'o',interval=False,size=4.1)
            for seed,value in zip(v.seed,avalues):sources.append((seed,sc,key,value))
        ax.set_xlabel('ΔU × 1,000')
    axes=f.axes[-3:];lim=max(max(abs(x) for x in ax.get_xlim()) for ax in axes)
    for ax in axes:
        ax.set_xlim(-lim,lim);ax.xaxis.set_major_locator(MaxNLocator(nbins=4,symmetric=True))
    f.text(.04,.044,'c–e   Change from independent to multi-region decisions. Small points show individual seeds. Larger symbols show means.',fontsize=6.45,color=GRAY)
    out=pd.concat([data[['seed','scope','method','gain']].assign(panel='a'),
                   d[['seed','scope']+series].assign(panel='b'),
                   pd.DataFrame(sources,columns=['seed','scope','effect','effect_x1000']).assign(panel='cde')],ignore_index=True)
    save(f,'12_search',out,'Exhaustive ranking and exhaustive true utility answer different questions.',
         'a, mean and Student t 95% interval over three seeds. Reference-based plans are non-deployable. The exact pair and full searches enumerate all subsets under their learned objectives. b, a miss is a predicted score gap above 1e-7. Improved and worsened compare measured utility under exhaustive full scoring to the original limited search at 1e-5. c–e, exact difference decomposition relative to independently selected positive gains. Other terms include pairs outside the graph, higher-order effects and non-linearity of the utility.',
         source='exhaustive_seeds.csv and search_seeds.csv')
def confusion_image(ax,t,key,names,lab,ttl):
    pivot=t[t.task==key].pivot_table(index='actual',columns='predicted',values='count',aggfunc='sum').reindex(index=names,columns=names).fillna(0)
    cnt=pivot.to_numpy();den=cnt.sum(1)
    pct=np.divide(100*cnt,den[:,None],out=np.full_like(cnt,np.nan,dtype='float64'),where=den[:,None]>0)
    colors=LinearSegmentedColormap.from_list('observed',['#F4F7F8','#80C1B5','#006761'])
    title(ax,*ttl)
    ax.imshow(pct,interpolation='none',aspect='equal',vmin=0,vmax=100,cmap=colors)
    for r,c in np.ndindex(pct.shape):
        n=pct[r,c]
        text='—' if not np.isfinite(n) else ('<0.1' if 0<n<.05 else f'{n:.1f}')
        ax.text(c,r,text,ha='center',va='center',fontsize=6.3,color=WHITE if n>60 else INK)
    ax.set_xticks(range(4),lab)
    ax.set_yticks(range(4),lab)
    ax.set_xlabel('Predicted')
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0)
    return int(den.sum())
WHITE='white'
def heads():
    # Keep binary strings such as 01 as strings when loading the combined rows.
    c=pd.read_csv(TABLE/'local_confusion_seeds.csv',dtype={'actual':str,'predicted':str})
    c=c[c.scope=='ALL'].copy()
    reg=table('local_regression');reg=reg[reg.scope=='ALL'].copy()
    fig=figure(143)
    labels=['00','01','10','11']
    options=[('path',labels,labels,('a','Positive paths')),('non_link',labels,labels,('b','Negative pairs')),
             ('interaction',LABELS,['Add.','Syn.','Red.','Con.'],('c','Edge effects'))]
    for i,params in enumerate(options):
        ax=fig.add_axes([.071+i*.328,.565,.245,.344])
        n=confusion_image(ax,c,*params)
        if i==0:ax.set_ylabel('Measured')
        ax.text(.5,-.303,f'{n:,} observations',transform=ax.transAxes,color=GRAY,ha='center',fontsize=6.35)
    order=['node','interaction','pair_additive','pair_interactive','node_sum','pair_sum','multi_pred','score']
    names=['Singleton','Interaction','Pair additive','Pair with interaction','Set, node sum','Set, pair sum','Set, group head','Set, mixed score']
    for i,(key,name) in enumerate(zip(['rho','nontrivial_sign_accuracy'],['Rank correlation','Sign accuracy'])):
        ax=fig.add_axes([.222+i*.409,.111,.331,.302])
        title(ax,'de'[i],name)
        if not i:ax.axvline(0,lw=.6,color=GRAY)
        yy=rows(ax,names,i==0,.6)
        if i:ax.tick_params(axis='y',labelleft=False)
        for j in (1,3):ax.axhline(yy[j]-.5,color=LIGHT,lw=.72)
        for j,(h,y) in enumerate(zip(order,yy)):
            vals=reg[reg['head']==h][key]*(100 if i else 1)
            assert len(vals)==3
            errbar(ax,vals,y,[TEAL,GOLD,GRAY,BLUE,GRAY,BLUE,PURPLE,TEAL][j])
        ax.set_xlabel(['Spearman ρ','Correct sign for |target| > 0.00001 (%)'][i])
    fig.text(.042,.025,'a–c   Row percentages.  Add., near-additive     Syn., synergy     Red., redundancy     Con., conflict',fontsize=6.35,color=GRAY)
    save(fig,'16_predictors',pd.concat([c,reg],ignore_index=True),'The heads are evaluated separately from the masks assembled by their deployment policy.',
         'a–b, rows pool path-to-region votes across three seeds, not distinct routes. Two bits encode before and after connectivity. c, all proposed graph edges. Rows give percentages of assignments within each measured class. d–e, correlations over non-padded observations and sign accuracy for effects larger than 1e-5 in magnitude. The final four heads use proposals containing at least three nodes. Intervals are 95% Student t over three seeds.',
         source='local_confusion_seeds.csv and local_regression_seeds.csv')
def adaptation():
    x=table('branch')
    keep=x[(x.scope.isin(['ALL','ID','OOD']))&(x.budget.isin([50,100]))].copy()
    meth=['finetune','crackpath','transfer_only','shared_standard','shared_guard','specialized_standard','specialized_guard']
    labs=['Direct SR fine-tune','Primary CrackPath','Transfer only','Shared, standard','Shared, risk','Specialized, standard','Specialized, risk']
    z=keep[keep.budget==100]
    fig=figure(134)
    for j,(field,tit) in enumerate(zip(['iou','connected','false_link'],['Overlap','Path connection','False links'])):
        ax=fig.add_axes([.227+j*.259,.566,.21,.317])
        title(ax,'abc'[j],tit)
        y=rows(ax,labs,j==0,.66)
        if j:ax.tick_params(axis='y',labelleft=False)
        ax.axvline(0,color=GRAY,lw=.6)
        for i,(name,v) in enumerate(zip(meth,y)):
            for k,sc in enumerate(['ID','OOD']):
                d=z[z.scope==sc].pivot(index='seed',columns='method',values=field)
                delta=(d[name]-d['bicubic'])*100
                errbar(ax,delta,v+.157-k*.314,[BLUE,RED][k],['o','s'][k],size=3.3)
        for i in [2,4]:ax.axhline(y[i]-.5,color=LIGHT,lw=.66)
        ax.set_xlabel('Δ vs base (pp)')
    row_legend(fig,[Line2D([],[],color=k,marker=m,label=l,ls='') for k,m,l in [(BLUE,'o','In-domain'),(RED,'s','External')]],.983)
    for j,scope in enumerate(['ID','OOD','ALL']):
        ax=fig.add_axes([.227+j*.259,.126,.21,.265])
        title(ax,'def'[j],SHORT[scope])
        y=rows(ax,labs[3:],j==0,.59)
        if j:ax.tick_params(axis='y',labelleft=False)
        ax.axvline(0,lw=.6,color=GRAY)
        for i,(name,v) in enumerate(zip(meth[3:],y)):
            for k,q in enumerate([50,100]):
                d=keep[(keep.scope==scope)&(keep.budget==q)].pivot(index='seed',columns='method',values='utility')
                errbar(ax,1000*(d[name]-d.crackpath),v+.133-k*.266,[GOLD,TEAL][k],['s','o'][k],size=3.4)
        ax.set_xlabel('ΔU vs primary × 1,000',fontsize=6.55)
    row_legend(fig,[Line2D([],[],color=k,marker=m,label=l,ls='') for k,m,l in [(GOLD,'s','50% budget'),(TEAL,'o','100% budget')]],.046)
    save(fig,'14_specialization',keep,'Differences between a shared and a fine-tuned restoration branch are measured at matched joint-training lengths.',
        'Exploratory 2 by 2 study. The original primary remains fixed. Top row compares each result with the same base before restoration at 100%. Bottom panels compare with the original primary at equal quota. Shared and specialized use the same six joint epochs within the factorial study, paired initial states within branch, and fixed inference settings. Intervals are derived from paired differences over three seeds.',
        source='branch_seeds.csv')
if __name__=='__main__':
    for key in sys.argv[1:] or ['search','heads','adaptation']:globals()[key]()
