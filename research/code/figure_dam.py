"""Three locked pipelines at one site, paired with their own pre-restoration branch."""
from visual_style import *
TESTS={'primary':'Original','multi':'Multiscale','complement':'New post branch'}
COMPARE={'bicubic':'Bicubic','real':'Restored only','union':'Union','graph':'Graph','expanded':'Graph + rule','guarded':'Graph + guard'}
COL={'primary':BLUE,'multi':TEAL,'complement':PURPLE}
def chart():
    data=pd.read_csv(TABLE/'dam_seeds.csv')
    assert len(data)==81 and set(data.scope)=={'DamCrack'}
    frame=data.set_index(['experiment','method']).sort_index()
    info=read_json('results/audit/dam_annotation.json');n=read_json('results/audit/dam_screen.json')['kept']
    assert set(data.n_images)=={n}
    outcome='Crack class' if info['target']=='crack' else 'Mixed damage masks'
    f=figure(185)
    panels=f.add_gridspec(2,3,left=.222,right=.968,top=.885,bottom=.165,height_ratios=[2.1,1],wspace=.25,hspace=.41)
    rows=[]
    for c,(k,name) in enumerate([('micro_iou','Pooled IoU'),('connected','Path connection'),('false_link','False links')]):
        a=f.add_subplot(panels[0,c]);b=f.add_subplot(panels[1,c])
        title(a,'abc'[c],name)
        title(b,'def'[c],name+' change')
        labels=[];positions=[];y=0
        for j,(pipeline,label) in enumerate(TESTS.items()):
            if j:
                a.axhline(y-.5,lw=.75,color=LIGHT)
                b.axhline(j-.5,lw=.75,color=LIGHT)
            color=COL[pipeline]
            start=y
            for method,shown in COMPARE.items():
                subset=frame.loc[(pipeline,method)].sort_values('seed')
                assert len(subset)==3
                x=subset[k].to_numpy()*100
                positions.append(y)
                if method=='bicubic':labels.append(label+'   /   base')
                else:labels.append(shown)
                if np.isfinite(x).all():
                    a.plot([min(x),max(x)],[y,y],color=color,lw=.91)
                    a.scatter(x,y+np.array([-.12,0.,.12]),s=10.,edgecolors='white',linewidths=.28,color=color,zorder=3)
                    a.plot(x.mean(),y,marker='|',ms=6.7,mew=1.1,color=INK,zorder=4)
                else:a.text(.5,y,'NA',transform=a.get_yaxis_transform(),ha='center',va='center',fontsize=6.3)
                for s,v in zip(subset.seed,x):rows.append(dict(panel='abc'[c],family=pipeline,method=method,metric=k,seed=s,percent=v))
                y+=1
            base=frame.loc[(pipeline,'bicubic')][k].mean()*100
            if np.isfinite(base):a.plot([base,base],[start-.42,y-.58],lw=.69,ls='--',c=GRAY,zorder=1)
            main=frame.loc[(pipeline,'budget')].set_index('seed')[k]
            for method,ft,mark,shade in [('random',-.137,'o',BLUE),('direct_gain',.137,'D',GOLD)]:
                goal=frame.loc[(pipeline,method)].set_index('seed')[k]
                dv=(main-goal)*100
                if dv.notna().all():
                    val,err=intervals(dv)
                    b.errorbar(val,j+ft,xerr=err,ms=3.3,color=shade,marker=mark,mew=.37,mec='white',capsize=1.8,lw=.78)
                else:b.text(.5,j+ft,'NA',transform=b.get_yaxis_transform(),fontsize=6.,ha='center',va='center')
                for s,v in dv.items():rows.append(dict(panel='def'[c],family=pipeline,method='budget',comparison=method,metric=k,seed=s,delta_pp=v))
        a.set_yticks(positions,labels if not c else ['']*len(positions))
        a.set_ylim(y-.48,-.52);a.set_xlabel('Rate (%)')
        if not c:
            for ix,tick in enumerate(a.get_yticklabels()):
                if ix%6==0:tick.set_color(list(COL.values())[ix//6]);tick.set_weight('bold')
        b.set_yticks(range(3),list(TESTS.values()) if not c else ['']*3)
        b.axvline(0,c=GRAY,lw=.74);b.set_ylim(2.5,-.5);b.set_xlabel('Difference (pp)')
        for ax in [a,b]:
            ax.tick_params(axis='y',pad=5,length=0)
            ax.grid(axis='x');ax.spines['left'].set_visible(False)
            ax.margins(x=.12);ax.xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
    f.text(.061,.953,'DamCrack   /   independent site check',weight='bold',fontsize=8.35)
    f.text(.966,.953,f'{outcome}    ·    {n:,} images',ha='right',color=GRAY,fontsize=7.05)
    row_legend(f,[Line2D([],[],marker=m,color=c,ls='',label=l) for l,c,m in [
        ('Learned ranking minus random',BLUE,'o'),('Learned ranking minus direct gain',GOLD,'D')]],.421)
    f.text(.056,.092,'a–c    Points indicate training seeds, vertical ticks show means and dashed lines give each family’s reference. Full restoration.',fontsize=6.26,color=GRAY)
    f.text(.056,.063,'d–f    Half-budget replay within each family. Points and bars show paired means and 95% t intervals over seeds.',fontsize=6.26,color=GRAY)
    f.text(.056,.034,'Higher false-link rates indicate more errors. Intervals describe training variation at one site. pp, percentage points.',fontsize=6.26,color=GRAY)
    save(f,'29_dam',pd.DataFrame(rows),'A separate check after model selection at a previously unscored concrete-dam site.',
       f'{outcome}. The same {n:,} images are used for every system and seed. The top panels show the baseline and five restored outputs with no threshold retuning. The bottom panels show half-budget contrasts between paired selectors. No independence between patches from the same dam is assumed.',
       source='dam_seeds.csv, dam_annotation.json, dam_screen.json')
if __name__=='__main__':chart()
