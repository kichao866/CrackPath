"""Factorial comparison of image context and explicit ownership losses at matched parameter count."""
from visual_style import *
NAMES={'plain_score':'Baseline head','local_score':'Local features','plain_counts':'Pixel counts','local_counts':'Local + counts'}
COLORS=[GRAY,BLUE,GOLD,TEAL]
def run():
    rows=[]
    a=pd.read_csv(TABLE/'observed_seeds.csv')
    d=a[(a.budget==100)&a.method.isin([*NAMES,'crackpath'])&a.scope.isin(['ID','OOD'])].copy()
    r=d[d.method=='crackpath'].set_index(['seed','scope'])
    h=pd.read_csv(TABLE/'observed_heads_seeds.csv')
    h=h[(h.subset=='all')&(h.scope=='ALL')]
    fig=figure(145)
    grid=fig.add_gridspec(2,3,left=.191,right=.965,bottom=.162,top=.826,wspace=.29,hspace=.7)
    row_legend(fig,[Line2D([],[],marker=marker,color=c,ls='',label=label) for marker,c,label in [('o',BLUE,'In-domain'),('s',RED,'External'),('D',TEAL,'Six test sets')]],.973)
    fig.text(.191,.91,'Full restoration   /   changes relative to the released model',fontsize=7.3,color=INK,weight='bold')
    fig.text(.191,.481,'Prediction quality   /   all candidate regions or edges',fontsize=7.3,color=INK,weight='bold')
    def axes(ax,i,letter,name):
        title(ax,letter,name)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x')
        ax.set_yticks(np.arange(4),list(NAMES.values()) if i==0 else ['']*4)
        ax.set_ylim(3.52,-.54)
        ax.tick_params(axis='y',length=0)
        ax.axhspan(2.55,3.45,color='#E8F5F2',zorder=-5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(x=.14)
    for j,(label,metric) in enumerate([('Mask overlap','iou'),('Path connection','connected'),('False links','false_link')]):
        ax=fig.add_subplot(grid[0,j]);axes(ax,j,'abc'[j],label)
        ax.axvline(0,color=GRAY,lw=.7)
        for i,m in enumerate(NAMES):
            for scope,off,marker,col in [('ID',-.134,'o',BLUE),('OOD',.134,'s',RED)]:
                y=d[(d.method==m)&(d.scope==scope)].set_index(['seed','scope'])[metric]
                vals=(y-r.loc[y.index,metric])*100.
                assert len(vals)==3
                mean,err=intervals(vals)
                ax.errorbar(mean,i+off,xerr=err,marker=marker,c=col,elinewidth=.75,capsize=1.8,ls='',ms=3.4,mec='white',mew=.45)
                for (s,_),v in vals.items():rows.append(dict(panel='abc'[j],scope=scope,seed=s,method=m,metric='delta_'+metric+'_pp',value=v))
        ax.set_xlabel('Change (pp)')
    for j,(key,label,measure,xlab) in enumerate([('nodes','Single gains','rho','Spearman ρ'),('pairs','Edge interaction','rho','Spearman ρ'),('ownership','Pixel ownership','mae','Mean absolute error')]):
        ax=fig.add_subplot(grid[1,j]);axes(ax,j,'def'[j],label)
        for i,m in enumerate(NAMES):
            vals=h[(h.method==m)&(h['head']==key)].set_index('seed')[measure].dropna()
            assert len(vals)==3,(m,key)
            mean,err=intervals(vals)
            ax.errorbar(mean,i,xerr=err,marker='D',c=TEAL,elinewidth=.75,capsize=1.8,ls='',ms=3.7,mec='white',mew=.45)
            for s,v in vals.items():rows.append(dict(panel='def'[j],scope='ALL',seed=s,method=m,metric=key+'_'+measure,value=v))
        ax.set_xlabel(xlab)
    fig.text(.191,.056,'Each arm uses 300,527 parameters.   Lines show 95% t intervals across three seeds.',fontsize=6.45,color=GRAY)
    fig.text(.191,.030,'pp, percentage points.   In panel f, smaller errors mean more accurate foreground fractions.',fontsize=6.45,color=GRAY)
    save(fig,'19_observed',pd.DataFrame(rows),'Paired local evidence and pixel-count ablations under matched capacity.',
        'Post-primary study. At 100% restoration, changes in overlap and routes are compared with the original CrackPath on the same images. The lower panels use candidate-level targets, pooled over all six primary datasets within each training seed. All arms train the ownership target. Only the count arms use its estimated effect in the decision score. Intervals use three independent starts.',source='observed_seeds.csv and observed_heads_seeds.csv')
if __name__=='__main__':run()
