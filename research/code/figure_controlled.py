"""Thirty prespecified and diagnostic systems at the same number of expected false-positive pixels."""
from visual_style import *
ORDER=['bicubic','unet','unetpp','fpn','deeplab','cldice','scnp','facs','geo','finetune','upper_hr',
       'direct_lr','real','swinir','learned_fusion','union','closing','geometry','independent','pair','crackpath',
       'no_state','no_I','matched','no_graph','plain','separate','add_unlisted','expanded_no_graph','expanded']
EXTRA={'bicubic':'Bicubic baseline','add_unlisted':'Add unlisted','expanded_no_graph':'Rule only','expanded':'Expanded'}
def run():
    t=pd.read_csv(TABLE/'controlled_seeds.csv')
    d=t[t.scope=='ALL'].copy()
    assert d.method.nunique()==len(ORDER)==30 and set(d.method)==set(ORDER)
    assert len(d)==180 and not d.duplicated(['method','seed','experiment']).any()
    assert d[d.experiment=='within_dataset_iso_fp'].groupby('seed').fp_total.std().max()<.001
    tags=[('source_calibrated',BLUE,'o',-.173),('within_dataset_iso_fp',TEAL,'s',.173)]
    fig=figure(207)
    grid=fig.add_gridspec(1,4,left=.207,right=.968,bottom=.115,top=.885,wspace=.228)
    row_legend(fig,[Line2D([],[],ls='',marker=m,color=c,label=k) for c,k,m in [(BLUE,'Validation threshold','o'),(TEAL,'Matched expected FP within each dataset','s')]],.985)
    fig.text(.207,.940,'Six primary test datasets   /   full budget   /   three training seeds',weight='bold',fontsize=7.4)
    for j,(key,title1) in enumerate([('iou','IoU'),('connected','Connection'),('false_link','False links'),('recall','Recall')]):
        ax=fig.add_subplot(grid[0,j])
        title(ax,'abcd'[j],title1)
        ax.set_yticks(range(len(ORDER)),[{**DISPLAY,**EXTRA}[m] for m in ORDER] if j==0 else ['']*len(ORDER))
        ax.tick_params(axis='y',length=0)
        ax.spines['left'].set_visible(False)
        ax.set_ylim(len(ORDER)-.56,-.58);ax.grid(axis='x')
        for tag,col,m,off in tags:
            ref=d[(d.method=='bicubic')&(d.experiment==tag)].set_index('seed')[key]
            for i,method in enumerate(ORDER):
                x=d[(d.method==method)&(d.experiment==tag)].set_index('seed')[key]
                mean,err=intervals((x-ref)*100.)
                assert len(x)==3
                ax.errorbar(mean,i+off,xerr=err,elinewidth=.73,capsize=1.5,c=col,marker=m,ms=3.25,mec='white',mew=.48)
        ax.axvline(0,c=GRAY,lw=.71)
        for r in [0,10,20,29]:
            ax.axhspan(r-.467,r+.467,color='#E5F4F1' if r in (20,29) else '#F0F3F5',zorder=-3)
        for r in [4,6,8,10,14,17,20,26]:ax.axhline(r+.5,color=LIGHT,lw=.66)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.set_xlabel('Change (pp)')
        ax.margins(x=.11)
    fig.text(.207,.048,'Values relative to bicubic.   Dots show means, bars indicate paired 95% t intervals over seeds.',color=GRAY,fontsize=6.25)
    fig.text(.207,.026,'Matched FP uses reference labels for evaluation.   HR input sees the original high-resolution image.',color=GRAY,fontsize=6.25)
    save(fig,'23_controlled',d,'Equal false-positive pixel counts across networks, repair strategies and additional models.',
         'pp, percentage points. Blue markers use a threshold from pooled source validation and do not ensure equal test FP. Green markers interpolate between complete thresholded masks within each evaluation dataset to reproduce the expected FP count of the released bicubic reference for each seed. Labels are required to estimate these green operating points. The primary model and post-hoc expansion are highlighted.',
         source='controlled_seeds.csv')
if __name__=='__main__':run()
