"""Candidate support, image-level ranking and contributions by data source."""
from visual_style import *
from matplotlib.ticker import FuncFormatter
def read(name):return pd.read_csv(TABLE/(name+'.csv'))
def names_for(k):return {'expanded':'Expanded','expanded_no_graph':'Rule only','add_unlisted':'All omitted','only_listed':'Listed','only_unlisted':'Omitted'}.get(k,DISPLAY.get(k,k))
def dot(ax,x,y,h,c=TEAL,marker='o'):
    ax.errorbar(x,y,xerr=h,fmt=marker,color=c,markeredgecolor='white',markeredgewidth=.4,lw=.95,ms=4.5,capsize=1.8,zorder=5)
def draw():
    a=read('support_summary');s=a[(a.scope=='ALL')&(a.experiment=='outputs')].set_index('method')
    raw=read('support_pixels_summary')
    r=raw[raw.scope=='ALL'].set_index('subset')
    p=read('paired_support')
    p=p[(p.A=='expanded')&(p.B=='crackpath')&(p.metric=='iou')].set_index('scope')
    g=a[(a.scope=='ALL')&(a.experiment=='expanded')]
    f=figure(159)
    f.text(.035,.966,'Which additions survive candidate selection?',weight='bold',fontsize=8.9)
    f.text(.967,.966,'Exploratory    /    4,502 test images',ha='right',color=GRAY,fontsize=6.8)
    ax=f.add_axes([.145,.602,.317,.270])
    title(ax,'a','Recovered pixels by source')
    keys=['all','listed','unlisted','expanded_delta']
    labels=['All','Listed','Omitted','Added to\nCrackPath']
    pos=r.loc[keys].positive_mean.to_numpy()/1.e6;neg=r.loc[keys].negative_mean.to_numpy()/1.e6
    np.testing.assert_allclose([pos[0],neg[0]],[pos[1]+pos[2],neg[1]+neg[2]],rtol=1.e-6)
    y=np.array([3,2,1,-.25])
    ax.barh(y,pos,height=.53,color=TEAL);ax.barh(y,neg,left=pos,height=.53,color='#D39962')
    ax.axhline(.39,color=LIGHT,lw=.7)
    for v,h,rate in zip(y,pos+neg,r.loc[keys].extra_precision_mean):
        ax.text(h+.07,v,f'{rate*100:.1f}%',va='center',fontsize=6.15)
    ax.set(yticks=y,yticklabels=labels,ylim=(-.80,4.17),xticks=range(5),xlim=(0,4.46),xlabel='Added pixels (millions)')
    ax.legend(handles=[Patch(color=TEAL,label='True'),Patch(color='#D39962',label='False')],ncol=2,loc='upper left',
              borderaxespad=0,handlelength=1.05,handletextpad=.6,columnspacing=1.4,fontsize=6.15)
    ax.grid(axis='x');ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=4)
    ax=f.add_axes([.584,.602,.375,.270])
    title(ax,'b','Accuracy and false-positive burden')
    ax.set_xlabel('False-positive pixels (millions)');ax.set_ylabel('IoU (%)')
    ax.grid()
    marks=[('bicubic',BLUE,'o',6,-2),('crackpath',PURPLE,'s',7,-1),('union',GOLD,'^',-6,-4),
           ('expanded',TEAL,'D',6,-2),('expanded_no_graph',GRAY,'o',-6,4),('add_unlisted',GRAY,'v',5,-1)]
    for name,c,m,u,v in marks:
        pt=s.loc[name]
        x=pt.fp_total_mean/1e6;y=pt.iou_mean*100
        ax.scatter(x,y,s=19,color=c,edgecolors='white',linewidths=.5,marker=m,zorder=3)
        ax.annotate(names_for(name),xy=(x,y),xytext=(u,v),textcoords='offset points',fontsize=6.1,
              color=c,weight='bold' if name=='expanded' else 'normal',va='center',ha='left' if u>0 else 'right')
    ax.set(xlim=(6.38,8.88),ylim=(30.98,32.78))
    ax=f.add_axes([.167,.135,.298,.335])
    title(ax,'c','Expanded minus CrackPath')
    keys=[*DOMAINS,*PRIMARY_EXTERNAL,'ID','OOD','ALL','PaveCrack1300']
    y=np.array([9,8,7,5.7,4.7,3.7,2.4,1.4,.4,-.9])
    ax.axvline(0,lw=.8,color=GRAY)
    for pos,name in zip(y,keys):
        v=p.loc[name]
        dot(ax,100*v.delta_A_minus_B,pos,100*(v.delta_hi95-v.delta_lo95)/2,
            TEAL if name in ['ALL','OOD','ID'] else BLUE if name in DOMAINS else PURPLE if name in PRIMARY_EXTERNAL else GRAY,
            'D' if name in ['ALL','ID','OOD'] else 'o')
    for i in [6.35,3.05,-.25]:ax.axhline(i,color=LIGHT,lw=.65)
    ax.set(yticks=y,yticklabels=[SHORT.get(k,k) for k in keys],ylim=(-1.55,9.6),xticks=[-.5,0,.5,1,1.5,2],
        xlim=(-.77,2.4),xlabel='IoU change (percentage points)')
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=4);ax.grid(axis='x')
    ax=f.add_axes([.584,.135,.375,.335])
    title(ax,'d','Allocation with expanded masks')
    for key,desc,col,mark,line in [('random','Random',GRAY,'x',':'),('budget','Policy',BLUE,'s','--'),
              ('direct_gain','Direct gain',GOLD,'^','-'),('regressed','Trees',PURPLE,'o','--'),('adjusted','Cost-adjusted trees',TEAL,'D','-')]:
        v=g[g.method==key].sort_values('budget')
        ax.plot(v.budget,v.iou_mean*100,color=col,marker=mark,label=desc,ls=line,lw=1.05,ms=3.25,mew=.7)
    ax.set(xticks=[0,25,50,75,100],ylim=(31.08,32.56),xlabel='Restoration budget (%)',ylabel='IoU (%)')
    ax.grid()
    ax.legend(loc='upper left',fontsize=5.9,handlelength=1.5,labelspacing=.32)
    f.text(.033,.048,'a    Percentages indicate precision among added pixels. Only the last bar uses the edited mask as its starting point.',fontsize=6.3,color=GRAY)
    f.text(.033,.023,'c    Whiskers give paired 95% t intervals over three starts. PaveCrack1300 is reported separately from the six test sets.',fontsize=6.3,color=GRAY)
    source=pd.concat([r[['positive_mean','negative_mean','extra_precision_mean']].reset_index().assign(panel='a'),
        s[['fp_total_mean','iou_mean']].reset_index().assign(panel='b'),
        p[['delta_A_minus_B','delta_lo95','delta_hi95']].reset_index().assign(panel='c'),
        g[['method','budget','iou_mean']].assign(panel='d')],ignore_index=True)
    save(f,'20_support',source,'Many useful additions fall outside the 14 proposed regions.',
         'a, Foreground labels found only after restoration, split by representation among the proposed regions. True and false counts are seed means. The final bar shows the incremental labels added to CrackPath by the width-gated rule. b, Mean IoU and total false-positive pixels across the six primary data sources. Rule only omits the graph editing. All omitted starts from the original edited prediction. c, Mean paired change versus the frozen method with Student intervals over three starts. d, Image-level restoration quotas. The consistency of endpoints is enforced by the allocation protocol.',
         source='support_summary, support_pixels_summary, paired_support')
if __name__=='__main__':draw()
