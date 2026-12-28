"""What can be corrected within a binary pair after retraining only the post-restoration branch?"""
from visual_style import *
ARMS={'regular':'Regular','appearance':'Appearance','gaps':'Gap loss','both':'Both'}
COLS=[('real',BLUE,'o','Restored only'),('union',GOLD,'s','Union'),('transferred',TEAL,'D','Original graph')]
def run():
    frame=pd.read_csv(TABLE/'complement_test_seeds.csv')
    z=frame[(frame.scope=='ALL')&(frame.experiment=='specialists')].set_index(['method','seed'])
    k=pd.read_csv(TABLE/'complement_test_boxes_seeds.csv')
    box=k[k.scope=='ALL'].set_index(['arm','seed'])
    assert len(box)==12 and len(z)==42
    pick=read_json('runs/complement/choice.json')
    sel=pick['choice']
    names=[text+(' *' if item==sel else '') for item,text in ARMS.items()]
    draw=figure(156)
    a=draw.add_axes([.174,.628,.324,.245]);title(a,'a','Overlap and candidate limit')
    b=draw.add_axes([.614,.628,.339,.245]);title(b,'b','Pixels added by union')
    rows=[]
    for i,arm in enumerate(ARMS):
        sub=box.loc[arm]
        v=sub.iou_bound.to_numpy()*100
        aa=z.loc[arm+'_union'].iou.to_numpy()*100
        tr=z.loc[arm+'_transferred'].iou.to_numpy()*100
        a.plot([min(aa.mean(),tr.mean()),v.mean()],[i,i],color=GRAY,lw=.74)
        for ix,(raw,color,marker) in enumerate([(tr,TEAL,'D'),(aa,GOLD,'s'),(v,INK,'|')]):
            a.scatter(raw.mean(),i+.088*(ix-1),s=35 if marker=='|' else 18,marker=marker,c=color,edgecolors=None,zorder=4,linewidths=1.4 if marker=='|' else .45)
        tp=(sub.added_true/sub.images).mean()
        fp=(sub.added_false/sub.images).mean()
        b.barh(i,tp,color=BLUE,height=.49)
        b.barh(i,fp,left=tp,color='#C46550',height=.49)
        b.annotate(f'{tp+fp:.0f}',(tp+fp,i),xytext=(4,0),textcoords='offset points',ha='left',va='center',color=GRAY,fontsize=6.35)
        for seed in SEEDS:
            line=box.loc[arm,seed]
            rows.append(dict(panel='ab',arm=arm,seed=seed,chosen=arm==sel,union=z.loc[(arm+'_union',seed),'iou'],
                 transferred=z.loc[(arm+'_transferred',seed),'iou'],upper_bound=line.iou_bound,extra_tp=line.added_true/line.images,extra_fp=line.added_false/line.images))
    for j,ax in enumerate([a,b]):
        ax.set_yticks(range(4),names if not j else ['']*4);ax.tick_params(axis='y',length=0,pad=4)
        ax.set_ylim(3.5,-.5);ax.grid(axis='x')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4));ax.spines['left'].set_visible(False)
    a.set_xlabel('Mean IoU (%)');a.margins(x=.16)
    b.set_xlabel('Pixels per image');b.set_xlim(0,b.get_xlim()[1]*1.15)
    b.legend(handles=[Patch(color=BLUE,label='True positive'),Patch(color='#C46550',label='False positive')],loc='lower center',bbox_to_anchor=(.5,1.136),ncol=2)
    a.legend(handles=[Line2D([],[],ls='',marker='|',color=INK,label='Pair limit',ms=7,mew=1.35)],loc='lower center',bbox_to_anchor=(.5,1.136))
    row_legend(draw,[Line2D([],[],ls='',marker=mark,color=c,label=lab) for _,c,mark,lab in COLS],.509)
    for j,(key,name) in enumerate([('iou','IoU'),('connected','Connection'),('false_link','False links')]):
        ax=draw.add_axes([.174+.273*j,.172,.232,.218])
        title(ax,'cde'[j],name+' change')
        for i,arm in enumerate(list(ARMS)[1:]):
            for e,(method,color,marker,_) in enumerate(COLS):
                diff=z.loc[arm+'_'+method,key]-z.loc['regular_'+method,key]
                val,err=intervals(diff*100)
                ax.errorbar(val,i+.226*(e-1),xerr=err,c=color,marker=marker,ms=3.65,mew=.45,mec='white',capsize=2,lw=.74)
                rows.extend(dict(panel='cde'[j],arm=arm,output=method,seed=s,chosen=arm==sel,metric=key,delta=d) for s,d in diff.items())
        ax.axvline(0,c=GRAY,lw=.69);ax.grid(axis='x');ax.set_ylim(2.5,-.5)
        ax.set_xlabel('Difference (pp)');ax.xaxis.set_major_locator(MaxNLocator(nbins=4));ax.margins(x=.10)
        ax.set_yticks(range(3),names[1:] if j==0 else ['']*3);ax.tick_params(axis='y',length=0)
        ax.spines['left'].set_visible(False)
    draw.text(.055,.957,'A fixed pre-restoration mask and four post-restoration training programs',weight='bold',fontsize=8.25)
    draw.text(.055,.091,'a, b   Six test domains, 4,502 images. The pair limit uses ground truth and unrestricted choices at all differing pixels.',color=GRAY,fontsize=6.38)
    draw.text(.055,.062,'c–e   Differences from regular fine-tuning. Points and bars show paired means and 95% t intervals across three seeds.',color=GRAY,fontsize=6.38)
    draw.text(.055,.033,'*   Arm selected on development data for graph refitting. The plots show predictions before that refit. pp, percentage points.',color=GRAY,fontsize=6.38)
    save(draw,'28_complement',pd.DataFrame(rows),'Post-branch training changes attainable overlap and the balance of true and false additions.',
         'Only the segmenter applied to restored images changes. The first panel shows union, original graph and the best possible per-pixel selection within the two masks, using labels. The other panels use frozen operating thresholds and a common pre-branch. The restored-only estimate uses no graph. The selected arm is identified by an asterisk.',
         source='complement_test_seeds.csv, complement_test_boxes_seeds.csv, runs/complement/choice.json')
if __name__=='__main__':run()
