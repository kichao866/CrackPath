"""Hardware and whole-image measurements. No score–cost interpolation in this panel."""
from figure_comparisons import *
from matplotlib.ticker import FuncFormatter,LogLocator,NullLocator
METHODS=['direct_lr','bicubic','unet','unetpp','fpn','deeplab','cldice','scnp','facs','geo','upper_hr',
         'real','swinir','finetune','learned_fusion','union','closing','geometry','crackpath50','crackpath100']
def axes_methods(fig,x):
    assert len(x)==len(METHODS)*6 and set(x.method)==set(METHODS)
    assert not x.duplicated(['method','seed','bs']).any()
    top,bot=.881,.435
    gs=fig.add_gridspec(1,4,left=.214,right=.967,top=top,bottom=bot,width_ratios=[1.09,1.05,.94,.91],wspace=.255)
    definitions=[('ms_image','Time','ms / image'),('peak_mib','Peak memory','MiB'),
                 ('neural_gflop','Arithmetic','GFLOP / image'),('weights_M','Parameters','Millions')]
    for j,(metric,name,units) in enumerate(definitions):
        ax=fig.add_subplot(gs[0,j]);title(ax,'abcd'[j],name)
        ys=rows(ax,METHODS,j==0,.56)
        if j:ax.tick_params(axis='y',labelleft=False)
        ax.set_xscale('log');ax.set_xlabel(units,fontsize=6.7)
        for i in [1,5,9,10,14,17]:ax.axhline(ys[i]-.5,c=LIGHT,lw=.6)
        ax.xaxis.set_major_locator(LogLocator(base=10,subs=(1.,),numticks=5))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,k:f'{x:g}'))
        for m,y in zip(METHODS,ys):
            if m.startswith('crackpath'):band(ax,y)
            arr=x[x.method==m]
            if j<2:
                for bs,mark,col,shift in [(1,'o',BLUE,.154),(4,'s',TEAL,-.154)]:
                    v=arr[arr.bs==bs][metric].sort_values().to_numpy()
                    assert len(v)==3 and min(v)>0
                    ax.plot([v[0],v[-1]],[y+shift]*2,color=col,lw=1.0)
                    ax.plot(v.mean(),y+shift,marker=mark,markersize=3.15,mew=.22,mec='white',color=col)
            else:
                v=arr[metric].to_numpy()
                assert np.allclose(v,v[0]) and min(v)>0
                ax.plot(v.mean(),y,marker='D',markersize=3.3,mew=.25,mec='white',color=GRAY)
        ax.margins(x=.11)
        lo,hi=ax.get_xlim()
        if np.log10(hi/lo)<1.75:
            ax.xaxis.set_major_locator(LogLocator(base=10,subs=(1.,2.,5.),numticks=6))
        ax.tick_params(axis='x',labelsize=6.0)
    fig.text(.035,.966,'End-to-end inference',va='center',fontsize=8.5,weight='bold')
    fig.text(.972,.966,'128 validation images   /   3 seeds   /   shared RTX 3090',va='center',ha='right',color=GRAY,fontsize=6.75)
    row_legend(fig,[Line2D([],[],color=c,marker=m,label=l,ls=ls,ms=3.6,lw=1.) for c,m,l,ls in
           [(BLUE,'o','Batch 1','-'),(TEAL,'s','Batch 4','-'),(GRAY,'D','Batch invariant','')]],.947)
    fig.text(.214,.377,'Logarithmic axes. Points and lines give seed means and ranges. Arithmetic covers supported neural operators.',color=GRAY,fontsize=6.26)
def axes_whole(fig,whole,stages):
    fig.text(.035,.335,'Whole-image deployment',weight='bold',fontsize=8.4)
    fig.text(.971,.335,'CRACK500   /   200 images   /   176 groups',ha='right',color=GRAY,fontsize=6.8)
    gs=fig.add_gridspec(1,3,left=.095,right=.97,top=.279,bottom=.105,width_ratios=[1.06,1.,1.04],wspace=.45)
    a=fig.add_subplot(gs[0,0]);title(a,'e','Wall time')
    a.set_xlabel('Seconds / image');a.set_ylabel('Cumulative share (%)')
    a.grid(axis='y');a.set_ylim(0,103);a.set_yticks([0,25,50,75,100])
    b=fig.add_subplot(gs[0,1]);title(b,'f','Time by stage')
    b.set_xticks([0,1],['50%','100%']);b.set_xlabel('Tile budget');b.set_ylabel('Mean seconds / image')
    b.set_xlim(-.58,1.58);b.grid(axis='y')
    groups=['base_ms','decision_ms','sr_and_segment_ms','graph_ms','other_ms']
    colours=[BLUE,GOLD,TEAL,PURPLE,'#AFBBC3']
    stages['other_ms']=stages.whole_ms-stages[groups[:-1]].sum(axis=1)
    assert (stages.other_ms>=0).all()
    c=fig.add_subplot(gs[0,2]);title(c,'g','Prediction changes')
    c.axvline(0,c=INK,lw=.66);c.set_ylim(-.65,2.65);c.grid(axis='x')
    c.set_yticks([2,1,0],['IoU','Path','False'])
    c.tick_params(axis='y',length=0,pad=3)
    c.set_xlabel('Δ vs bicubic (pp)');c.spines['left'].set_visible(False)
    for i,(q,col,sym,ls) in enumerate([(50,GOLD,'s','--'),(100,TEAL,'o','-')]):
        t=stages[stages.budget==q]
        assert len(t)==600 and t.id.nunique()==200 and t.seed.nunique()==3
        v=np.sort(t.whole_ms.to_numpy())/1000
        a.step(np.r_[0,v],100*np.arange(len(v)+1)/len(v),where='post',color=col,ls=ls,lw=1.1)
        a.set_xlim(left=0)
        a.legend(handles=[Line2D([],[],label=f'{r}%',color=h,linestyle=s,marker=z) for r,h,s,z in
                         [(50,GOLD,'--','s'),(100,TEAL,'-','o')]],loc='lower right',borderpad=0.,fontsize=6.2)
        vs=t[groups].mean().to_numpy()/1000
        for k,(value,color) in enumerate(zip(vs,colours)):
            b.bar([i],[value],bottom=vs[:k].sum(),width=.59,color=color,ec='white',lw=.28)
        for y,key in enumerate(['false_link','connected','iou']):
            u=whole.pivot(index='seed',columns='method',values=key)
            d=u['crackpath'+str(q)]-u.bicubic
            assert len(d)==3
            errbar(c,100*d,y+.132-i*.264,col,sym)
    for ax in [a,c]:ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    b.yaxis.set_major_locator(MaxNLocator(nbins=4))
    row_legend(fig,[Patch(facecolor=colour,label=n) for n,colour in zip(['Base mask','Decision','SR and segmentation','Graph','Other'],colours)],.052)
def plot():
    x=table('inference')
    stages=pd.read_csv(TABLE/'whole_components.csv')
    whole=table('whole')
    assert len(whole)==9 and whole.scope.eq('CRACK500_full').all()
    fig=figure(202)
    axes_methods(fig,x)
    axes_whole(fig,whole,stages)
    save(fig,'11_efficiency',pd.concat([x.assign(section='inference'),stages.assign(section='components'),
                              tidy(whole).assign(section='whole_measures')],ignore_index=True),
        'Per-image latency, arithmetic and tiled execution describe different aspects of deployment.',
        'a,b, warmed 16-image cohorts, batch sizes 1 and 4, mean and range over three seeds. Peak allocated MiB includes loaded networks. c,d, one output with supported neural operations only, two FLOPs per multiply-add and unique parameters. e, empirical CDF over 200 images and three seeds at each budget. f, mean component times including tiling and stitching in Other. g, paired mean change and 95% Student t interval across seeds. Path denotes connection and False denotes false links. Shared-device times exclude disk I/O and dataset scoring.',
        source='inference_seeds.csv, whole_components.csv and whole_seeds.csv')
if __name__=='__main__':plot()
