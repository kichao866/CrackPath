"""Comparisons in the common 512-pixel coordinate system. All data are observed."""
from visual_style import *
def table(name):
    return pd.read_csv(TABLE/(name+'_seeds.csv'))
def one_frame(x,methods,scope='ALL',experiment='repair'):
    a=x[(x.experiment==experiment)&(x.scope==scope)&(x.method.isin(methods))&(x.stratum=='all')].copy()
    assert len(a)==len(methods)*3 and not a.duplicated(['method','seed']).any(),(experiment,scope,set(methods)-set(a.method))
    return a
COLS=['iou','dice','cldice','boundary_f1','apls','connected','new_break','false_link','utility','micro_connected','micro_new_break','micro_false_link','micro_recovery','micro_iou']
def tidy(x):
    return x[['experiment','scope','method','budget','seed','n_images','n_groups','n_route_images','n_negative_route_images']+COLS]
def band(a,y,h=.91):
    a.axhspan(y-h/2,y+h/2,fc='#E8F5F2',ec='none',zorder=-2)
def rows(a,names,left=True,v=.52):
    ys=np.arange(len(names))[::-1]
    a.set(ylim=(-v,len(names)-1+v),yticks=ys,yticklabels=[DISPLAY.get(t,t) for t in names] if left else [])
    a.tick_params(axis='y',length=0,pad=4)
    a.spines['left'].set_visible(False);a.grid(axis='x')
    a.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    for y,m in zip(ys,names):
        if m in ['crackpath','budget']:band(a,y)
    return ys
def errbar(a,values,y,col,marker='o',size=3.4,interval=True):
    v=np.asarray(values,float);v=v[np.isfinite(v)]
    if not len(v):
        a.text(.5,y,'n/a',color=GRAY,transform=a.get_yaxis_transform(),ha='center',va='center');return
    mean,h=intervals(v)
    if interval:
        a.errorbar(mean,y,xerr=h,c=col,ls='none',marker=marker,ms=size,mec='white',mew=.33,elinewidth=.78,capsize=1.6,zorder=4)
    else:
        a.scatter(v,y+np.linspace(-.12,.12,len(v)),s=8,c=col,alpha=.65,edgecolors='white',linewidths=.25,zorder=3)
        a.plot(mean,y,c=col,marker=marker,ls='none',ms=size,mec='white',mew=.33,zorder=4)
def segmentation():
    methods=['segformer','unet','unetpp','fpn','deeplab','cldice','scnp','facs','geo','finetune','crackpath','upper_hr']
    x=table('segmentation');g=table('graph')
    data=pd.concat([one_frame(x,methods[:10]+methods[-1:],s,'segmentation') for s in ['ID','OOD']]+
                   [one_frame(g,['crackpath'],s) for s in ['ID','OOD']],ignore_index=True)
    fig=figure(125)
    gs=fig.add_gridspec(1,3,left=.218,right=.972,bottom=.117,top=.82,wspace=.21,width_ratios=[1.24,1,1])
    for j,(f,letter,ttl,xlab) in enumerate(zip(['iou','cldice','connected'],'abc',['Mask overlap','Skeleton overlap','Path connection'],['IoU (%)','clDice (%)','Connected (%)'])):
        a=fig.add_subplot(gs[0,j]);title(a,letter,ttl)
        y=rows(a,methods,j==0,.61)
        for i,m in enumerate(methods):
            for k,s in enumerate(['ID','OOD']):
                q=data[(data.scope==s)&(data.method==m)]
                errbar(a,100*q[f],y[i]+.16-.32*k,[BLUE,RED][k],['o','s'][k])
        for h in [y[4]-.5,y[6]-.5,y[8]-.5,y[10]-.5]:
            a.axhline(h,c=LIGHT,lw=.65)
        a.set_xlabel(xlab)
    row_legend(fig,[Line2D([],[],marker=m,color=c,label=k,ls='') for k,m,c in [
        ('In-domain  (1,454 images)','o',BLUE),('External  (3,048 images)','s',RED)]]+
        [Patch(facecolor='#E8F5F2',label='Proposed method')],.975)
    save(fig,'02_segmentation',tidy(data),'Domain-specific performance of segmentation and restoration methods.',
        'Mean per image, then mean and 95% Student t interval over three training seeds. Path connection excludes images with no eligible positive routes. All methods see ×4 bicubic inputs except SR fine-tuning, full-budget CrackPath and the high-resolution reference. Six test sets, no development or supplemental images.',
        source='segmentation_seeds.csv and graph_seeds.csv')
def contrasts(x,methods,ref='bicubic',group=['scope','experiment']):
    a=x[x.method.isin(methods)].copy()
    key=group+['seed']
    b=x[x.method==ref].set_index(key)
    q=a.join(b[COLS].add_prefix('ref_'),on=key,validate='many_to_one')
    for f in COLS:q['delta_'+f]=q[f]-q['ref_'+f]
    return q
def repair():
    methods=['direct_lr','real','swinir','learned_fusion','union','closing','geometry','independent','pair','crackpath']
    x=table('graph')
    main=one_frame(x,[m for m in methods if m!='swinir']+['bicubic'])
    swin=one_frame(x,['swinir','bicubic'],experiment='transfer_segformer_x4_plain_swin')
    for f in ['iou','connected','false_link']:
        assert np.allclose(main[main.method=='bicubic'].sort_values('seed')[f],swin[swin.method=='bicubic'].sort_values('seed')[f])
    frame=contrasts(tidy(pd.concat([main,swin],ignore_index=True)),methods)
    fig=figure(127)
    grid=fig.add_gridspec(1,4,width_ratios=[1.26,1,1,1.12],left=.194,right=.97,top=.826,bottom=.158,wspace=.24)
    for j,(letter,ttl,key,col) in enumerate(zip('abcd',['Net connection','New breaks','False links','Mask overlap'],
             ['delta_connected','micro_new_break','delta_false_link','delta_iou'],[TEAL,RED,RED,BLUE])):
        a=fig.add_subplot(grid[0,j]);title(a,letter,ttl)
        yy=rows(a,methods,j==0,.62)
        for y,m in zip(yy,methods):
            g=frame[frame.method==m]
            errbar(a,100*g[key],y,col,'D' if m=='crackpath' else 'o',4.6 if m=='crackpath' else 3.4)
        if key!='micro_new_break':a.axvline(0,color=GRAY,lw=.7,zorder=1)
        else:
            a.set_xlim(left=-3.4)
            a.axvline(0,color=GRAY,lw=.7,zorder=1)
        a.axhline(yy[3]-.5,c=LIGHT,lw=.75);a.axhline(yy[6]-.5,c=LIGHT,lw=.75)
        a.set_xlabel(['Δ connection (pp)','Broken (%)','Δ false links (pp)','Δ IoU (pp)'][j])
        a.xaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.text(.194,.949,'Full restoration budget',ha='left',va='top',weight='bold',fontsize=8.3)
    fig.text(.976,.949,'Six test sets   /   4,502 images   /   3 seeds',ha='right',va='top',fontsize=7,color=GRAY)
    fig.text(.194,.033,'pp, percentage points relative to bicubic.   New breaks count previously connected positive paths only.',fontsize=6.3,color=GRAY)
    save(fig,'03_repair',frame,'Paired changes separate improvements in positive connection from new breaks and false links.',
        'Intervals summarize three paired seed values using the Student t distribution. New breaks use pooled eligible positive paths. Other panels are per-image paired changes against bicubic, excluding undefined routes. Lower values are preferable in panels b and c. Direct LR bypasses SR.',
        source='graph_seeds.csv, repair and transfer_segformer_x4_plain_swin')
if __name__=='__main__':
    for arg in sys.argv[1:] or ['segmentation','repair']:globals()[arg]()
