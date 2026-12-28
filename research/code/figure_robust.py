"""Transfer and stratification panels. Paired within-condition differences, three independent fits."""
from figure_comparisons import *
from matplotlib.colors import Normalize
def conditions():
    result=[('repair','Primary  ×4')]
    for s in [1,2,8]:result.append((f'transfer_segformer_x{s}_plain_real',f'Resolution  ×{s}'))
    for mode,desc in [('blur','Optical blur'),('noise','Noise'),('jpeg','JPEG'),('dark','Low light'),('motion','Motion blur'),('compound','Compound')]:
        result.append((f'transfer_segformer_x4_{mode}_real',desc))
    result.append(('transfer_segformer_x4_plain_swin','SwinIR-S'))
    for name in ['unet','unetpp','fpn','deeplab']:result.append((f'transfer_{name}_x4_plain_real',DISPLAY[name]))
    return result
def transfer_data():
    data=table('graph')
    exps=dict(conditions())
    datasets=['ALL',*DOMAINS,*PRIMARY_EXTERNAL]
    keep=data[(data.experiment.isin(exps))&(data.scope.isin(datasets))&(data.method.isin(['crackpath','bicubic']))]
    x=contrasts(tidy(keep),['crackpath'])
    assert len(x)==len(exps)*len(datasets)*3 and not x.duplicated(['seed','experiment','scope']).any()
    x['setting']=x.experiment.map(exps)
    return datasets,x
def heat(ax,d,field,datasets,heading,cmap,lim,left=True):
    title(ax,heading[0],heading[1])
    yy=[k for k,name in conditions()];labels=[name for k,name in conditions()]
    s=d.pivot_table(index='experiment',columns='scope',values=field,aggfunc='mean').reindex(index=yy,columns=datasets)
    mat=100*s.to_numpy()
    img=ax.imshow(mat,aspect='auto',interpolation='nearest',cmap=cmap,vmin=-lim,vmax=lim)
    for i,j in np.ndindex(mat.shape):
        value=mat[i,j]
        text='–' if not np.isfinite(value) else ('0.00' if abs(value)<.005 else f'{value:+.2f}').replace('-','−')
        ax.text(j,i,text,ha='center',va='center',fontsize=5.75,color='white' if abs(value/lim)>.62 else INK,
                fontweight='bold' if (i==0 or j==0) else 'normal')
    for line in [.5,3.5,9.5,10.5]:ax.axhline(line,color='white',lw=2)
    for col in [.5,3.5]:ax.axvline(col,color='white',lw=1.8)
    ax.set_xticks(np.arange(len(datasets)),['All',*datasets[1:]],rotation=49,ha='right',rotation_mode='anchor')
    ax.set_yticks(np.arange(len(labels)),labels if left else [])
    ax.tick_params(axis='x',labelsize=5.9,pad=3,length=0);ax.tick_params(axis='y',labelsize=6.55,length=0,pad=4)
    for s in ax.spines.values():s.set_visible(False)
    return img
def transfer():
    ds,data=transfer_data()
    fig=figure(153)
    gs=fig.add_gridspec(1,2,left=.161,right=.98,bottom=.25,top=.88,wspace=.066)
    for j,(m,ttl) in enumerate(zip(['delta_iou','delta_connected'],['Δ IoU (pp)','Δ path connection (pp)'])):
        ax=fig.add_subplot(gs[0,j])
        img=heat(ax,data,m,ds,('ab'[j],ttl),DIVERGE,4. if j==0 else 6.,j==0)
        p=ax.get_position()
        bar=fig.colorbar(img,cax=fig.add_axes([p.x0+.03,.073,p.width-.06,.018]),orientation='horizontal',extend='both')
        bar.outline.set_visible(False);bar.set_ticks([-4,-2,0,2,4] if not j else [-6,-3,0,3,6])
        bar.ax.tick_params(labelsize=6,pad=1)
    fig.text(.161,.964,'CrackPath minus matched bicubic',fontsize=8.25,weight='bold',va='top')
    fig.text(.978,.964,'Fixed weights for the graph and decision heads',ha='right',va='top',fontsize=6.65,color=GRAY)
    save(fig,'05_transfer',data,'Matched operating points across input quality, resolution, restorers and backbones.',
        'Mean over three seed-specific per-image differences. Each row changes the named factor from the primary condition. ×1 passes the original 512-pixel input through 4× restoration and downsampling. Each reference uses the same backbone and degraded observation as the comparator. The colour scales saturate at ±4 or ±6 percentage points. All pools eligible images over six datasets.',
        source='graph_seeds.csv, primary and all 14 transfer settings')
def slices():
    x=table('graph')
    groups=[('width','Width (px)',[('thin_le3','≤3'),('medium_3_10','(3, 10]'),('wide_gt10','>10')]),
            ('length','Length (px)',[('short_le250','≤250'),('medium_250_650','(250, 650]'),('long_gt650','>650')]),
            ('gaps','Base gaps',[('zero','0'),('1_2','1–2'),('3_plus','≥3')]),
            ('background','Background',[('low_le03','≤3%'),('mid_03_12','(3, 12]%'),('high_gt12','>12%')])]
    for k in ['stratum','level']:x[k]=x[k].astype(str)
    keep=x[(x.experiment=='strata')&(x.scope=='ALL')&(x.level!='empty')&x.method.isin(['crackpath','bicubic'])]
    out=contrasts(keep,['crackpath'],group=['scope','experiment','stratum','level'])
    assert len(out)==3*sum(len(v) for _,_,v in groups)
    fig=figure(143)
    grid=fig.add_gridspec(1,3,left=.295,right=.972,bottom=.134,top=.87,wspace=.25)
    axes=[fig.add_subplot(grid[0,j]) for j in range(3)]
    metrics=['delta_iou','delta_connected','delta_false_link']
    for j,a in enumerate(axes):
        title(a,'abc'[j],['Mask overlap','Path connection','False links'][j])
        a.set(ylim=(-.7,14.2),yticks=[],xlabel=['Δ IoU (pp)','Δ connection (pp)','Δ false links (pp)'][j])
        a.spines['left'].set_visible(False);a.grid(axis='x');a.axvline(0,c=GRAY,lw=.6)
        a.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for k in [2.8,6.65,10.5]:a.axhline(k,c=LIGHT,lw=.65)
    a=axes[0]
    def text(x,y,t,**style):a.text(x,y,t,transform=a.get_yaxis_transform(),va='center',clip_on=False,**style)
    text(-.17,14.45,'Images',fontsize=6.25,color=GRAY,ha='right',weight='bold')
    for i,(var,name,levels) in enumerate(groups):
        y0=13.42-3.85*i
        text(-1.35,y0+.025,name,ha='left',weight='bold',fontsize=6.55)
        for h,(lev,label) in enumerate(levels):
            q=out[(out.stratum==var)&(out.level==lev)].sort_values('seed')
            assert len(q)==3
            y=y0-h*.96
            text(-.61,y,label,ha='right',color=INK,fontsize=6.3)
            n=q.n_images.astype(int)
            count=f'{n.iloc[0]:,}' if n.nunique()==1 else f'{n.mean():,.0f}*'
            text(-.17,y,count,ha='right',color=GRAY,fontsize=6.4)
            for j,f in enumerate(metrics):
                errbar(axes[j],100*q[f],y,[BLUE,TEAL,RED][j],['o','s','D'][j],3.45)
    fig.text(.027,.962,'Variation across reference strata',fontsize=8.25,va='top',weight='bold')
    fig.text(.975,.962,'Full budget   /   CrackPath minus bicubic   /   3 seeds',ha='right',va='top',fontsize=6.8,color=GRAY)
    fig.text(.024,.032,'* The number of images in each gap stratum varies with the baseline fit. Mean counts are rounded to the nearest image.',color=GRAY,fontsize=6.35)
    save(fig,'07_strata',out,'Size, baseline discontinuity and background edge density stratify the effects.',
         'Paired per-image effects averaged for each seed with a 95% Student t interval. Counts are all images within each bin. Path statistics exclude ineligible images. Width and length exclude empty masks, and gap strata also exclude empty references. Background is Canny edge density outside the annotated crack margin. Width is area divided by ground-truth skeleton length, in 512-grid pixels.',
         source='graph_seeds.csv, ALL and strata')
if __name__=='__main__':
    for name in sys.argv[1:] or ['transfer','slices']:globals()[name]()
