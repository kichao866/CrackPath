"""Matched view count, ordinary and mosaic fine-tuning. Source and confirmation strata remain separate."""
from visual_style import *
METHODS={'bicubic':'Bicubic','real':'SR only','union':'Union','geometry':'Geometric links','transferred':'Transferred head','adapted':'Adapted head','expanded_no_graph':'Rule only','expanded':'Adapted + rule'}
GROUPS={'ID':'In-domain','OOD':'External','Masonry':'UK masonry','YTU-CrackIS':'YTU-CrackIS'}
def run():
    t=pd.concat([pd.read_csv(TABLE/('multiscale_'+tag+'_seeds.csv')) for tag in ('test','confirm')],ignore_index=True)
    d=t[(t.budget==100)&t.scope.isin(GROUPS)&t.method.isin(METHODS)].copy()
    assert len(d)==len(GROUPS)*len(METHODS)*6
    y=d[d.experiment=='multi'].set_index(['scope','method','seed'])
    base=d[d.experiment=='native'].set_index(['scope','method','seed'])
    keys=['iou','connected','false_link','utility','dice','cldice']
    rows=(y[keys]-base[keys]).reset_index()
    f=figure(161)
    rect=f.add_gridspec(2,3,height_ratios=[1.18,.76],left=.196,right=.973,bottom=.152,top=.858,wspace=.18,hspace=.74)
    for j,(key,label) in enumerate([('iou','Mask overlap'),('connected','Path connection'),('false_link','False links')]):
        a=f.add_subplot(rect[0,j])
        title(a,'abc'[j],label)
        v=rows.pivot_table(index='method',columns='scope',values=key).loc[list(METHODS),list(GROUPS)].to_numpy()*100
        norm=TwoSlopeNorm(0.,-5.,5.)
        a.imshow(np.clip(v,-5,5),norm=norm,cmap=DIVERGE,aspect='auto',interpolation='nearest')
        a.set_xticks(range(4),['ID','OOD','UK','YTU']);a.set_yticks(range(len(METHODS)),list(METHODS.values()) if not j else ['']*len(METHODS))
        a.tick_params(length=0,pad=4)
        for k in a.spines.values():k.set_visible(False)
        a.axvline(1.5,c='white',lw=1.3)
        a.axhline(3.5,c='white',lw=1.4)
        for (r,c),value in np.ndenumerate(v):
            a.text(c,r,('0.0' if abs(value)<.05 else f'{value:+.1f}') if np.isfinite(value) else 'NA',fontsize=6.25,color='white' if abs(value)>3.5 else INK,ha='center',va='center')
        z=f.add_subplot(rect[1,j])
        title(z,'def'[j],label+' effect')
        e=pd.concat([pd.read_csv(TABLE/('multiscale_'+tag+'_effects_seeds.csv')) for tag in ('test','confirm')])
        e=e[e.scope.isin(GROUPS)]
        for k,(name,color,marker,ofs) in enumerate([('scale',BLUE,'o',-.23),('sr',TEAL,'s',0),('interaction',GOLD,'D',.23)]):
            for i,ds in enumerate(GROUPS):
                data=e[(e.scope==ds)&(e.factor==name)][key]
                assert len(data)==3
                vv,err=intervals(100*data)
                z.errorbar(vv,i+ofs,xerr=err,c=color,marker=marker,mec='white',mew=.42,ms=3.3,capsize=1.8,elinewidth=.8)
        z.set_yticks(range(4),list(GROUPS.values()) if j==0 else ['']*4)
        z.set_ylim(3.5,-.5);z.tick_params(axis='y',length=0)
        z.spines['left'].set_visible(False);z.axvline(0,c=GRAY,lw=.76)
        z.grid(axis='x');z.set_xlabel('Change (pp)');z.margins(x=.1);z.xaxis.set_major_locator(MaxNLocator(nbins=4))
    f.text(.196,.957,'Training with mosaics minus standard fine-tuning',weight='bold',fontsize=8.1)
    f.text(.196,.922,'ID and OOD, primary tests.    UK, masonry photos.    YTU, aerial and handheld tiles.',color=GRAY,fontsize=6.7)
    row_legend(f,[Line2D([],[],color=c,label=k,marker=m,ls='') for (c,k,m) in [(BLUE,'Scale exposure','o'),(TEAL,'Restored input','s'),(GOLD,'Interaction','D')]],.437)
    f.text(.196,.059,'Top, percentage points (pp), colours clipped at ±5.   A higher false-link rate means more errors.',fontsize=6.1,color=GRAY)
    f.text(.196,.031,'Bottom, direct segmentation only.   Markers and bars give means and 95% t intervals across seeds.',fontsize=6.1,color=GRAY)
    out=pd.concat([rows.assign(analysis='matched_difference'),e.assign(analysis='factorial')],ignore_index=True)
    save(f,'22_multiscale',out,'Matched fine-tuning with mixed object scales and restored views.',
         'Top, all estimates are paired within the same training seed, image source and method. Bottom, the two main effects are averaged over the other factor and the interaction is a difference in differences in the direct segmentation arms. Mosaic fine-tuning and standard fine-tuning both use 2,431 examples per epoch for six epochs. The number of contributing source patches differs. The UK and YTU columns represent separate out-of-source addenda and are not pooled into either primary column.',
         source='multiscale_test_seeds.csv and multiscale_confirm_seeds.csv plus corresponding effects_seeds tables')
if __name__=='__main__':run()
