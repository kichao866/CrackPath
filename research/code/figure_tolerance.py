"""Robustness to how paths are matched and how close negative pairs are allowed to be."""
from visual_style import *
MEASURES={'default':'Reference definition','at_anchor':'Exact anchor','snap2':'Match within 2 px','snap6':'Match within 6 px',
          'thin0':'No dilation','thin1':'Dilate by 1 px','wide3':'Dilate by 3 px','cover50':'Coverage ≥50%','cover90':'Coverage ≥90%',
          'cover100':'Full coverage','four_neighbors':'4-neighbour mask','two_pixels':'Distinct pixels','margin8':'Separation >8 px',
          'margin12':'Separation >12 px','margin24':'Separation >24 px','strict':'Combined strict rule'}
GROUP=[('crackpath',TEAL,'o'),('union',GOLD,'s'),('geometry',BLUE,'^')]
def run():
    t=pd.read_csv(TABLE/'tolerance_seeds.csv');t=t[t.scope=='ALL'].copy()
    assert set(t.setting)==set(MEASURES)
    fig=figure(201)
    row_legend(fig,[Line2D([],[],marker=mk,color=c,ls='',label=DISPLAY[k]) for k,c,mk in GROUP],.979)
    gr=fig.add_gridspec(1,2,left=.198,right=.902,bottom=.343,top=.897,wspace=.158)
    rows=[]
    for j,(letter,var,cap) in enumerate([('a','connected','Reference paths connected'),('b','false_link','False links')]):
        ax=fig.add_subplot(gr[0,j]);title(ax,letter,cap)
        ax.set_ylim(len(MEASURES)-.37,-.69)
        ax.set_yticks(range(len(MEASURES)),list(MEASURES.values()) if j==0 else ['']*len(MEASURES))
        ax.tick_params(axis='y',length=0)
        ax.grid(axis='x');ax.spines['left'].set_visible(False);ax.axvline(0,c=GRAY,lw=.74)
        ax.set_xlabel('Change from bicubic (pp)')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.axhspan(-.59,.46,color='#E6F4EF',zorder=-3)
        for v in (3.5,6.5,9.5,11.5,14.5):ax.axhline(v,color='#D0DADE',lw=.52)
        ax.margins(x=.085)
        if j==1:ax.text(1.045,1.022,'Pairs',transform=ax.transAxes,fontsize=6.5,weight='bold',ha='left')
        for i,key in enumerate(MEASURES):
            g=t[t.setting==key]
            unused=(key.startswith('margin') if not j else i in range(4,10))
            if unused:
                ax.axhspan(i-.5,i+.5,color='#F1F4F6',zorder=-4,lw=0)
                continue
            items=g.pivot(columns='method',index='seed',values=var)
            n=int(g['negative' if j else 'positive'].iloc[0])
            if j==1:ax.text(1.045,i,format(n,','),transform=ax.get_yaxis_transform(),fontsize=6.2,va='center',color=GRAY)
            for shift,(method,col,marker) in zip([-.232,0,.232],GROUP):
                delta=100*(items[method]-items['bicubic']);u,e=intervals(delta)
                ax.errorbar(u,i+shift,xerr=e,marker=marker,c=col,elinewidth=.76,capsize=1.32,ls='',ms=3.4,mec='white',mew=.44)
                for seed,value in delta.items():rows.append(dict(panel=letter,setting=key,method=method,metric=var,units='pp',
                    seed=seed,value=value,reference=items.loc[seed,'bicubic'],estimate=items.loc[seed,method],pairs=n))
    ax=fig.add_axes([.198,.131,.704,.105])
    title(ax,'c','New false links by matching pattern')
    group=[('Same pixel',PURPLE),('Distinct, ≤8 px',GOLD),('Distinct, >8 px',BLUE)]
    ax.legend(handles=[Patch(facecolor=col,label=label) for label,col in group],ncol=3,loc='center right',
        bbox_to_anchor=(1.1,1.43),borderaxespad=0,handlelength=1.08,columnspacing=1.45,fontsize=6.3)
    totals=[]
    for row,(method,_,_) in enumerate(GROUP):
        g=t[(t.setting=='default')&(t.method==method)].set_index('seed')
        assert (g.new_false_close>=g.new_false_same_pixel).all()
        series=[g.new_false_same_pixel,g.new_false_close-g.new_false_same_pixel,g.new_false_far]
        assert (sum(series)==g.n01).all()
        x=0
        for (lab,col),vals in zip(group,series):
            width=vals.mean()
            ax.barh(row,width,height=.59,left=x,color=col)
            x+=width
            for s,v in vals.items():rows.append(dict(panel='c',setting='default',method=method,metric=lab,units='count',
               seed=s,value=v,estimate=v,pairs=g.loc[s,'negative']))
        totals.append(x)
        ax.annotate(f'{x:,.1f}',(x,row),xytext=(4,0),textcoords='offset points',ha='left',va='center',fontsize=6.5,weight='bold')
    ax.set_xlim(0,max(totals)*1.14);ax.set_ylim(2.5,-.5)
    ax.set_yticks(np.arange(3),[DISPLAY[k] for k,_,_ in GROUP])
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x')
    ax.set_xlabel('Newly connected negative pairs per seed')
    fig.text(.198,.046,'Points and intervals show paired three-seed means and 95% t intervals.   pp, percentage points.',fontsize=6.4,color=GRAY)
    fig.text(.198,.024,'Grey bands omit changes that do not affect that endpoint.   Counts in c use the reference definition.',fontsize=6.4,color=GRAY)
    save(fig,'24_tolerance',pd.DataFrame(rows),'Sensitivity of connection and false-link changes to anchor matching and coverage.',
         'All comparisons use the same six test datasets and the same predictions. The reference rule uses a 4 px search radius, 2 px dilation, at least 70% route coverage, and 8-neighbour predicted components. The combined strict rule uses 2 px, 1 px, 90%, two distinct matched pixels and negative-pair separation greater than 8 px. Panel b gives the number of negative pairs across reference images. Panel c decomposes newly linked negative pairs rather than a change in the total rate.',source='tolerance_seeds.csv')
if __name__=='__main__':run()
