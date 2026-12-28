"""Paired external confirmation with variable scene size and largest-cluster sensitivity."""
from visual_style import *
SOURCES={'Masonry':'UK masonry','YTU-CrackIS':'YTU-CrackIS'}
COMP=[('crackpath','bicubic','CrackPath − bicubic'),('expanded','bicubic','Expanded − bicubic'),('expanded','crackpath','Expanded − main'),('expanded','union','Expanded − union'),('expanded','expanded_no_graph','Expanded − no graph')]
def run():
    t=pd.read_csv(TABLE/'confirm_contrasts.csv');g=pd.read_csv(TABLE/'confirm_group_sizes.csv')
    fig=figure(155)
    grid=fig.add_gridspec(2,3,left=.222,right=.968,bottom=.177,top=.832,wspace=.27,hspace=.67)
    legends=[]
    for color,shape,name in [(BLUE,'o','Image weighted'),(TEAL,'s','Scene weighted'),(GOLD,'D','Largest scene omitted')]:
        legends.append(Line2D([],[],marker=shape,color=color,label=name,ls=''))
    row_legend(fig,legends,.982)
    saved=[]
    for i,(scope,display) in enumerate(SOURCES.items()):
        v=g[g.scope==scope]
        assert len(v) in (53,16)
        desc=f'{display}     /     {int(v.images.sum())} images, {len(v)} scene groups, largest group {int(v.images.max())} images'
        fig.text(.222,[.913,.5][i],desc,weight='bold',fontsize=7.3)
        for j,(key,label) in enumerate([('iou','IoU'),('connected','Connection'),('false_link','False links')]):
            ax=fig.add_subplot(grid[i,j])
            LTR='abcdef'[i*3+j]
            title(ax,LTR,label)
            ax.set_yticks(np.arange(len(COMP)),[r[-1] for r in COMP] if not j else ['']*len(COMP))
            ax.set_ylim(len(COMP)-.46,-.54)
            ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
            ax.grid(axis='x');ax.axvline(0,c=GRAY,lw=.7,zorder=1)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.axhline(1.5,c=LIGHT,lw=.7)
            for l,(a,b,label) in enumerate(COMP):
                d=t[(t.scope==scope)&(t.A==a)&(t.B==b)&(t.metric==key)]
                assert len(d)==2
                for mode,shape,col,delta in [('equal_images','o',BLUE,-.2),('equal_scenes','s',TEAL,0.)]:
                    r=d[d.weight==mode].iloc[0]
                    saved.append(dict(panel=LTR,**r.to_dict()))
                    y=l+delta
                    if np.isfinite(r.estimate):
                        ax.plot(100*np.array([r.lo95,r.hi95]),[y,y],lw=.82,color=col)
                        ax.plot(r.estimate*100,y,marker=shape,ms=3.4,mec='white',mew=.45,color=col)
                    if mode=='equal_images' and np.isfinite(r.omit_largest):
                        ax.plot(r.omit_largest*100,l+.2,marker='D',color=GOLD,mec='white',mew=.45,ms=3.35)
                    if mode=='equal_images' and not np.isfinite(r.estimate):ax.text(.5,l,'NA',transform=ax.get_yaxis_transform(),color=GRAY,ha='center',va='center')
            ax.margins(x=.095)
            if i:ax.set_xlabel('Change (pp)')
    fig.text(.222,.072,'Differences in percentage points (pp).   Lines are 95% scene bootstrap intervals, 10,000 draws.',color=GRAY,fontsize=6.25)
    fig.text(.222,.044,'Diamonds show image-weighted differences after excluding the largest scene in each source.',color=GRAY,fontsize=6.25)
    save(fig,'21_confirm',pd.DataFrame(saved),'Two external datasets with unequal scene sizes, separately evaluated.',
         'Paired comparisons on complete seed triplets. All three markers condition on the same trained seeds. Source data, grouping rules and the analysis were fixed prior to computing these new test outcomes. Holding out the largest scene is a sensitivity check without a separate interval. Expanded uses the frozen extra-region rule with the graph. Main means original CrackPath. No graph retains the region rule alone.',
         source='confirm_group_sizes.csv and confirm_contrasts.csv')
if __name__=='__main__':run()
