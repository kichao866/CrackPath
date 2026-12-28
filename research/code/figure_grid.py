"""Effects measured at every scale and sensor-degradation condition on the six primary tests."""
from visual_style import *
ROW=['Area only','Gaussian blur','Noise','JPEG','Low light','Motion','Combined']
SCALE=[2,4,8]
KEYS=[('a','Bicubic IoU (%)','iou','bicubic',None,100),('b','IoU change (pp)','iou','crackpath','bicubic',100),
      ('c','Connection change (pp)','connected','crackpath','bicubic',100),('d','False-link change (pp)','false_link','crackpath','bicubic',100),
      ('e','Full-budget ΔU (×10³)','utility','crackpath','bicubic',1000),('f','Half-budget ΔU (×10³)','utility','budget','direct_gain',1000)]
def draw():
    t=pd.read_csv(TABLE/'factor_grid_seeds.csv')
    a=t[t.scope=='ALL']
    assert len(a)==21*3*6 and set(a.n_images)=={4502}
    x=a.set_index(['experiment','method','seed'])
    fig=figure(159)
    rows=[]
    box=fig.add_gridspec(2,3,left=.173,right=.965,top=.867,bottom=.174,hspace=.49,wspace=.223)
    for i,(letter,heading,key,model,base,scale) in enumerate(KEYS):
        ax=fig.add_subplot(box[i//3,i%3])
        title(ax,letter,heading)
        out=np.zeros((7,3))
        for r,m in enumerate(MODES):
            for j,k in enumerate(SCALE):
                tag=f'segformer_x{k}_{m}_real'
                z=[]
                for s in SEEDS:
                    val=x.loc[(tag,model,s),key]
                    ref=0. if base is None else x.loc[(tag,base,s),key]
                    z.append((val-ref)*scale)
                    rows.append(dict(panel=letter,scale=k,mode=m,experiment=tag,endpoint=key,method=model,comparison=base,seed=s,
                        value=val,reference=ref if base else np.nan,display_scale=scale,plotted=z[-1]))
                out[r,j]=np.mean(z)
        assert np.isfinite(out).all()
        if i==0:
            cmap=LinearSegmentedColormap.from_list('mask',['#F5F7F9',BLUE])
            norm=mpl.colors.Normalize(0.,max(1.,out.max()*1.01))
        else:
            lim=max(np.abs(out).max(),.01)
            norm=TwoSlopeNorm(0.,-lim,lim);cmap=DIVERGE
        ax.imshow(out,norm=norm,cmap=cmap,aspect='auto',interpolation='nearest')
        ax.set_yticks(range(7),ROW if i%3==0 else ['']*7)
        ax.set_xticks(range(3),['×2','×4','×8']);ax.tick_params(length=0,pad=4)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.axhline(.5,lw=1.1,color='white')
        for col in (.5,1.5):ax.axvline(col,lw=.6,color='white')
        for (u,v),q in np.ndenumerate(out):
            txt=f'{q:.1f}' if i==0 else ('0.00' if abs(q)<.005 else f'{q:+.2f}')
            lum=np.dot(cmap(norm(q))[:3],[.2126,.7152,.0722])
            ax.text(v,u,txt,ha='center',va='center',fontsize=6.15,color='white' if lum<.56 else INK)
    fig.text(.055,.955,'Scale and degradation at a fixed operating point',weight='bold',fontsize=8.5)
    fig.text(.055,.918,'Same 4,502 images in each cell. Values are means across three paired training seeds.',fontsize=6.9,color=GRAY)
    fig.text(.056,.096,'b–e   CrackPath minus bicubic at full restoration. A positive false-link change indicates more errors.',fontsize=6.45,color=GRAY)
    fig.text(.056,.066,'f   Learned ranking minus direct gain regression at 50% restoration. ΔU denotes utility change, shown in thousandths.',fontsize=6.45,color=GRAY)
    fig.text(.056,.036,'Ranges are scaled independently within each panel. Teal indicates positive differences, red negative. pp, percentage points.',fontsize=6.35,color=GRAY)
    save(fig,'30_grid',pd.DataFrame(rows),'Scale and degradation jointly modify the effect of restoration and selection.',
         'The first row of each panel has only area downsampling. The remaining six rows include a specified corruption. '
         'Nine cells use existing primary and transfer outputs. The other twelve complete the design after the initial analysis. '
         'At half budget, only the ranking changes. Source data include the seed, original metric and reference for every cell.',
         source='factor_grid_seeds.csv')
if __name__=='__main__':draw()
