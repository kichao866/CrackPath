"""Native grid output densities, observed changes and tile selection. No reference assumed."""
from visual_style import *
from engineering_stats import read
from matplotlib.colors import PowerNorm, ListedColormap
def blocks(m):
    assert m.shape==(6144,8192)
    return m.reshape(48,128,64,128).sum((1,3)).astype('int32')
def field_data(seeds):
    blocks_by_id={};tables=[]
    for n in (1,2,3):
        b=[];v=[];ids=[]
        for s in seeds:
            p=Path('results/field')/str(s)/str(n)
            meta=read_json(p/'complete.json')
            assert meta['reference']==False and meta['tiles']==4015 and meta['restored']==2008
            base,post=(read(p/(k+'.png')) for k in ['bicubic','crackpath50'])
            raw=blocks(post);change=blocks(base^post)
            assert change.sum()==meta['new_pixels']+meta['deleted_pixels']
            assert raw.sum()==meta['post_pixels']
            q=pd.read_csv(p/'decisions.csv.gz')
            assert len(q)==4015 and not q.duplicated(['y','x']).any()
            t=q.pivot(index='y',columns='x',values='recovered')
            assert t.shape==(55,73)
            v.append(t.to_numpy())
            b.append(np.stack([raw,change]))
            ids.append(meta['source_sha256'])
            y,x=np.indices((48,64))
            tables.append(pd.DataFrame(dict(case=n,seed=s,grid='nonoverlap',y=128*y.ravel(),x=128*x.ravel(),positive_pixels=raw.ravel(),edits=change.ravel())))
            tables.append(q[['y','x','recovered','bits']].assign(case=n,seed=s,grid='inference'))
        assert len(set(ids))==1
        post,change=np.mean(b,axis=0)
        blocks_by_id[n]=[post/128**2*100,np.sum(v,axis=0),change]
    return blocks_by_id,pd.concat(tables,ignore_index=True)
def plot():
    f,q=field_data(SEEDS)
    fig=figure(168)
    fig.text(.05,.965,'Donghai Bridge   /   8,192 × 6,144 pixels',fontsize=9.2,weight='bold')
    fig.text(.954,.965,'Unlabelled scenes     3 seeds     50% budget',ha='right',fontsize=6.9,color=GRAY)
    cm=[LinearSegmentedColormap.from_list('density',['#F1F4F5','#74BEAD','#005C58','#153C40']),
        ListedColormap(['#F2F4F5','#C0D4E9','#789BC4','#244779']),
        LinearSegmentedColormap.from_list('change',['#F2F4F5','#E9C082','#C25537','#822938'])]
    maxima=[max(item[k].max() for item in f.values()) for k in range(3)]
    norm=[PowerNorm(.37,0,np.ceil(maxima[0]/5)*5),mpl.colors.BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),
          PowerNorm(.33,0,np.ceil(maxima[2]/20)*20)]
    names=['Predicted foreground','Recovery frequency','Changed pixels']
    g=fig.add_gridspec(3,3,left=.055,right=.971,top=.89,bottom=.17,hspace=.235,wspace=.055)
    for i,(n,items) in enumerate(f.items()):
        for k,x in enumerate(items):
            a=fig.add_subplot(g[i,k])
            img=a.imshow(x,norm=norm[k],cmap=cm[k],interpolation='nearest',origin='upper',aspect='equal')
            a.set_axis_off()
            if i==0:
                title(a,'abc'[k],names[k])
            if k==0:
                a.text(-.063,.5,'Scene '+str(n),va='center',rotation=90,ha='center',transform=a.transAxes,weight='bold',fontsize=7.2)
            txt=[f'{x.mean():.3f}% positive',f'{np.mean((x==0)|(x==3))*100:.1f}% unanimous',f'{x.sum():,.0f} edited pixels'][k]
            a.text(.5,-.091,txt,transform=a.transAxes,color=GRAY,ha='center',va='center',fontsize=6.35)
            if i==2:
                axis=a.get_position()
                cax=fig.add_axes([axis.x0+.005,.099,axis.width-.01,.01])
                top=norm[k].vmax
                tick=[[0,1,5,10,top],[0,1,2,3],[0,1,10,round(top*.30),top]][k]
                bar=fig.colorbar(img,cax=cax,orientation='horizontal',ticks=sorted(set(tick)))
                bar.outline.set_visible(False);bar.ax.tick_params(length=1.8,pad=1.2,labelsize=6.3)
                bar.set_label(['Mean area in block (%)','Seeds selecting the tile','Mean edits per block'][k],labelpad=2.,fontsize=6.5)
    fig.text(.5,.018,'Density and edits use 128 × 128 disjoint blocks. Recovery uses overlapping tiles. No reference masks are available.',ha='center',fontsize=6.55,color=GRAY)
    save(fig,'09_field',q,'Native-resolution inference changes a small subset of pixels in the field scenes.',
        'Each row contains one complete SZCrack unlabelled photograph, represented by model outputs only. The first and third maps aggregate non-overlapping 128-pixel blocks over three seeds and use power-scaled colour. The centre map counts decisions over seeds on the real 55 by 73 overlapping tiling grid with stride 112. Unanimous includes both selected and unselected tiles. Edits count all changed labels relative to the bicubic prediction. No accuracy may be inferred.',
        kind='spatial summaries of measured model outputs',source='results/field/{seed}/{case}')
if __name__=='__main__':plot()
