"""A decision trace reconstructed only from scored predictions, measured labels and stored graph tensors."""
from visual_style import *
from predictions import Reader
from budgets import main_folder,selected_ranks
from operation_review import read,labels,edited
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
def cohort():
    root=main_folder(3407)
    f=pd.read_csv(root/'images.csv.gz')
    d=pd.read_csv(root/'decisions.csv.gz')
    d=d[d.split.isin(['test','external'])&(d.ds=='SZCrack')].sort_values('id',kind='stable').reset_index(drop=True)
    d['order']=selected_ranks(d,['budget']).budget
    d=d.sort_values('order',kind='stable')
    cap=(len(d)*50+50)//100
    a=f[f.method=='real'][['id','p00','p01','p10','p11','n00','n01','n10','n11']]
    d=d.merge(a,on='id',validate='1:1')
    d['eligible']=((d.order<=cap)&(d.chosen_nodes>=3)&(d.p01>0)&(d.p10>0)&(d.p00>0)&(d.p11>0)&(d.n01+d.n10>0))
    z=d[d.eligible]
    ex=z.iloc[(len(z)-1)//2]
    return d,cap,ex,f[f.id==ex.id].set_index('method')
def plot():
    d,cap,ex,f=cohort()
    folder=Path('results/operations/3407')
    data=read(folder)
    row=list(data['id']).index(ex.id)
    n,e=int(ex.n_nodes),int(ex.n_edges)
    assert data['n'][row]==n and data['e'][row]==e
    A=data['x'][row,:n]
    xy=A[:,4:6]*512.
    sign=A[:,0]
    edges=data['pair'][row,:e]
    flags=int(ex.bits_crackpath)
    sel=(flags&(1<<np.arange(n)))>0
    methods=['bicubic','real','independent','crackpath']
    with Reader(main_folder(3407)) as rd,(folder/'regions.zst').open('rb') as stream:
        maps={m:rd.read(ex.id,m) for m in methods}
        reg=labels(stream,data['offset'],row)
    assert np.array_equal(edited(maps['bicubic'],reg,flags),maps['crackpath'])
    for j in range(n):
        ys,xs=np.nonzero(reg==j+1)
        np.testing.assert_allclose([xs.mean(),ys.mean()],xy[j],atol=1.e-4)
    pos=np.where(sel)[0]
    assert len(pos)==3
    fig=figure(183)
    fig.text(.046,.965,'SZCrack   /   '+ex.id.split('_')[-1],weight='bold',fontsize=9.2)
    fig.text(.965,.965,'Seed 3407     ×4     50% domain budget     Full-image scores',ha='right',fontsize=7,color=GRAY)
    rank=fig.add_axes([.135,.653,.323,.218])
    title(rank,'a','Pre-restoration ranking')
    x=d.order.values;y=d.budget.values*1.e3
    rank.axvspan(1,cap,color='#E5F4F0',alpha=1.,lw=0)
    rank.axvline(cap,color=TEAL,ls=(0,(2,2)),lw=.8)
    rank.plot(x,y,color=INK)
    rank.scatter([ex.order],[1.e3*ex.budget],s=22,facecolor=GOLD,zorder=50,edgecolor='white',lw=.6)
    rank.text(.235,.87,f'Rank {ex.order} of {len(d):,}',transform=rank.transAxes,fontsize=6.9,color='#85501D')
    rank.text(.45,.085,f'Top {cap}',transform=rank.transAxes,ha='right',color=TEAL,fontsize=6.4)
    rank.text(.55,.085,'Skip SR',transform=rank.transAxes,color=GRAY,fontsize=6.4)
    rank.set(xlim=(0,len(d)),xticks=[1,350,cap,1050,len(d)],xlabel='Image rank in SZCrack',ylabel=r'Policy score ($\times 10^{-3}$)')
    rank.yaxis.set_major_locator(MaxNLocator(5))
    rank.grid(axis='y')
    a=fig.add_axes([.576,.431,.366,.458])
    title(a,'b','Region graph after restoration')
    for i,j in edges:a.plot(*xy[[i,j]].T,color='#ACB9C3',lw=.8,zorder=1)
    for st,col,marker in ((1,TEAL,'o'),(-1,RED,'s')):
        for b in [False,True]:
            k=(sign==st)&(sel==b)
            a.scatter(*xy[k].T,s=25 if b else 19,marker=marker,facecolor=col if b else 'white',edgecolor=col,lw=1.1,zorder=4 if b else 3)
    for j,dx,dy in zip(pos,[-6,13,0],[18,-15,16]):
        a.annotate(str(j+1),xy[j],xycoords='data',xytext=(dx,dy),textcoords='offset points',fontsize=6.6,fontweight='bold',
                   color=TEAL,ha='center',va='center',arrowprops=dict(arrowstyle='-',color=TEAL,lw=.7,shrinkA=1,shrinkB=4))
    a.set(aspect='equal',xlim=(0,238),ylim=(479,178),xlabel='x (pixels)',ylabel='y (pixels)')
    a.grid()
    a.text(.965,.92,'2 GINE layers  ·  128 units',va='center',ha='right',transform=a.transAxes,fontsize=6.6,color=INK)
    a.text(.965,.84,f'{n} regions  ·  {e} edges',va='center',ha='right',transform=a.transAxes,fontsize=6.6,color=GRAY)
    a.legend(handles=[Line2D([],[],marker=m,lw=0,mec=c,mfc=c if b else 'white',label=l,ms=4.7)
              for m,c,b,l in [('o',TEAL,False,'Add'),('s',RED,False,'Delete'),('o',TEAL,True,'Chosen')]],
              loc='lower right',bbox_to_anchor=(1.,.045),borderpad=0,labelspacing=.64,handlelength=1.,fontsize=6.6)
    ax=fig.add_axes([.048,.367,.427,.155])
    ax.set_axis_off()
    title(ax,'c','Observed path transitions')
    labels_t=['0 → 0','0 → 1','1 → 0','1 → 1']
    cols=[.435,.594,.755,.922]
    for lab,xc in zip(labels_t,cols):ax.text(xc,.915,lab,fontsize=6.4,ha='center')
    counts=[]
    for i,(prefix,method,lab) in enumerate([('p','real','True / SR'),('p','crackpath','True / selected'),('n','real','False / SR'),('n','crackpath','False / selected')]):
        y=.735-i*.198
        val=f.loc[method,[prefix+st for st in ['00','01','10','11']]].to_numpy(dtype=int)
        ax.text(.0,y,lab,ha='left',va='center',fontsize=6.5)
        for k,(v,xc) in enumerate(zip(val,cols)):
            col=INK
            if k in [1,2]:col=TEAL if ((k==1)==(prefix=='p')) else RED
            ax.text(xc,y,str(v),ha='center',va='center',fontsize=7.1,color=col,weight='bold' if k in [1,2] else 'normal')
        if i in [0,2]:ax.axhline(y+.095,lw=.6,color=LIGHT)
        counts.append(val)
    ax.set(xlim=(0,1),ylim=(0,1))
    for i,(m,lab) in enumerate(zip(methods,['Base','Direct SR','Independent','CrackPath'])):
        ax=fig.add_axes([.045+i*.234,.119,.207,.207])
        title(ax,'defg'[i],lab)
        base=maps['bicubic'];x=maps[m]
        view=np.select([(x>0)&(base>0),(x>0)&(base==0),(x==0)&(base>0)],[1,2,3],0)
        ax.imshow(view[224:464,:240],interpolation='nearest',cmap=ListedColormap(['#F2F5F6',INK,TEAL,RED]),vmin=-.5,vmax=3.5)
        ax.set_axis_off()
        r=f.loc[m]
        ax.text(.5,-.105,f'IoU {100*r.iou:.1f}%    FP {r.fp}',transform=ax.transAxes,ha='center',fontsize=6.65)
    row_legend(fig,[Patch(fc=c,label=l) for c,l in [(INK,'Shared with base'),(TEAL,'Added'),(RED,'Removed')]],.064)
    fig.text(.975,.02,'Masks show a 240 × 240 crop. Transitions use the full image and are measured after inference.',fontsize=6.25,color=GRAY,ha='right')
    dest=Path('results/cases');dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/'decision_trace.npz',**maps,xy=xy,node_sign=sign,pair=edges,selected=sel,id=ex.id,
                        regions=reg,counts=np.asarray(counts),crop_yxhw=np.array([224,0,240,240]))
    f.loc[methods].to_csv(dest/'decision_trace_metrics.csv')
    d['plotted']=(d.id==ex.id).astype(int)
    save(fig,'00_decision_trace',d,'The budget head ranks an image before restoration. After restoration, the graph selects a subset of proposed edits.',
         'Illustrative SZCrack case with all four positive states, at least one false-link transition and three or more selected nodes in the restored half. The lower median in policy-rank order is shown. Node centroids are in 512-grid coordinates. Filled symbols indicate selected regions. True and false refer to positive path probes and negative pairs. Each state compares the indicated result to the base, with 1 denoting connection. Panel c is scored after inference and does not enter the decision. The outlines of the crops are identical across d–g. FP is a pixel count.',
         kind='Rank series, empirical centroid graph, transition counts and categorical masks',source='results/cases/decision_trace* and results/operations/3407')
    print(ex.id,flags,sel.sum(),cap,len(d))
if __name__=='__main__':plot()
