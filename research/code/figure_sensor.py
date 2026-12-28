"""Original-grid diagnostic. The three training seeds and fixed-image distributions are distinct."""
from visual_style import *
DS={'Masonry':'UK masonry','YTU-CrackIS':'YTU-CrackIS'}
ARMS=[('full','standard_bicubic','Standard, base'),('full','standard_crackpath','Standard, graph'),
      ('full','bicubic','Quarter, base'),('full','crackpath','Quarter, graph'),
      ('native','bicubic','Observed, base'),('native','crackpath','Observed, graph'),
      ('full','direct512','Direct 512')]
def chart():
    tab=pd.read_csv(TABLE/'sensor_seeds.csv')
    px=pd.read_csv(TABLE/'sensor_occupancy.csv')
    assert len(tab)==84 and len(px)==569 and px.id.is_unique
    fig=figure(166)
    records=[]
    for j,(ds,lab) in enumerate(DS.items()):
        x=.187+.472*j
        top=fig.add_axes([x,.595,.298,.328])
        title(top,'ab'[j],lab+'   /   segmentation')
        top.grid(axis='x')
        top.set_xlabel('IoU on the original grid (%)')
        top.set_yticks(range(len(ARMS)),[r[2] for r in ARMS])
        top.set_ylim(len(ARMS)-.47,-.53)
        top.tick_params(axis='y',length=0,pad=4)
        df=tab[tab.scope==ds]
        largest=0.
        for i,(kind,method,key) in enumerate(ARMS):
            if i in (2,4,6):top.axhline(i-.5,color=LIGHT,lw=.78)
            data=df[(df.experiment==kind)&(df.method==method)].sort_values('seed')
            assert len(data)==3
            c=GOLD if method=='direct512' else TEAL if 'graph' in key else BLUE
            form='s' if c==TEAL else 'o' if c==BLUE else 'D'
            vals=data.iou.to_numpy()*100
            largest=max(largest,vals.max())
            top.plot([vals.min(),vals.max()],[i,i],color=c,lw=1.1)
            top.scatter(vals,i+np.array([-.095,0.,.095]),s=13.5,marker=form,facecolor=c,edgecolor='white',lw=.35,zorder=4)
            top.annotate(f'{vals.mean():.2f}',(vals.max(),i),xytext=(5,0),textcoords='offset points',ha='left',va='center',fontsize=6.5)
            for rec in data.itertuples(index=False):
                records.append(dict(panel='ab'[j],source=ds,series=key,experiment=kind,method=method,seed=rec.seed,metric='iou',fraction=rec.iou,percent=rec.iou*100))
        top.set_xlim(0,1.28*largest)
        top.xaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        ax=fig.add_axes([x,.215,.298,.231])
        title(ax,'cd'[j],lab+'   /   label coverage')
        ax.grid(axis='both')
        sample=px[px.ds==ds]
        assert len(sample)==[100,469][j]
        for col,label,color,ls in [('standard','Standard',PURPLE,'--'),('quarter','Quarter',TEAL,'-')]:
            key=col+'_mean_occupancy'
            q=sample.sort_values(key).reset_index(drop=True)
            z=q[key].to_numpy()
            assert (z>0).all() and (z<=1.00001).all()
            pct=100*np.arange(1,len(q)+1)/len(q)
            ax.step(np.r_[0,100*z,100.],np.r_[0,pct,100],where='post',ls=ls,color=color,label=label,lw=1.4)
            for uid,v,p in zip(q.id,z,pct):
                records.append(dict(panel='cd'[j],source=ds,series=label,experiment=col,id=uid,metric='occupancy',fraction=v,percent=v*100,cumulative_percent=p))
        ax.set_xlim(0,102);ax.set_ylim(0,102)
        ax.set_xticks([0,25,50,75,100]);ax.set_yticks([0,25,50,75,100])
        ax.set_xlabel('Mean foreground occupancy (%)');ax.set_ylabel('Cumulative images (%)')
        ax.legend(loc='upper left',handlelength=2.1)
    fig.text(.051,.110,'a, b   Points show seeds and labels show means. The graph uses full restoration. Direct uses the original pixels.',fontsize=6.42,color=GRAY)
    fig.text(.051,.078,'Standard resizes the entire image to a 128 × 128 input. Quarter reduces each side by four. Observed keeps native pixels.',fontsize=6.42,color=GRAY)
    fig.text(.051,.046,'c, d   Occupancy is the foreground fraction in a low-resolution cell, averaged over all labelled foreground locations.',fontsize=6.42,color=GRAY)
    fig.text(.051,.014,'The 100 masonry photos and 469 YTU tiles are supplemental data. The same original mask is used for every comparison.',fontsize=6.42,color=GRAY)
    save(fig,'27_sensor',pd.DataFrame(records),'Field of view changes performance on the two supplementary sources.',
        'Top panels compare IoU on the original annotation grid. The standard condition reprojects stored binary masks by nearest neighbour. Observed reduces per-window scores before blending, quarter blends at the native annotation resolution. Direct 512 uses an unchanged base model. Bottom panels show empirical distributions over the original annotated images, one observation per image. These are post-confirmation checks.',
        source='sensor_seeds.csv, sensor_occupancy.csv')
if __name__=='__main__':chart()
