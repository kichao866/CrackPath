"""Uniform subset projection and the influence of empty labels on pair supervision."""
from visual_style import *
def chart():
    a=pd.read_csv(TABLE/'interaction_projection_seeds.csv')
    b=pd.read_csv(TABLE/'utility_parts_seeds.csv')
    fig=figure(159)
    pos=[[.192,.631,.282,.275],[.675,.631,.284,.275],[.192,.222,.282,.272],[.675,.222,.284,.272]]
    axs=[fig.add_axes(z) for z in pos]
    points=[]
    def record(letter,data,item,value,group):
        for s,v in zip(data.seed,data[value]):
            points.append(dict(panel=letter,source=item,condition=group,statistic=value,seed=s,fraction=v,percent=100*v))
    def frame(ax):
        ax.grid(axis='x');ax.tick_params(axis='y',length=0,pad=4)
    x=axs[0];frame(x)
    title(x,'a','Share of utility variance')
    data=a[a.scope=='ALL'].sort_values('seed')
    keys=['single_share','in_graph_share','missing_share','higher_share']
    labs=['One region','Graph pair','Non-edge pair','Order ≥3']
    x.set_xscale('log');x.minorticks_off();x.set_xlim(.035,175)
    x.set_xticks([.1,1,10,100],['0.1','1','10','100'])
    x.set_yticks(range(4),labs);x.set_ylim(3.55,-.55)
    x.set_xlabel('Share across all operation sets (%)')
    for i,key in enumerate(keys):
        values=data[key].to_numpy()*100
        x.plot([values.min(),values.max()],[i,i],color=TEAL,lw=1.4)
        x.scatter(values,i+np.array([-.115,0,.115]),s=14,marker='o',facecolors=TEAL,edgecolors='white',lw=.4,zorder=3)
        side=values.mean()>20
        x.annotate(f'{values.mean():.3f}%',(values.min() if side else values.max(),i),xytext=(-6 if side else 6,0),
                   textcoords='offset points',ha='right' if side else 'left',va='center',color=INK,fontsize=6.6)
        record('a',data,'ALL',key,labs[i])
    x=axs[1];frame(x)
    title(x,'b','Edges and second-order terms')
    scopes=['ALL','DeepCrack','CRACK500','S2DS','SZCrack','SegCODEBRIM','UAV-CrackX']
    x.set_yticks(range(len(scopes)),[SHORT[k] for k in scopes]);x.set_ylim(len(scopes)-.45,-.55)
    x.set_xlabel('Across-seed mean (%)');x.set_xticks([0,25,50,75,100]);x.set_xlim(0,100)
    x.axhline(.5,lw=.65,color=LIGHT)
    for i,name in enumerate(scopes):
        data=a[a.scope==name]
        u,v=100*data.edge_density.mean(),100*data.graph_pair_coverage.mean()
        x.plot([u,v],[i,i],color=GRAY,alpha=.6,lw=.8)
        for point,key,col,form in [(u,'edge_density',BLUE,'o'),(v,'graph_pair_coverage',TEAL,'s')]:
            x.plot(point,i,form,ms=4.1,markeredgewidth=.5,markeredgecolor='white',color=col)
            record('b',data,name,key,'all')
    x.legend(handles=[Line2D([],[],ls='none',color=c,marker=m,label=l) for l,c,m in [('Pairs kept',BLUE,'o'),('Pair variance kept',TEAL,'s')]],
        loc='upper center',ncol=2,bbox_to_anchor=(.48,-.21),columnspacing=1.,handletextpad=.1,borderaxespad=0)
    x=axs[2];frame(x)
    title(x,'c','Isolated edge interactions')
    x.set_xlim(0,101);x.set_xticks([0,25,50,75,100]);x.set_ylim(3.62,-.63)
    x.set_yticks(range(4),['All labels','Crack present','All labels','Crack present']);x.axhline(1.5,color=LIGHT)
    x.set_xlabel('Share (%)')
    for i,(key,sub) in enumerate([('route_given_active','all'),('route_given_active','with_crack'),('pair_intensity_routes','all'),('pair_intensity_routes','with_crack')]):
        d=b[(b.scope=='ALL')&(b.subset==sub)].sort_values('seed')
        color=PURPLE if i<2 else GOLD
        values=100*d[key].to_numpy()
        x.plot([values.min(),values.max()],[i,i],lw=1.1,color=color)
        x.scatter(values,i+np.array([-.105,0,.105]),s=14,facecolor=color,edgecolor='white',lw=.35,zorder=3)
        upper=values.mean()>75
        x.annotate(f'{values.mean():.2f}%',(values.min() if upper else values.max(),i),xytext=(-6 if upper else 6,0),
                   textcoords='offset points',ha='right' if upper else 'left',va='center',color=INK,fontsize=6.6)
        record('c',d,'ALL',key,sub)
    x.legend(handles=[Line2D([],[],ls='none',color=c,marker='o',label=l) for l,c in [('Route-active fraction',PURPLE),('Squared ratio',GOLD)]],
             loc='upper center',ncol=2,bbox_to_anchor=(.47,-.21),columnspacing=1.,handletextpad=.1,borderaxespad=0)
    x=axs[3];frame(x)
    title(x,'d','S2DS with and without blanks')
    x.set_xlim(0,102);x.set_xticks([0,25,50,75,100]);x.set_ylim(2.6,-.6)
    x.set_yticks(range(3),[f'Seed {s}' for s in SEEDS])
    x.set_xlabel('First-order share of variance (%)')
    for i,s in enumerate(SEEDS):
        d=b[(b.seed==s)&(b.scope=='S2DS')].set_index('subset')
        u,v=[100*d.loc[k].both_linear_within for k in ('all','with_crack')]
        x.plot([u,v],[i,i],color=GRAY,lw=.85)
        for point,key,col,form in [(u,'all',BLUE,'o'),(v,'with_crack',TEAL,'s')]:
            x.plot(point,i,form,ms=4.7,color=col,markeredgecolor='white',markeredgewidth=.55)
            record('d',d.loc[[key]],'S2DS','both_linear_within',key)
    x.legend(handles=[Line2D([],[],ls='none',color=c,marker=m,label=l) for l,c,m in [('All 93 images',BLUE,'o'),('27 positives',TEAL,'s')]],
        loc='upper center',ncol=2,bbox_to_anchor=(.48,-.21),columnspacing=1.,handletextpad=.1,borderaxespad=0)
    fig.text(.049,.074,'a, c   Points are individual seeds. Labels give the mean. Panel a uses a log scale.',fontsize=6.5,color=GRAY)
    fig.text(.049,.048,'c       Fraction of nonzero interactions with a route term, and ratio of summed squares (route / total).',fontsize=6.5,color=GRAY)
    fig.text(.049,.022,'d       Blank reference masks can have a single optimum when all spurious pixels can be removed.',fontsize=6.5,color=GRAY)
    save(fig,'26_components',pd.DataFrame(points),'Single edits dominate uniform subset variance. Empty targets change edge statistics.',
         'Retrospective analysis of the utility of every combination over up to 14 proposed edits. Only the six main test domains are pooled. Graph coverage means the share of second-order variance associated with actual edges. The route term is the sum of three path components and can covary with pixel overlap. Ratios of squares are not a partition into causal contributions.',
         source='interaction_projection_seeds.csv, utility_parts_seeds.csv')
if __name__=='__main__':chart()
