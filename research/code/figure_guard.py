"""Show actual endpoint assignments and the events changed by addition-only interventions."""
from visual_style import *
from predictions import Reader
from metrics import score,reference
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import cv2
CROP_METHODS=['crackpath','guard_forest','guard_expand']
M=['expanded','guard_drop','guard_forest','guard_expand','fixed_expand']
NAMES=['Free','Drop region','Components','Anchors','Fixed reach']
A='#007A75';B='#D87C32';OTHER='#B5C3CE';POS='#5B3778';BACKGROUND='#F2F5F7'
def snap(m,q):
    y,x=divmod(q,512)
    candidates=[]
    for i in range(max(0,y-4),min(512,y+5)):
        for j in range(max(0,x-4),min(512,x+5)):
            d=(i-y)**2+(j-x)**2
            if d<=16 and m[i,j]:candidates.append((d,i*512+j))
    return min(candidates)[1] if candidates else -1
def example(neg,t,idx,reader):
    metric='n01' if neg else 'p10'
    g=t.pivot(index='id',columns='method',values=metric)
    ids=g[(g.guard_forest>0)&(g.guard_expand==0)&~g.index.str.startswith('S2DS')].index.tolist()
    possible=[]
    for uid in ids:
        _,truth=read_pair(idx[uid]);ref=reference(truth)
        masks=[reader.read(uid,k) for k in CROP_METHODS]
        raw=[score(ref,m)[1] for m in masks]
        for j,(a,b,d,n) in enumerate(ref.paths()):
            if int(n)!=neg or d<10 or d>100:continue
            states=[int(r[j,0]) for r in raw]
            if states!=([0,1,0] if neg else [1,0,1]):continue
            assert [int(r[j,4]) for r in raw]==states
            coords=[int(a),int(b)] if neg else list(ref.coords()[j])
            x=[p%512 for p in coords];y=[p//512 for p in coords]
            if min(x+y)<4 or max(x+y)>507:continue
            possible.append((float(d),uid,j,int(a),int(b),coords,states))
    assert possible,(neg,len(ids))
    possible.sort()
    d,uid,j,a,b,coords,states=possible[len(possible)//2]
    xs=np.array(coords)%512;ys=np.array(coords)//512
    side=max(40,int(max(xs.max()-xs.min(),ys.max()-ys.min())+25))
    x0=int(np.clip(round((xs.max()+xs.min()-side)/2),0,512-side))
    y0=int(np.clip(round((ys.max()+ys.min()-side)/2),0,512-side))
    print('example',neg,len(possible),uid,j,side)
    for k,state in zip(CROP_METHODS,states):
        mask=reader.read(uid,k);_,cc=cv2.connectedComponents(mask,connectivity=8)
        h1,h2=snap(mask,a),snap(mask,b)
        c1,c2=[int(cc.flat[i]) if i!=-1 else 0 for i in [h1,h2]]
        assert int(c1>0 and c1==c2)==state
        im=np.where(mask>0,1,0).astype('uint8')
        if c2:im[cc==c2]=3
        if c1:im[cc==c1]=2
        yield dict(seed=3407,id=uid,method=k,route=j,negative=neg,state=state,start_flat=a,end_flat=b,
                   target_a=h1,target_b=h2,component_a=c1,component_b=c2,reference_length=d,x0=x0,y0=y0,
                   pixels=side,eligible=len(possible)),im[y0:y0+side,x0:x0+side],coords
def draw():
    rows=[];maps={}
    fig=figure(204)
    axgrid=fig.add_gridspec(2,3,left=.056,right=.986,bottom=.384,top=.894,wspace=.014,hspace=.42)
    root=Path('results/guard_test/3407')
    frame=pd.read_csv(root/'relative.csv.gz')
    lookup={r['id']:r for r in select(['test','external'])}
    top=['CrackPath','Protect components','Protect anchors']
    row_legend(fig,[Patch(facecolor=A,label='Component at A'),Patch(facecolor=B,label='Distinct at B'),Patch(facecolor=OTHER,label='Other foreground'),
         Line2D([],[],color=POS,marker='o',ls='',markerfacecolor='white',label='Reference anchors')],.987)
    fig.text(.093,.936,'Positive reference path    /    a break despite preserving components',weight='bold',fontsize=7.55)
    fig.text(.093,.634,'Negative reference pair    /    a new false link',weight='bold',fontsize=7.55)
    with Reader(root) as reader:
        for neg in [0,1]:
            for j,(info,picture,coords) in enumerate(example(neg,frame,lookup,reader)):
                ax=fig.add_subplot(axgrid[neg,j])
                tag='abcdef'[neg*3+j]
                rows.append(dict(panel=tag,**info))
                maps[tag+'_mask']=picture;maps[tag+'_coords']=np.array(coords)
                ax.imshow(picture,origin='upper',interpolation='nearest',cmap=ListedColormap([BACKGROUND,OTHER,A,B]),vmin=-.5,vmax=3.5)
                ax.set_axis_off()
                title(ax,tag,top[j])
                def loc(idx):return np.array([idx%512-info['x0'],idx//512-info['y0']])
                if not neg:
                    x,y=np.array([loc(i) for i in coords]).T
                    ax.plot(x,y,color='white',lw=1.25)
                    ax.plot(x,y,color=POS,lw=.74,linestyle=(0,(2.,1.3)))
                side=info['pixels']
                for a,q,key in [(info['start_flat'],info['target_a'],'A'),(info['end_flat'],info['target_b'],'B')]:
                    v=loc(a)
                    if q>=0:
                        w=loc(q)
                        ax.plot([v[0],w[0]],[v[1],w[1]],lw=.95,c=INK)
                        ax.scatter(*w,c=INK,s=8,edgecolor='white',lw=.5,zorder=6)
                    ax.scatter(*v,s=27,edgecolor=POS,facecolor='white',lw=.85,zorder=7)
                    adj=np.where(v<side/2,1.,-1.)*np.array([8.,8.])
                    ax.annotate(key,v,xytext=tuple(adj),textcoords='offset points',ha='center',va='center',fontsize=6.5,weight='bold',color=POS,
                            bbox=dict(boxstyle='round,pad=.07',fc='white',ec='none',alpha=.87),zorder=9)
                ax.set_xlim(-.5,side-.5);ax.set_ylim(side-.5,-.5)
                missing=[l for l,k in [('A','target_a'),('B','target_b')] if info[k]<0]
                state='Connected' if info['state'] else 'Separate' if not missing else 'Unmatched '+', '.join(missing)
                bad=bool(info['state'])==bool(neg)
                ax.text(.5,-.081,state,ha='center',color=RED if bad else TEAL,transform=ax.transAxes,weight='bold',fontsize=6.55)
                ax.text(.98,.03,f'{side} px',ha='right',va='bottom',color=INK,transform=ax.transAxes,fontsize=5.8,
                        bbox=dict(fc='white',ec='none',pad=.5,alpha=.9))
    t=pd.read_csv(TABLE/'guard_test_relative_seeds.csv')
    t=t[(t.scope=='ALL')&t.method.isin(M)]
    fig.text(.151,.318,'Changes caused by the extra pixels    /    all six test sets',fontsize=7.4,weight='bold')
    sub=fig.add_gridspec(1,3,left=.151,right=.966,bottom=.103,top=.269,wspace=.30)
    for j,(key,topic,color) in enumerate([('p01','New connections',TEAL),('p10','New breaks',RED),('n01','New false links',RED)]):
        ax=fig.add_subplot(sub[0,j])
        tag='ghi'[j];title(ax,tag,topic)
        for i,m in enumerate(M):
            g=t[t.method==m].set_index('seed')[key]
            assert len(g)==3
            for seed,value in g.items():rows.append(dict(panel=tag,method=m,metric=key,seed=seed,value=value))
            ax.hlines(i,0,g.mean(),color=color,alpha=.55,lw=1.05)
            for delta,(_,value) in zip([-.16,0,.16],g.sort_index().items()):
                ax.scatter(value,i+delta,s=9,color=color,alpha=.92,edgecolor='white',lw=.32)
            ax.plot(g.mean(),i,marker='|',ms=6.8,c=INK,mew=.56,zorder=4)
        ax.set_yticks(range(5),NAMES if j==0 else ['']*5)
        ax.set_ylim(4.48,-.47);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.axhspan(2.54,3.46,color='#E8F4F1',zorder=-2)
        ax.grid(axis='x');ax.margins(x=.07);ax.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
        ax.set_xlabel('Events per seed')
    fig.text(.151,.040,'Dashed line, reference skeleton.   Orange marks a separate matched component.   Crop widths are in pixels.',fontsize=6.25,color=GRAY)
    fig.text(.151,.020,'Each dot represents one seed.   Vertical marks show means.   Events are relative to the graph output.',fontsize=6.25,color=GRAY)
    np.savez_compressed('results/cases/guard_crops.npz',**maps)
    save(fig,'25_guard',pd.DataFrame(rows),'Component separation alone does not preserve nearest endpoint associations.',
        'Top, predictions at identical locations from the graph, component-preserving extension and anchor-preserving extension. Within each path type the median eligible route by reference length is illustrated at seed 3407. No reference route is drawn across the negative pair. Lower panels show actual changes after the graph in the six primary test datasets, counted separately per seed. The strict fixed-reach rule cannot introduce a new matchable site.',source='guard_test_relative_seeds.csv, guard_test/3407, cases/guard_crops.npz')
if __name__=='__main__':draw()
