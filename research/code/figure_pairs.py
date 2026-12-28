"""Real, label-verified local mechanisms. A and B are interventions, not additional model output."""
from case_review import CASE_SEED,CBG,CTP,CFN,CFP,compare,raster
from visual_style import *
from matplotlib.patches import Rectangle
from pair_events import TAGS,DEST,main_folder,Reader,read,edited,labels,reference
def draw():
    ev=pd.read_csv(DEST/f'path_interactions_{CASE_SEED}.csv.gz')
    data=ev[ev.ds.isin((*DOMAINS,*PRIMARY_EXTERNAL))&(ev.ds!='S2DS')].copy()
    data=data.sort_values('route').drop_duplicates(['event','id','edge'])
    chosen=[]
    for tag in TAGS:
        g=data[data.event==tag].sort_values(['I','id','edge'])
        assert len(g)>0
        k=(len(g)-1)//2
        chosen.append(dict(**g.iloc[k].to_dict(),within_type=k+1,eligible=len(g)))
    path=Path('results/operations')/str(CASE_SEED)
    desc=read(path);index={u:i for i,u in enumerate(desc['id'])}
    truth={r['id']:r for r in select(['test','external'],DOMAINS+PRIMARY_EXTERNAL)}
    fig=figure(187)
    gs=fig.add_gridspec(4,5,left=.038,right=.965,bottom=.112,top=.86,wspace=.15,hspace=.59,width_ratios=[1,1,1,1,1.32])
    outcomes=['Both edits needed','Either edit suffices','Joint break','Joint false link']
    states=['No edit','A only','B only','A + B']
    source=[];arrays={}
    with Reader(main_folder(CASE_SEED)) as reader,(path/'regions.zst').open('rb') as stream:
        for i,r in enumerate(chosen):
            uid=r['id'];id=index[uid]
            reg=labels(stream,desc['offset'],id)
            base=reader.read(uid,'bicubic')
            _,gt=read_pair(truth[uid]);ref=reference(gt)
            xx,yy,size=[int(r[k]) for k in ('x0','y0','crop_px')]
            crop=np.s_[yy:yy+size,xx:xx+size]
            ax=[]
            for j,k in enumerate([0,1<<r['a'],1<<r['b'],(1<<r['a'])|(1<<r['b'])]):
                mask=edited(base,reg,k);values,paths=ref.quick(mask)
                ok=int(paths[int(r['route'])][0])
                assert int(r[['c0','ca','cb','cab'][j]])==ok
                item=dict(**r,variant=states[j],bits=int(k),route_connected=ok,actual_utility=values[0])
                source.append(item)
                ax.append(fig.add_subplot(gs[i,j]))
                pix=compare(mask,gt)[crop].astype('uint8')
                arrays[f'row{i+1}_col{j+1}']=pix
                raster(ax[-1],pix,[CBG,CTP,CFN,CFP])
                for n in (r['a'],r['b']):
                    if (1<<n)&k:
                        iy,ix=np.where(reg[crop]==n+1)
                        ax[-1].add_patch(Rectangle((ix.min()-2.8,iy.min()-2.8),ix.max()-ix.min()+5.6,iy.max()-iy.min()+5.6,fill=False,ec='#CE8709',lw=.75))
                label=['Disconnected','Connected'][ok]
                ax[-1].text(.5,-.065,label,ha='center',va='top',transform=ax[-1].transAxes,fontsize=6.05,
                            color=TEAL if ok!=int(r['negative']) else RED)
                if i==0:ax[-1].set_title(states[j],loc='center',pad=23,weight='bold')
            yy0=ax[0].get_position().y1+.009
            fig.text(.04,yy0,'abcd'[i]+'   '+outcomes[i],weight='bold',fontsize=7.1)
            fig.text(.300,yy0,f"{r['ds']}   /   Route {int(r['route'])}   /   {size} px crop",color=GRAY,fontsize=6.5)
            fig.text(.965,yy0,f"Interaction  {r['I']:+.4f}",ha='right',fontsize=6.6,color=TEAL if r['I']>0 else RED,weight='bold')
            chart=fig.add_subplot(gs[i,4])
            if i==0:chart.set_title('Change in utility',loc='center',pad=23)
            vals=np.array([r['gain_a'],r['gain_b'],r['gain_a']+r['gain_b'],r['gain_both']])*1000
            z=np.array([3,2,1,0])
            colors=[BLUE,BLUE,GRAY,TEAL if r['I']>0 else RED]
            for j,(u,v,c) in enumerate(zip(vals,z,colors)):
                chart.hlines(v,0,u,color=c,lw=.9)
                chart.plot(u,v,marker='s' if j==3 else 'o',markersize=3.55,color=c if j!=2 else 'white',markeredgecolor=c,markeredgewidth=.75,zorder=3)
            chart.set(yticks=z,yticklabels=['A','B','Sum','Joint'],ylim=(-.45,3.45))
            chart.tick_params(axis='y',length=0,pad=2.5,labelsize=5.7)
            chart.tick_params(axis='x',length=1.5,pad=1,labelsize=5.5)
            chart.spines['left'].set_visible(False);chart.axvline(0,c=GRAY,lw=.65)
            assert np.abs(vals).max()<=27
            chart.set(xlim=(-27.5,27.5),xticks=[-20,0,20]);chart.grid(axis='x')
    np.savez_compressed(DEST/'pair_maps.npz',**arrays)
    row_legend(fig,[Patch(color=c,label=k) for c,k in [(CTP,'True positive'),(CFN,'Missed'),(CFP,'False positive')]]+
            [Line2D([],[],marker='o',ls='none',mfc='white',mec=GRAY,label='Sum of single edits'),Line2D([],[],marker='s',ls='none',color=INK,label='Joint edit')],.973)
    fig.text(.04,.047,'Boxes mark edited regions. Each row tracks one route. Row d tests two points on distinct reference components.',fontsize=6.25,color=GRAY)
    fig.text(.04,.025,'Right column, ΔU × 1,000. Interaction labels use unscaled units. Examples are selected from the candidate library, seed 3407.',fontsize=6.25,color=GRAY)
    save(fig,'10_pair_mechanisms',pd.DataFrame(source),'The sign of a measured pair effect depends on which reference route changes.',
        'Same crop and same two signed operations within each row. Connection is tested on the entire 512 grid. Each example is the lower median by signed measured interaction among eligible pairs with the specified path pattern and nonzero aggregate path effect, excluding the S2DS display subset. A candidate need not be chosen by inference. Sum is ΔU(A) + ΔU(B), joint is the measured ΔU(A,B).',
        kind='categorical pixel maps with paired dot plots',source='path_interactions_3407.csv.gz, main masks, operation archive and pair_maps.npz')
if __name__=='__main__':draw()
