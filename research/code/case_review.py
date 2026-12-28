"""Deterministic case panel and full per-seed failure lists.
This module is descriptive only. No case changes the policy or decision thresholds.
"""
from visual_style import *
import cv2,sys,gzip,csv
from predictions import Reader
from budgets import main_folder
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Rectangle
from operations import MAX_N
from operation_review import read,labels
from metrics import reference
DEST=Path('results/cases')
CASE_SEED=3407
NAMES={'connect':'Recovered connection','break':'New break','false':'New false link','miss':'Unchanged miss'}
CBG='#F3F5F6';CTP='#20394B';CFN='#3C79B6';CFP='#B4432B';GOOD='#00786A';BAD='#B13F66'
def pool(s):
    root=main_folder(s)
    f=pd.read_csv(root/'images.csv.gz')
    f=f[f.ds.isin(DOMAINS+PRIMARY_EXTERNAL)&f.split.isin(['test','external'])]
    a=f[f.method=='bicubic'].set_index('id').sort_index()
    b=f[f.method=='crackpath'].set_index('id').loc[a.index]
    c=f[f.method=='real'].set_index('id').loc[a.index]
    g=f[f.method=='geometry'].set_index('id').loc[a.index]
    decisions=pd.read_csv(root/'decisions.csv.gz').set_index('id').loc[a.index]
    x=b[['ds','group','split','area','positive_paths','negative_paths','p00','p01','p10','p11','n00','n01','n10','n11']].copy()
    x['seed']=s;x['unchanged']=(b.path_key=='bicubic').astype(int)
    for k in ['iou','dice','cldice','apls','connected','false_link','utility','fp','fn','longest_gap']:
        x[k+'_before']=a[k];x[k+'_real']=c[k];x[k+'_after']=b[k];x[k+'_geometry']=g[k];x['delta_'+k]=b[k]-a[k]
    for k in ('n_nodes','diff','represented','bits_crackpath','chosen_nodes','estimated_u','budget'):x[k]=decisions[k]
    x['case_connect']=((x.p01>x.p10)&(x.n01==0)&(x.delta_iou>=0)).astype(int)
    x['case_break']=(x.p10>x.p01).astype(int)
    x['case_false']=(x.n01>x.n10).astype(int)
    x['case_miss']=((x.unchanged==1)&(x.iou_after<.3)&(x.area>100)&(x.positive_paths>0)).astype(int)
    x['category']=np.select([x.unchanged==1,x.delta_utility>1.e-5,x.delta_utility< -1.e-5],
                            ['unchanged','improved','worsened'],'edited_near_zero')
    x['disagreement_efficiency']=np.divide(x.represented,x['diff'],out=np.zeros(len(x)),where=x['diff']>0)
    assert len(x)==4502 and (x.delta_utility[x.unchanged==1]==0).all()
    return x.reset_index()
def pick(x):
    # S2DS is counted in full tables; its reference raster is not reproduced in the figure.
    used=set();chosen=[];tables=[]
    for name in NAMES:
        eligible=x[(x['case_'+name]==1)&(x.ds!='S2DS')].copy()
        key='iou_after' if name=='miss' else 'delta_utility'
        eligible=eligible.sort_values([key,'id'],kind='stable').reset_index(drop=True)
        eligible['rank']=np.arange(1,len(eligible)+1)
        eligible['total']=len(eligible);eligible['case']=name;eligible['order']=key
        assert len(eligible)>0
        midpoint=(len(eligible)-1)/2
        ix=next(i for i in sorted(range(len(eligible)),key=lambda j:(abs(j-midpoint),j)) if eligible.group.iloc[i] not in used)
        used.add(eligible.group.iloc[ix])
        eligible['plotted']=(eligible.index==ix).astype(int)
        chosen.append(eligible.iloc[ix]);tables.append(eligible)
    t=pd.concat(tables,ignore_index=True)
    t.to_csv(DEST/'selection_pool.csv.gz',index=False,float_format='%.10g')
    return pd.DataFrame(chosen).reset_index(drop=True)
def focus(y,b,a,route=None):
    # 128-grid window with most changed pixels, or most missed positives in an unchanged failure.
    pix=(a!=b).astype(np.float32)
    if not np.any(pix):pix=((y>0)&(b==0)).astype(np.float32)
    if route is not None and len(route):
        lin=np.zeros_like(pix,dtype=np.uint8);lin.ravel()[np.array(route,int)]=1
        close=cv2.dilate(lin,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
        if (pix*close).sum()>0:pix=pix*close
    if not pix.any():pix=y.astype(np.float32)
    sat=cv2.integral(pix)
    count=sat[128:,128:]+sat[:-128,:-128]-sat[:-128,128:]-sat[128:,:-128]
    locs=np.argwhere(count==count.max())
    cy,cx=np.argwhere(pix>0).mean(axis=0)
    yy,xx=min(locs,key=lambda z:(z[0]+63.5-cy)**2+(z[1]+63.5-cx)**2)
    return int(yy),int(xx)
def compare(mask,y):
    return np.select([(mask>0)&(y>0),(mask==0)&(y>0),(mask>0)&(y==0)],[1,2,3],0)
def route_data(t):
    root=main_folder(CASE_SEED)
    f=pd.read_csv(root/'images.csv.gz')
    keys=f[f.id.isin(t.id)&(f.method=='crackpath')].set_index('id').path_key.to_dict()
    out=[]
    with gzip.open(root/'paths.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            if row['id'] in keys and row['key']==keys[row['id']] and row['direction']=='gt':out.append(row)
    a=pd.DataFrame(out);a.to_csv(DEST/'illustrated_routes.csv',index=False)
    return a
def raster(ax,x,colors):
    cmap=ListedColormap(colors)
    ax.imshow(x,cmap=cmap,vmin=-.5,vmax=len(colors)-.5,interpolation='nearest',origin='upper')
    ax.set_axis_off()
def characterisation():
    DEST.mkdir(parents=True,exist_ok=True)
    table=pick(pool(CASE_SEED))
    truth={r['id']:r for r in select(['test','external'],DOMAINS+PRIMARY_EXTERNAL)}
    routes=route_data(table)
    fig=figure(193)
    titles=['Full image (base)','Base crop','Direct SR crop','CrackPath crop','Changes']
    grid=fig.add_gridspec(4,5,left=.042,right=.978,top=.888,bottom=.089,hspace=.37,wspace=.053)
    operations=Path(f'results/operations/{CASE_SEED}')
    data=read(operations);index={u:i for i,u in enumerate(data['id'])}
    arrays={};metadata=[]
    with Reader(main_folder(CASE_SEED)) as reader,(operations/'regions.zst').open('rb') as f:
        for i,r in table.iterrows():
            uid=r.id
            _,y=read_pair(truth[uid])
            base,sr,post=(reader.read(uid,m) for m in ('bicubic','real','crackpath'))
            reg=labels(f,data['offset'],index[uid]);flag=int(r.bits_crackpath)
            mask=(((1<<reg.astype('int32'))&(flag<<1))>0)
            assert np.array_equal(base^mask,post)
            pos=routes[routes.id==uid];choice=-1;path=[]
            if r['case'] in ['connect','break','false']:
                state,neg=dict(connect=('1','0'),false=('1','1'),**{'break':('2','0')})[r['case']]
                hit=pos[(pos.state==state)&(pos.negative==neg)]
                assert len(hit)>0,(r['case'],pos.state.unique())
                choice=int(hit.route.iloc[0])
                if int(neg)==0:path=reference(y).coords()[choice]
                else:path=[int(hit.start_flat.iloc[0]),int(hit.end_flat.iloc[0])]
            yy,xx=focus(y,base,post,path)
            crop=np.s_[yy:yy+128,xx:xx+128]
            edit=np.select([(base!=post)&(post==y),(base!=post)&(post!=y)],[1,2],0)
            for k,v in [('base_error',compare(base,y)),('sr_error',compare(sr,y)),('post_error',compare(post,y)),('difference',edit),('regions',reg)]:
                arrays['row'+str(i+1)+'_'+k]=v.astype('uint8')
            metadata.append(dict(y0=yy,x0=xx,crop=128,route=choice,corrected=int((edit==1).sum()),corrupted=int((edit==2).sum()),
                               shown_changes=int(np.count_nonzero(edit[crop])),all_changes=int(np.count_nonzero(edit))))
            axes=[fig.add_subplot(grid[i,k]) for k in range(5)]
            for j,arr in enumerate([compare(base,y),compare(base,y)[crop],compare(sr,y)[crop],compare(post,y)[crop]]):
                raster(axes[j],arr,[CBG,CTP,CFN,CFP])
            axes[0].add_patch(Rectangle((xx-.5,yy-.5),128,128,fill=False,ec='#E3A008',lw=1.1))
            raster(axes[4],edit[crop],[CBG,GOOD,BAD])
            if not np.any(edit):
                axes[4].text(.5,.5,'No edits',transform=axes[4].transAxes,fontsize=6.8,color=GRAY,ha='center',va='center')
            if i==0:
                for a,n in zip(axes,titles):a.set_title(n,pad=21,loc='center',fontsize=6.65,weight='bold')
            ytitle=axes[0].get_position().y1+.009
            fig.text(.042,ytitle,'abcd'[i]+'   '+NAMES[r['case']],fontsize=7.25,weight='bold',va='bottom',ha='left')
            fig.text(.318,ytitle,uid,fontsize=6.2,va='bottom',ha='left')
            fig.text(.976,ytitle,f'Δ IoU {100*r.delta_iou:+.2f} pp     ΔU {r.delta_utility:+.4f}',fontsize=6.4,va='bottom',ha='right',color=GRAY)
    np.savez_compressed(DEST/'illustrated_arrays.npz',**arrays)
    out=pd.concat([table,pd.DataFrame(metadata)],axis=1)
    out.to_csv(DEST/'illustrated_cases.csv',index=False,float_format='%.10g')
    row_legend(fig,[Patch(facecolor=color,label=text) for color,text in [(CTP,'True positive'),(CFN,'Missed'),(CFP,'False positive'),(GOOD,'Corrected'),(BAD,'Made incorrect')]],.978)
    fig.text(.04,.037,'Outlined region, 128 × 128 pixels on the model grid. Changes compare CrackPath with the base mask. Seed 3407.',fontsize=6.45,color=GRAY)
    save(fig,'08_cases',out,'A local edit may recover a route, create a break, introduce a false link or leave a missed region unchanged.',
        'Rows are the median eligible cases with distinct source groups, sorted by utility change or, for unchanged misses, by final IoU. Eligible S2DS cases remain in the counts but their maps are not displayed. Changes refer to the entire image in the numerical labels. The final column compares the base and final masks in the 128-pixel crop. No raw photos are used.',
        kind='categorical pixel-map plate',source='main/segformer_x4_plain_real/3407 and operations/3407, illustrated arrays and case selection pool')
    print(out[['case','ds','rank','total','corrected','corrupted','shown_changes']].to_string(index=False))
def all_failures():
    DEST.mkdir(parents=True,exist_ok=True)
    all_cases=pd.concat([pool(s) for s in SEEDS],ignore_index=True)
    all_cases.to_csv(DEST/'image_audit.csv.gz',index=False,float_format='%.10g')
    summary=[];worst=[]
    for (s,domain),g in all_cases.groupby(['seed','ds']):
        edited=g[g.unchanged==0]
        for key in ('delta_utility','delta_iou'):
            bad=edited[edited[key]<-1e-5].sort_values([key,'id']).head(20)
            worst.append(bad.assign(rank_by=key,rank=np.arange(len(bad))+1))
        row=dict(seed=s,scope=domain,total=len(g),edits=int((g.unchanged==0).sum()),
                 worsened=int((g.category=='worsened').sum()),improved=int((g.category=='improved').sum()),
                 unchanged=int(g.unchanged.sum()),near_zero=int((g.category=='edited_near_zero').sum()),
                 no_operation_candidates=int((g.n_nodes==0).sum()),changed_cap=int((g.n_nodes==MAX_N).sum()),
                 net_positive=int((g.p01>g.p10).sum()),net_false=int((g.n01>g.n10).sum()),
                 new_break=int((g.p10>0).sum()),created_false=int((g.n01>0).sum()),false_removed=int((g.n10>0).sum()),
                 total_difference_px=int(g['diff'].sum()),represented_px=int(g.represented.sum()))
        for name in NAMES:row['case_'+name]=int(g['case_'+name].sum())
        summary.append(row)
    pd.DataFrame(summary).to_csv(DEST/'failure_counts.csv',index=False)
    pd.concat(worst,ignore_index=True).to_csv(DEST/'worst_per_domain.csv',index=False,float_format='%.10g')
    common=all_cases.groupby(['id','group','ds']).agg(n=('seed','size'),mean_effect=('delta_utility','mean'),
        fraction_harm=('delta_utility',lambda x:np.mean(x< -1e-5)),false_all=('case_false','min'),break_all=('case_break','min'),miss_all=('case_miss','min'))
    assert len(common)==4502 and common.n.eq(3).all()
    common.sort_values('mean_effect').to_csv(DEST/'across_seed_audit.csv',float_format='%.10g')
if __name__=='__main__':
    for arg in sys.argv[1:] or ['plate','all']:
        if arg=='plate':characterisation()
        elif arg=='all':all_failures()
        else:raise ValueError(arg)
