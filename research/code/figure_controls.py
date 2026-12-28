"""Predeclared controls and diagnostic experiments, explicitly separated."""
from figure_comparisons import *
def mark(c,m,n):
    return Line2D([],[],color=c,marker=m,ls='',label=n)
def lead(fig,text,info,y=.96):
    fig.text(.032,y,text,va='center',fontsize=8.4,weight='bold')
    fig.text(.97,y,info,ha='right',va='center',fontsize=6.75,color=GRAY)
def shortaxes(a,methods,j,title_text,letter,xlabel):
    title(a,letter,title_text)
    y=rows(a,methods,j==0,.61)
    a.set_xlabel(xlabel,fontsize=6.65)
    a.axvline(0,c=GRAY,lw=.66)
    a.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1.,2.,2.5,5.,10.]))
    return y
def matched():
    t=table('topology_fp')
    methods=['learned_fusion','closing','geometry','independent','pair','crackpath']
    l=tidy(t[(t.scope=='ALL')&t.method.isin(methods+['bicubic'])])
    a=contrasts(l,methods)
    f=t[(t.scope=='ALL')&(t.experiment=='within_dataset_iso_fp')]
    assert (f.groupby('seed').fp_total.agg(np.ptp).abs()<1.e-4).all()
    fig=figure(163)
    lead(fig,'False-positive control','4,502 images   /   3 seeds')
    row_legend(fig,[mark(BLUE,'o','Threshold calibrated on source validation'),mark(TEAL,'s','Matched expected FP in each test set')],.935)
    gs=fig.add_gridspec(1,3,left=.195,right=.969,wspace=.262,bottom=.605,top=.846)
    for j,(metric,name,xlab) in enumerate([('iou','Mask overlap','Δ IoU (pp)'),('connected','Path connection','Δ connection (pp)'),('false_link','False links','Δ false links (pp)')]):
        ax=fig.add_subplot(gs[0,j])
        yy=shortaxes(ax,methods,j,name,'abc'[j],xlab)
        for y,m in zip(yy,methods):
            for k,setting in enumerate(['source_calibrated','within_dataset_iso_fp']):
                z=a[(a.experiment==setting)&(a.method==m)].sort_values('seed')
                assert len(z)==3
                errbar(ax,100*z['delta_'+metric],y+.15-k*.3,[BLUE,TEAL][k],['o','s'][k])
    lead(fig,'Equivalent expected cost','Reference     CrackPath at 50% restoration',.478)
    row_legend(fig,[mark(PURPLE,'o','Neural FLOPs'),mark(GOLD,'s','Observed wall time')],.453)
    cost=table('equal_cost')
    cost=cost[(cost.scope=='ALL')&cost.matched].copy()
    qkeys=['experiment','scope','seed']
    ref=cost[cost.method=='budget'].set_index(qkeys)
    pols=['random','low_confidence','global_entropy','local_entropy','direct_gain']
    other=cost[cost.method.isin(pols)].copy()
    for name in ['utility','connected','false_link','iou']:
        other=other.join(ref[name].rename('ref_'+name),on=qkeys)
        other['delta_'+name]=other[name]-other['ref_'+name]
    gs=fig.add_gridspec(1,3,left=.195,right=.969,wspace=.262,bottom=.129,top=.36)
    for j,(metric,name,unit,factor) in enumerate([('utility','Utility','ΔU × 1,000',1000),('connected','Path connection','Δ connection (pp)',100),('false_link','False links','Δ false links (pp)',100)]):
        ax=fig.add_subplot(gs[0,j])
        yy=shortaxes(ax,pols,j,name,'def'[j],unit)
        for y,p in zip(yy,pols):
            for k,setting in enumerate(['matched_estimated_gflop','matched_observed_ms']):
                z=other[(other.experiment==setting)&(other.method==p)].sort_values('seed')
                delta=factor*z['delta_'+metric]
                if len(z)<3:delta=[]
                errbar(ax,delta,y+.15-k*.3,[PURPLE,GOLD][k],['o','s'][k])
    fig.text(.033,.027,'Changes are relative to bicubic in a–c and to the 50% policy in d–f. A positive false-link change is detrimental.',fontsize=6.55,color=GRAY)
    save(fig,'13_matched',pd.concat([a,other],ignore_index=True),
       'Matching pixel errors or computation separates the choice of operating point from model effects.',
       'a–c, source-validation thresholds and an empirical mixture of thresholds giving equal expected false-positive pixel counts within each test set. The latter requires test references. d–f, alternative selection rules minus CrackPath at matched expected neural operations or measured wall time. Interpolation mixes complete quota policies by cost alone. Estimates outside the available range are omitted without extrapolation. Mean and 95% Student t interval over three paired fits.',
       source='topology_fp_seeds.csv and equal_cost_seeds.csv')
def uav():
    x=tidy(table('uav_zoom'))
    assert x.scope.eq('UAV-CrackX').all()
    keep=(x.experiment.str.match('sensor_grid_')&x.method.isin(['crackpath50','crackpath100','bicubic'])) | (x.experiment.str.match('synthetic_x4')&x.method.isin(['crackpath','bicubic']))
    x=x[keep].copy()
    x['zoom']=x.experiment.str.split('zoom').str[1]
    x['condition']=x.experiment.str.split('_zoom').str[0]
    order=['4','8','16','all']
    assert set(order)==set(x.zoom) and len(x)==60
    fig=figure(146)
    lead(fig,'UAV-CrackX by camera zoom','400 labelled images per setting')
    gs=fig.add_gridspec(2,3,left=.117,right=.964,top=.815,bottom=.135,wspace=.27,hspace=.59,height_ratios=[1,1])
    keys=['iou','connected','false_link']
    for j,metric in enumerate(keys):
        for k,setting in enumerate(['sensor_grid','synthetic_x4']):
            g=x[x.condition==setting];a=fig.add_subplot(gs[k,j])
            title(a,'abcdef'[3*k+j],['Mask overlap','Path connection','False links'][j])
            yy=rows(a,order,j==0,.68)
            if not j:
                a.set_yticks(yy,['4×','8×','16×','All'])
                a.set_ylabel('Native grid' if not k else 'Synthetic ×4',labelpad=8,weight='bold',color=GRAY)
            a.axhline(.5,color=LIGHT,lw=.68);a.tick_params(axis='y',length=0)
            for z,y in zip(order,yy):
                for code,dy,colour,m in ([('bicubic',.233,BLUE,'o'),('crackpath50',0,GOLD,'s'),('crackpath100',-.233,TEAL,'D')]
                                         if not k else [('bicubic',.145,BLUE,'o'),('crackpath',-.145,TEAL,'D')]):
                    d=g[(g.zoom==z)&(g.method==code)]
                    assert len(d)==3 and d.n_images.eq(400 if z!='all' else 1200).all()
                    errbar(a,100*d[metric],y+dy,colour,m,3.45)
            a.set_xlabel(['IoU (%)','Connected (%)','False links (%)'][j])
            a.xaxis.set_major_locator(MaxNLocator(nbins=4))
    row_legend(fig,[mark(BLUE,'o','Bicubic'),mark(GOLD,'s','CrackPath 50% of tiles'),mark(TEAL,'D','CrackPath 100%')],.919)
    fig.text(.033,.027,'Each row uses its own observation scale and scoring grid. The 300 unlabelled images are excluded from scoring.',fontsize=6.45,color=GRAY)
    save(fig,'15_uav',x,'Camera zoom and restoration scale define separate experimental factors.',
        'a–c, observed sensor pixels are tiled at their original scale and predictions are mapped back to that grid. d–f, the standard 512-pixel experiment generates ×4 observations. Points indicate means, with 95% Student t intervals over three seeds. Only the official labelled training partition is used here, held out from all learning and calibration. The 300 withheld references have no scores.',
        source='uav_zoom_seeds.csv')
def online():
    df=table('online_agreement')
    df=df[df.scope=='ALL'].copy()
    summary=table('online')
    y=summary[summary.scope=='ALL'].copy()
    y['batch']=y.experiment.str[-1].astype(int)
    assert len(df)==30 and len(y)==60
    key=['batch','budget','seed']
    for metric in ['iou','connected','false_link','utility']:
        q=y.pivot(index=key,columns='method',values=metric)
        df=df.join((q.online-q.cached).rename('delta_'+metric),on=key)
    costs=pd.read_csv(TABLE/'online_wall.csv')
    timings=costs.groupby(key)[['tiles','observed_sr_images','observed_calls','wall_ms']].sum()
    df=df.join(timings,on=key)
    assert df.tiles.eq(4502).all() and df.restored.eq(df.observed_sr_images).all()
    df['cost']=df.wall_ms/df.tiles
    df['pixel_ppm']=df.mean_pixel_disagreement*1e6
    df['mask_change']=100*(1.-df.identical_mask)
    df['movement']=100*(1.-df.same_allocation)
    fig=figure(137)
    gs=fig.add_gridspec(2,3,left=.085,right=.968,top=.803,bottom=.144,hspace=.65,wspace=.39)
    lead(fig,'Live inference versus replay','6 test sets   /   4,502 images per run')
    row_legend(fig,[mark(BLUE,'o','Live batch 4'),mark(TEAL,'s','Live batch 8')],.923)
    for j,(field,ttl,unit,factor) in enumerate([('movement','Allocation flips','Images (%)',1),('mask_change','Masks changed','Images (%)',1),
          ('pixel_ppm','Pixels changed','Parts per million',1),('delta_iou','IoU change','Percentage points',100),
          ('delta_connected','Connection change','Percentage points',100),('cost','Wall time','ms per image',1)]):
        ax=fig.add_subplot(gs[j//3,j%3]);title(ax,'abcdef'[j],ttl)
        ax.grid(axis='y')
        for k,(bs,col,sym) in enumerate([(4,BLUE,'o'),(8,TEAL,'s')]):
            sub=df[df.batch==bs]
            v=sub.pivot(index='seed',columns='budget',values=field).sort_index(axis=1)*factor
            assert v.shape==(3,5)
            mean=v.mean().to_numpy()
            spread=np.array([intervals(v[quota])[1] for quota in v])
            ax.errorbar(v.columns.to_numpy()+(2*k-1)*1.8,mean,yerr=spread,c=col,ls='-' if k==0 else '--',
                        marker=sym,ms=3.45,mew=.36,mec='white',capsize=1.9,lw=1.,elinewidth=.66)
        if j in [3,4]:ax.axhline(0,c=GRAY,lw=.58)
        ax.set_xlim(-6,106)
        ax.set_xticks([0,25,50,75,100])
        ax.set_ylabel(unit,fontsize=6.5,labelpad=2)
        if j>=3:ax.set_xlabel('Budget (%)')
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='y',labelsize=6.05)
    fig.text(.035,.028,'Points are offset horizontally for visibility. Changes use live output minus cached output at the same quota and seed.',fontsize=6.41,color=GRAY)
    save(fig,'17_online',df,'Conditional execution respects each assignment quota while finite-precision inference can change local plans.',
       'Inputs are grouped by test domain. a–c, deviation from offline replay. Any changed pixel counts toward mask disagreement. d,e, difference in the per-image metrics. f, observed wall time per observation for live conditional execution, including transfers and mask thresholding. Intervals use three training seeds. Negative interval endpoints for nonnegative rates are statistical limits.',
       source='online_agreement_seeds.csv, online_seeds.csv and online_wall.csv')
def risk():
    sections=[('risk_sweep',['crackpath','risk025','risk065','risk125'],['CrackPath','Penalty 0.25','Penalty 0.65','Penalty 1.25']),
             ('context',['tree_only','graph_with_risk','context_no_risk','context'],['Tree only','Risk graph','Blend','Blend and risk']),
             ('gap_filter',['geometry','filtered','guarded','link_independent','link_graph','geometry_after','filtered_after','guarded_after'],
                         ['Geometric links','Filtered links','Guarded links','Link scores','Link graph','CP + geometry','CP + filter','CP + guard'])]
    z=[];methods=[];labels=[]
    for exp,names,labs in sections:
        x=table(exp)
        a=x[(x.scope.isin(['ID','OOD']))&x.method.isin(names+['bicubic'])]
        d=contrasts(tidy(a),names)
        assert len(d)==len(names)*3*2
        z.append(d);methods+=names;labels+=labs
    data=pd.concat(z,ignore_index=True);mapping=dict(zip(methods,labels))
    data['label']=data.method.map(mapping)
    fig=figure(169)
    lead(fig,'Risk penalties and endpoint links','CrackPath (CP)   /   100% restoration when used')
    row_legend(fig,[mark(BLUE,'o','In-domain'),mark(RED,'s','External')],.925)
    gs=fig.add_gridspec(1,3,left=.196,right=.969,wspace=.23,bottom=.146,top=.833)
    for j,(metric,name) in enumerate([('iou','Mask overlap'),('connected','Path connection'),('false_link','False links')]):
        ax=fig.add_subplot(gs[0,j])
        yy=shortaxes(ax,labels,j,name,'abc'[j],'Δ vs bicubic (pp)')
        for h in [3,7,10,12]:ax.axhline(yy[h]-.5,c=LIGHT,lw=.82)
        band(ax,yy[0])
        for y,m in zip(yy,methods):
            d=data[data.method==m]
            for k,scope in enumerate(['ID','OOD']):
                val=d[d.scope==scope]['delta_'+metric]
                assert len(val)==3
                errbar(ax,100*val,y+.15-.30*k,[BLUE,RED][k],['o','s'][k],size=3.22)
    fig.text(.035,.066,'Rows 1–4 change the auxiliary penalty. Rows 5–8 use context models. The remaining rows test endpoint links.',fontsize=6.56,color=GRAY)
    fig.text(.035,.035,'Positive false-link changes indicate additional errors. The last three rows apply link rules after local mask editing.',fontsize=6.56,color=GRAY)
    save(fig,'18_risk',data,'Comparing risk control with direct geometric extensions exposes differences across domains.',
        'Paired mean change relative to bicubic. Bars are 95% Student t intervals across three starts. The frozen primary model is highlighted. Context and endpoint extensions are exploratory. Unmodified geometric, filtered and guarded links use the base mask alone. CP + variants apply these mechanisms after CrackPath.',
        source='risk_sweep_seeds.csv, context_seeds.csv and gap_filter_seeds.csv')
if __name__=='__main__':
    for name in sys.argv[1:] or ['matched','uav','online','risk']:globals()[name]()
