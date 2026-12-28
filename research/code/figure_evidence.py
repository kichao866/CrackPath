from visual_style import *
def counterfactuals():
    summary=read_json('results/audit/supervision.json')
    rows=[]
    for ss in summary:
        s=ss['seed'];t=ss['split']
        with np.load(Path('runs/graph_data')/str(s)/(t+'.npz')) as q:
            real=float(q['labels'][:,0].mean())
            positive=np.array(ss['states'][0]);negative=np.array(ss['states'][1])
            rows.append(dict(seed=s,split=t,images=ss['images'],masks=ss['evaluated_masks'],pairs=ss['edges'],
                positive_I=ss['positive_I'],negative_I=ss['negative_I'],near_zero_I=ss['near_zero_I'],
                restored=real,oracle=ss['within_candidates_oracle_gain'],
                **{f'p{x:02b}':k for x,k in enumerate(positive)},**{f'n{x:02b}':k for x,k in enumerate(negative)}))
    frame=pd.DataFrame(rows)
    fig=figure(140);grid=fig.add_gridspec(2,2,height_ratios=[1.28,1],left=.165,right=.966,bottom=.147,top=.94,wspace=.45,hspace=.68)
    a=fig.add_subplot(grid[0,:]);b=fig.add_subplot(grid[1,0]);c=fig.add_subplot(grid[1,1])
    title(a,'a','Connectivity before and after full restoration')
    colors=['#D7DFE4',TEAL,'#D78845','#405778']
    groups=['train','val','dev'];names=['Training','Validation','CFD']
    y=np.array([5.45,4.45,3.45,2.,1.,0])
    labels=[];k=0
    for key,group in [('p','Path'),('n','Non-link')]:
        for i,t in enumerate(groups):
            v=frame[frame.split==t][[key+f'{j:02b}' for j in range(4)]].to_numpy()
            freq=(100*v/v.sum(1,keepdims=True)).mean(0)
            assert len(set(v.sum(1)))==1
            labels.append(f'{names[i]}  ·  {group}')
            left=0
            for j,val in enumerate(freq):
                a.barh(y[k],val,left=left,color=colors[j],height=.71)
                if val>3.8:a.text(left+.5*val,y[k],f'{val:.1f}',ha='center',va='center',fontsize=6.4,color='white' if j in [1,3] else INK)
                left+=val
            a.text(101.3,y[k],format(v[0].sum(),','),ha='left',va='center',fontsize=6.25,color=GRAY)
            k+=1
    a.text(101.3,6.12,'Routes',ha='left',va='center',fontsize=6.2,color=GRAY)
    a.set(yticks=y,yticklabels=labels,xlim=(0,110.),ylim=(-.65,6.24),xticks=[0,20,40,60,80,100],xlabel='Share of sampled routes (%)')
    a.tick_params(axis='y',length=0)
    a.spines[['left']].set_visible(False)
    handles=[Patch(color=col,label=name) for col,name in zip(colors,['0 → 0   unchanged','0 → 1   connected','1 → 0   disconnected','1 → 1   unchanged'])]
    a.legend(handles=handles,loc='upper center',bbox_to_anchor=(.46,-.285),ncols=4,columnspacing=1.4)
    title(b,'b','Utility change from the base mask')
    title(c,'c','Non-additive region effects')
    for i,t in enumerate(groups):
        x=frame[frame.split==t]
        for j,field in enumerate(['restored','oracle']):
            u=x[field].to_numpy()*100
            yy=2-i+.15-j*.30
            col=RED if j==0 else TEAL
            b.plot([0,u.mean()],[yy,yy],color=col,lw=1.55)
            b.scatter(u,yy+np.array([-.045,0,.045]),s=8,color=col,edgecolor='white',linewidth=.25,marker='o' if j==0 else 's',zorder=3)
        start=0
        for key,col in zip(['positive_I','negative_I','near_zero_I'],[TEAL,'#D78845','#D7DFE4']):
            count=(100*x[key]/x.pairs).mean()
            c.barh(2-i,count,left=start,height=.56,color=col)
            if count>12:c.text(start+count*.5,2-i,f'{count:.1f}',va='center',ha='center',color='white' if col==TEAL else INK,fontsize=6.1)
            start+=count
    b.axvline(0,color=GRAY,lw=.55)
    left=min(-12.,3*np.floor((frame.restored.min()*100-.5)/3.))
    b.set(xlim=(left,3.5),xticks=np.arange(left,3.1,3.),xlabel='ΔU × 100')
    c.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Share of adjacent pairs (%)')
    for ax in [b,c]:
        ax.set(yticks=[2,1,0],yticklabels=names,ylim=(-.5,2.6))
        ax.grid(axis='x');ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    b.legend(handles=[Line2D([],[],marker='o',c=RED,label='Full SR'),Line2D([],[],marker='s',c=TEAL,label='Oracle bound')],loc='upper center',bbox_to_anchor=(.5,-.31),ncols=2,handlelength=1.2,columnspacing=1.2)
    c.legend(handles=[Patch(color=q,label=r) for q,r in zip([TEAL,'#D78845','#D7DFE4'],['Positive','Negative','Near zero'])],loc='upper center',bbox_to_anchor=(.5,-.31),ncols=3,handlelength=1.,columnspacing=1.)
    save(fig,'01_counterfactuals',frame,'Full restoration both joins and breaks paths, and the observed region returns are not generally additive.',
         'Three seeds. Transition rates are averaged across seeds. The right column counts routes per seed. A non-link connects distinct ground-truth components. Points show each seed. Oracle uses the best of the enumerated actions with annotations and is unavailable at inference. Near zero means |I| at most 1e-5.',
         source='runs/graph_data/{seed}/{split}.npz and results/audit/supervision.json')
if __name__=='__main__':counterfactuals()
