"""Names, units and common aligned comparisons in the CrackPath figure suite."""
from plate import *
DS=['DeepCrack','CRACK500','S2DS','SZCrack','SegCODEBRIM','UAV-CrackX']
SEEDS=[42,3407,2026]
NAMES=dict(direct_lr='Direct LR|直接低分辨率',bicubic='Bicubic|双三次插值',real='Real-ESRGAN',swinir='SwinIR-S',learned_fusion='Learned fusion|学习式融合',union='Mask union|掩码并集',closing='Closing|形态学闭运算',geometry='Geometric|几何接续',independent='Independent|独立评分',pair='Pairwise|双区域交互',crackpath='CrackPath',no_state='No state targets|无状态监督',no_I='No pair targets|无交互监督',matched='Self-messages|等参数自消息',no_graph='No messages|无图消息',plain='Plain scorer|普通评分',separate='Separate heads|独立预测头',unet='U-Net',unetpp='U-Net++',fpn='FPN',deeplab='DeepLabV3+',segformer='SegFormer-B0',facs='FACS-Net',geo='CrackGeoFM',cldice='B0 + clDice',scnp='B0 + SCNP',upper_hr='B0, native input|B0 原分辨率',finetune='B0, SR-tuned|B0 恢复域微调',random='Random|随机',local_entropy='Local entropy|局部熵',global_entropy='Global entropy|全局熵',low_confidence='Low confidence|低置信度',direct_gain='Gain regression|收益回归',budget='CrackPath',ID='In-domain|域内汇总',OOD='External|外部汇总',ALL='All six|六库汇总')
def name(k):return t(NAMES.get(k,k))
def colour(k):
 return {'bicubic':STEEL,'segformer':STEEL,'real':SLATE,'crackpath':TEAL,'budget':TEAL,'union':GOLD,'geometry':PURPLE,'independent':SKY,'closing':AQUA,'pair':SLATE,'direct_gain':GOLD,'ALL':TEAL,'ID':STEEL,'OOD':GOLD}.get(k,'#8197A6')
def symbol(k):return {'crackpath':'o','bicubic':'^','union':'s','independent':'D','geometry':'v','ID':'^','OOD':'s','ALL':'D'}.get(k,'o')
def three(v):
 a=np.asarray(v,float);assert len(a)==3 and np.isfinite(a).all()
 m=a.mean();h=4.302652729696142*a.std(ddof=1)/np.sqrt(3)
 return m,m-h,m+h
def percent_measure(metric):return {'iou':'IoU','dice':'Dice','cldice':'clDice','connected':t('Connectivity|接通率'),'false_link':t('False links|误连率'),'new_break':t('New breaks|新增断裂率'),'apls':'APLS','boundary_f1':t('Boundary F1|边界 F1'),'precision':t('Precision|精确率'),'recall':t('Recall|召回率')}.get(metric,metric)
def color_ramp(mid=.5):
 return LinearSegmentedColormap.from_list('change',[(0,'#B94F48'),(mid,'#F8FAFB'),(1,TEAL)])
def forest(p,rect,items,extent,ticks,labels=None,colors=None,marks=None,fs=8.5,ms=4.5,zero=True,txt=None,seedcloud=None,decimal=2,z=.8,openmarks=None):
 """Items are ordered triples (estimate,lower,upper). Lines are not truncated."""
 x,y,w,h=rect;n=len(items)
 ax=frame(p.ax(*rect),extent,(n-.5,-.5),ticks,[],grid='x',zero='x' if zero else '')
 ax.spines['left'].set_visible(False);ax.tick_params(axis='x',labelsize=8.1)
 if zero:assert extent[0]<=0<=extent[1]
 for j,(v,l,u) in enumerate(items):
  assert extent[0]-.00001<=l<=v<=u<=extent[1]+.00001,(j,v,l,u,extent)
  c=colors[j] if colors else TEAL
  m=marks[j] if marks else 'o'
  if labels:p.right(x-2,y+(j+.5)*h/n,labels[j],fs,INK)
  if seedcloud is not None:
   ax.scatter(seedcloud[j],j+np.linspace(-.19,.19,3),s=9,lw=.6,edgecolors=c,facecolors=WHITE,zorder=2)
  whisker(ax,v,j,l,u,c,m,ms,empty=openmarks[j] if openmarks else False,lw=z)
  if txt is not None:p.right(txt,y+(j+.5)*h/n,val(v,decimal),fs,c)
 return ax
def metricbars(p,x,y,w,h,items,lim,ticks,colors,dec=2,highlight=None,numwidth=12,fontsize=8.5,barh=.5):
 n=len(items)
 ax=frame(p.ax(x,y,w-numwidth,h),(0,lim),(n-.5,-.5),ticks,[],grid='x')
 ax.spines['left'].set_visible(False);ax.tick_params(axis='x',labelsize=7.95)
 assert max(items)<=lim and min(items)>=0
 ax.barh(np.arange(n),items,height=barh,color=colors,zorder=3)
 for j,q in enumerate(items):
  b=(j in highlight) if highlight is not None else False
  p.right(x+w,y+h*(j+.5)/n,num(q,dec,sep=dec==0),fontsize,colors[j] if b else INK,b)
 return ax
def cat_grid(ax,rows,cols,data,lim,*,digits=2,fs=8.4,text=None,drawzero=False):
 data=np.asarray(data)
 assert data.shape==(len(rows),len(cols))
 ax.set_xlim(0,len(cols));ax.set_ylim(len(rows),0);ax.axis('off')
 cfun=color_ramp()
 for ij,q in np.ndenumerate(data):
  i,j=ij;v=float(q)/lim
  c=cfun(np.clip(.5+.5*v,0,1))
  ax.add_patch(Rectangle((j,i),1,1,fc=c,ec=WHITE,lw=.8))
  s=(val(q,digits) if not drawzero else num(q,digits)) if text is None else text[i][j]
  ax.text(j+.5,i+.5,s,color=WHITE if abs(v)>.71 else INK,ha='center',va='center',fontsize=fs)
