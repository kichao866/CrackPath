"""Rebuild Fig06 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

from trials import *
def draw(p):
 tab=p.df('methods');assert (tab.groupby('method').size()==3).all()
 methods='direct_lr bicubic real swinir learned_fusion union closing geometry independent pair crackpath'.split()
 a=tab.groupby('method').mean(numeric_only=True).loc[methods]
 colors=[{'bicubic':STEEL,'crackpath':TEAL,'union':GOLD,'geometry':PURPLE,'independent':SKY}.get(k,'#93A7B3') for k in methods]
 # Each outcome stays in the same column. Only the bottom two rows of panels are differences.
 metrics=['iou','connected','false_link']
 xvalues=[33.5,83.4,133.3];y=14;step=5.12;h=step*len(methods)
 p.head(1,3.25,'a','Predictions at full quota|全部图像均可复原时的结果','SegFormer-B0   ·   ×4')
 p.text(1.25,10,'Method|方法',9.1,NAVY,b=True)
 for j,k in enumerate(methods):
  emph=k in ('bicubic','crackpath','union')
  p.text(1.2,y+(j+.5)*step,name(k),8.65,colors[j] if emph else INK,b=emph,maxw=30.5)
  if k=='crackpath':p.box(.6,y+j*step,178.8,step,CEL,None,z=-1)
  if j in (3,7):p.rule(y+(j+1)*step)
 for i,(k,x) in enumerate(zip(metrics,xvalues)):
  lim,ticks=[(35,[0,10,20,30]),(30,[0,10,20,30]),(18,[0,5,10,15])][i]
  p.text(x,10,percent_measure(k)+' (%)',8.95,NAVY,b=True,maxw=25.8)
  p.right(x+45.2,10,'n = '+['4,502','4,436','3,393'][i],8.05,GRAY)
  panel=metricbars(p,x,y,45.2,h,a[k].values*100,lim,ticks,colors,highlight=[1,5,10],barh=.47,numwidth=12.4,fontsize=8.4)
  panel.patch.set_visible(False)
 p.rule(78.2)
 p.head(1,82.8,'b','CrackPath relative to bicubic by dataset|各数据集上 CrackPath 相对双三次插值的变化','95% scene bootstrap intervals|场景组重抽样 95% 区间')
 f=p.df('event_bootstrap');families=DS+['ID','OOD','ALL']
 ytop=92;rh=5.12
 p.text(1.2,88.55,'Dataset|数据集',8.85,NAVY,b=True)
 def delta_head(x,key,y):
  p.center(x+21.8,y,'Δ '+percent_measure(key)+t(' (pp)|（百分点）'),8.8,NAVY,True)
 for j,k in enumerate(families):
  if j in (3,6):p.rule(ytop+rh*j)
  if j==8:p.box(.6,ytop+rh*j,178.6,rh,CEL,None)
  p.text(1.3,ytop+(j+.5)*rh,name(k),8.55,colour(k) if j>=6 else INK,b=j>=6,maxw=28.5)
 palette=[STEEL]*3+[GOLD]*3+[STEEL,GOLD,TEAL]
 shapes=['^']*3+['s']*3+['^','s','D']
 options=[((-.68,.94),[-.5,0,.5]),((-.48,7.73),[0,2,4,6]),((-.42,5.57),[0,2,4])]
 for i,key in enumerate(metrics):
  x=xvalues[i]
  delta_head(x,key,88.55)
  triplets=[]
  for family in families:
   q=one(f,scope=family,metric=key)
   triplets.append(np.array([q.delta,q.lo95,q.hi95])*100)
  a=forest(p,(x,ytop,32.8,9*rh),triplets,*options[i],colors=palette,marks=shapes,txt=x+45.2,fs=8.3,ms=4.16,z=.87)
  a.patch.set_visible(False)
 p.rule(146.1)
 p.head(1,150.5,'c','Threshold selection and false positives|阈值选择与误报像素数','Paired 95% intervals   ·   Open circles show individual seeds|跨种子的配对 95% 区间，空心圆表示单个种子')
 p.text(1.2,156.75,'Threshold|阈值设定',8.85,NAVY,b=True)
 fp=p.df('paired_topology_fp');base=p.df('paired_graph')
 v=p.df('topology_fp_seeds');w=p.df('graph_seeds')
 experiments=['repair','source_calibrated','within_dataset_iso_fp']
 for j,txt in enumerate(['Fixed threshold|固定阈值','Validation threshold|验证集阈值','Test FP matched|按测试集匹配误报数']):
  p.text(1.2,164+7.15*j,txt,8.65,[STEEL,GOLD,TEAL][j],b=j==2,maxw=30.4)
 for i,key in enumerate(metrics):
  x=xvalues[i]
  delta_head(x,key,156.75)
  triplets=[];samples=[]
  for j,e in enumerate(experiments):
   rec=one(fp if j else base,experiment=e,metric=key)
   tri=100*np.array([rec.delta_A_minus_B,rec.delta_lo95,rec.delta_hi95])
   batch=select(v if j else w,experiment=e).pivot(index='seed',columns='method',values=key)
   d=(batch.crackpath-batch.bicubic).values*100
   np.testing.assert_allclose(three(d),tri,atol=1.e-6)
   triplets.append(tri);samples.append(d)
  lim,ticks=[((-1.3,.85),[-1,-.5,0,.5]),((-1.1,2.16),[-1,0,1,2]),((-.77,1.88),[-.5,0,.5,1,1.5])][i]
  forest(p,(x,160.425,32.8,21.45),triplets,lim,ticks,colors=[STEEL,GOLD,TEAL],marks=['^','s','o'],txt=x+45.2,fs=8.15,ms=4.2,decimal=3,seedcloud=samples)

if __name__=='__main__':run(__file__,190,draw,180)
