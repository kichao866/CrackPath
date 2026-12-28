"""Rebuild Fig09 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

from trials import *
def draw(p):
 f=p.df('frontier_seeds')
 v=f.pivot(index='method',columns='seed',values='iou')[SEEDS]
 gain=(v-v.loc['bicubic'])*100
 events=f.groupby('method')[['repairs','broken','added','removed','subset_total']].sum()
 assert events.loc['unrestricted','subset_total']==184760796 and events.loc['route','repairs']==4822
 p.head(1,3.3,'a','Maximum IoU gain using the reference|利用标注可得的最大 IoU 增益','184,760,796 '+t('candidate sets|个候选组合'))
 p.text(1.1,11.3,'Protected quantities|保护对象',8.9,NAVY,b=True)
 p.key(49,11.3,'Mean IoU gain (pp)|平均 IoU 增益（百分点）',STEEL,'block')
 p.key(96.5,11.3,'Seed|单个种子',INK,'o',open=True,ms=3.5)
 p.right(148,11.3,'Gain|增益',8.65,GRAY);p.right(178.7,11.3,'Retained|保留比例',8.65,GRAY)
 first=['unrestricted','net','route','pixel','joint']
 names=['None|无约束','Pair counts|锚点对数量','Individual pairs|各点对状态','TP and FP counts|真阳性与误报像素数','Pairs and pixel counts|各点对及像素数']
 keys=['joint','sequence','all_orders','singleton','veto']
 other=['All feasible sets|联合可行解','Some valid order|存在可行顺序','Any order|任意顺序均可行','Each edit alone|单项均满足约束','All or none|整体接受或拒绝']
 for i,(methods,labels,denom,y) in enumerate([(first,names,'unrestricted',15.2),(keys,other,'joint',73.2)]):
  ax=frame(p.ax(42,y,87,36.8),(0,2.5),(4.5,-.5),[0,.5,1,1.5,2,2.5],[],grid='x')
  ax.spines['left'].set_visible(False)
  for j,(k,lab) in enumerate(zip(methods,labels)):
   g=gain.loc[k].values
   fraction=(g/gain.loc[denom].values).mean()*100
   col={'joint':TEAL,'route':GOLD,'veto':RED,'net':'#668AA5'}.get(k,STEEL)
   bold=k in ['route','joint','veto']
   yc=y+(j+.5)*36.8/5
   p.text(1.2,yc,lab,8.85,col if bold else INK,b=bold,maxw=39)
   ax.barh(j,g.mean(),.425,color=col)
   dot(ax,g,j+np.array([-.16,.0,.16]),NAVY,'o',3.35,True)
   p.right(148,yc,val(g.mean(),3),8.75,col if bold else INK,bold)
   p.right(178.6,yc,pct(fraction,2),8.75,col if bold else INK,bold)
 p.rule(60.2)
 p.head(1,65.3,'b','Order of edits|执行顺序约束','Relative to the joint optimum|相对联合约束下的最优解')
 p.rule(118.7)
 p.head(1,123.2,'c','Protecting counts or individual pairs|保护总数与逐对保护的差别','Three-seed totals|三种子事件总数')
 # Shared row labels let the reader follow the same two policies across events.
 p.text(1.2,130.3,'Protection|保护方式',8.85,NAVY,b=True)
 cs=['#668AA5',GOLD]
 for k,lab in enumerate(['Counts|锚点对数量','Individual pairs|各点对状态']):
  p.text(1.2,137.3+8.65*k,lab,8.95,cs[k],b=bool(k),maxw=36.5)
 for j,(x,key,desc,lim,ticks) in enumerate([(42,'repairs','Recoveries|接通路径',5200,[0,2500,5000]),(92,'broken','New breaks|新增断裂',110,[0,50,100]),(137.5,'added','New false links|新增误连',18,[0,8,16])]):
  w=[44,40,41][j]
  p.center(x+w/2,130.3,desc,8.95,NAVY,True)
  values=events.loc[['net','route'],key].to_numpy()
  a=metricbars(p,x,132.975,w,17.3,values,lim,ticks,cs,dec=0,highlight=[0,1],numwidth=11.85,fontsize=8.6,barh=.4)
  if values[1]==0:dot(a,0,1,GOLD,'o',3.55,True)
if __name__=='__main__':run(__file__,158,draw,180)
