"""Rebuild Fig07 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

from trials import *
def draw(p):
 data=p.df('counts')
 totals=data.groupby('method')[['p01','p10','n01','n10','n_images']].sum()
 t1=totals.loc['crackpath'];a1=totals.loc['independent'];u1=totals.loc['union']
 assert (t1.p01-a1.p01,t1.p10-a1.p10,t1.n01-t1.n10-a1.n01+a1.n10)==(82,82,19)
 assert (u1.p01-t1.p01,t1.p10-u1.p10,u1.n01-u1.n10-t1.n01+t1.n10)==(4220,62,464)
 tab=p.df('methods')
 mean=tab.groupby('method').mean(numeric_only=True)
 methods=['union','geometry','closing','independent','crackpath']
 gains=mean.loc[methods]-mean.loc['bicubic']
 u=tab.pivot(index='seed',columns='method',values='utility')
 p.head(1,3.3,'a','Pixel errors relative to bicubic|相对双三次插值的像素误差',end=94)
 p.head(100,3.3,'b','Utility gain|效用增量','ΔU × 1,000')
 p.key(27.8,10.5,'Extra FP per image|每图新增误报像素',RED,'block',fs=8.3)
 p.key(62.1,10.5,'Fewer FN per image|每图减少漏检像素',TEAL,'block',fs=8.3)
 p.key(103,10.5,'Individual seeds|各个种子',SLATE,'o',open=True,ms=3.85,fs=8.4)
 p.key(147.5,10.5,'Mean|均值',TEAL,'D',fs=8.4)
 p.line(96.7,1.5,96.7,56.4)
 h=37.5;off=14.1
 ax=frame(p.ax(28,off,64,h),(0,525),(4.5,-.5),[0,100,200,300,400,500],[],grid='x')
 ux=frame(p.ax(101,off,59.7,h),(0,32.5),(4.5,-.5),[0,10,20,30],[],grid='x')
 for a in (ax,ux):
  a.spines['left'].set_visible(False)
  a.tick_params(axis='x',labelsize=8)
 for j,k in enumerate(methods):
  c=colour(k);yc=off+(j+.5)*h/5
  p.text(1.1,yc,name(k),8.8,c if k in ['union','crackpath'] else INK,b=k in ['union','crackpath'],maxw=25.5)
  for col,dy,v in [(RED,-.194,gains.loc[k,'fp']),(TEAL,.194,-gains.loc[k,'fn'])]:
   assert v>0
   ax.barh(j+dy,v,.277,color=col)
   label(ax,v,j+dy,num(v,0),align='left',dx=2,color=col,fs=7.8)
  vals=(u[k]-u.bicubic)*1000
  assert vals.max()<=32.5 and vals.min()>0
  ux.hlines(j,0,vals.mean(),lw=.82,color=c)
  dot(ux,vals.values,j+np.array([-.21,0,.21]),SLATE,'o',3.46,True)
  dot(ux,vals.mean(),j,c,'D',4.3)
  p.right(178.7,yc,val(vals.mean(),2),8.65,c,k=='crackpath')
 p.rule(59.8)
 p.head(1,64.4,'c','Changes in connectivity|连通状态变化','13,506 predictions|13,506 次预测的事件总数')
 what=['union','geometry','independent','crackpath']
 xs=[28.1,66.4,104.7,143]
 labels=['Recoveries|接通路径','Breaks|新增断裂','New false links|新增误连','Removals|消除误连']
 for j,k in enumerate(what):
  p.text(1.1,74.9+6.3*(j+.5),name(k),8.7,colour(k) if k in ('union','crackpath') else INK,b=k=='crackpath',maxw=24.8)
 for x,lab,key,lim,ticks in zip(xs,labels,['p01','p10','n01','n10'],[10000,160,2300,30],[[0,5000,10000],[0,75,150],[0,1000,2000],[0,15,30]]):
  p.center(x+15.5,71.3,lab,8.9,NAVY,True)
  ax=metricbars(p,x,74.9,35.6,25.2,totals.loc[what,key].values,lim,ticks,[colour(k) for k in what],dec=0,highlight=[3],numwidth=10.9,fontsize=8.15,barh=.46)
  ax.tick_params(labelsize=7.85)
 p.rule(108.3)
 p.head(1,112.9,'d','CrackPath minus each control at λ = 1|CrackPath 相对各对照的净收益差（λ = 1）',end=87.5)
 p.key(1.45,120,'Bicubic|双三次插值',STEEL,'^',True,fs=8.5)
 p.key(28.8,120,'Mask union|掩码并集',GOLD,'s',True,fs=8.5)
 p.key(57,120,'Independent|独立评分',SLATE,'D',True,fs=8.5)
 p.line(89.9,111,89.9,182.3)
 ax=frame(p.ax(13.4,126.5,71.9,42.4),(-.5,16.5),(-42,42),[0,4,8,12,16],[-40,-20,0,20,40],grid='both',zero='y')
 f=p.df('event_cost')
 for method,m,c in [('bicubic','^',STEEL),('union','s',GOLD),('independent','D',SLATE)]:
  u=select(f,B=method,break_cost=1).sort_values('false_cost')
  x=u.false_cost.values;y=u.net_per100.values
  q=totals.loc[method]
  calc=((t1.p01-t1.p10-q.p01+q.p10)-(t1.n01-t1.n10-q.n01+q.n10)*x)*100/t1.n_images
  np.testing.assert_allclose(calc,y,atol=1e-6)
  ax.fill_between(x,u.lo95.values,u.hi95.values,color=c,alpha=.14,edgecolor='none',zorder=2)
  ax.plot(x,y,color=c,lw=1.13,zorder=4,ls='--' if method=='independent' else '-')
  dot(ax,x[3:],y[3:],c,m,4.25)
  dot(ax,x[0],y[0],c,m,4.25)
 # Shaded range marks the interval in which both contrasts in panel d are positive.
 ax.axvspan(4282/464,3956/411,color=TEAL,alpha=.22,lw=0)
 lo=(int(u1.p01-t1.p01)+int(t1.p10-u1.p10))/464
 hi=(int(t1.p01)-int(t1.p10))/411
 assert np.isclose(lo,4282/464) and np.isclose(hi,3956/411)
 label(ax,9.44,33.4,f'{lo:.2f} < μ < {hi:.2f}',TEAL,8.4,True,bbox=dict(facecolor=WHITE,edgecolor='none',pad=.55))
 p.center(2.8,147.7,'Net difference per 100 predictions|每百次预测的净收益差',8.45,INK,rot=90)
 p.center(49.3,179.5,'False-link penalty μ|误连惩罚 μ',8.75)
 p.head(92,112.9,'e','Where new false links occurred|新增误连的分布',end=179)
 p.center(135.4,120,'Predictions with a correction and a new error|同时纠正和引入连接错误的情形',8.55,GRAY)
 rows=p.df('overall').set_index('method').loc[what]
 assert np.array_equal(rows.n01.to_numpy(),totals.loc[what,'n01'].to_numpy())
 # Proportion of new false links in mixed predictions, not proportion of images.
 ax=frame(p.ax(119.2,126.5,38.7,42.4),(0,80),(3.5,-.5),[0,20,40,60,80],[],grid='x')
 ax.spines['left'].set_visible(False)
 for j,k in enumerate(what):
  case=rows.loc[k]
  y=126.5+(j+.5)*10.6
  ratio=100*case.mixed_n01/case.n01
  c=colour(k)
  p.right(117.6,y,name(k),8.65,c if k=='crackpath' else INK,k=='crackpath',maxw=25.65)
  ax.barh(j,ratio,height=.43,facecolor=c,zorder=3)
  p.right(179.25,y,f'{int(case.mixed_n01):,}/{int(case.n01):,}',8.55,c if k=='crackpath' else GRAY,k=='crackpath')
 p.center(138.55,179.5,'New false links in mixed predictions (%)|混合结果中的新增误连占比（%）',8.7)
if __name__=='__main__':run(__file__,184,draw,180)
