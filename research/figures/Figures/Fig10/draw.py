"""Rebuild Fig10 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

from trials import *
def draw(p):
 z=p.arr();guide=p.df('routes');case=p.df('case').iloc[0];cut=p.df('cut').iloc[0]
 stats=p.df('replay');sp=p.df('settings')
 assert sp.plans.tolist()==[8192,8192] and np.all(sp.recovered==sp['false'])
 assert np.array_equal(guide.connected.values,[0,0,1,1,1,0])
 assert int(cut.region)==1 and int(cut.axis)==1 and int(cut.threshold)==269
 assert int(cut.region_size)==107 and int(cut.reverted)==63
 d=p.arr('changes')
 f=select(p.df('outcomes'),cohort='six');yes=select(f,pixel=1)
 assert len(f)==78 and len(yes)==56 and yes.pixel_changes.median()==4
 assert (len(stats),int((stats.free_n>0).sum()),int((stats.undo_n>0).sum()))==(161,83,81)
 assert (int(f.cut_ok.sum()),int(f.rooted.sum()))==(44,46)
 assert (stats.free_n==0).sum()==len(f)
 x0,y0=236,426;crop=np.s_[y0:y0+64,x0:x0+64]
 for a,b in [('base','base'),('post','selected'),('partial','split')]:
  assert np.array_equal(z[a][crop],d[b])
 assert not d['detached'].any()
 r=one(guide,mask='post',route=5);s=one(guide,mask='post',route=26)
 assert r.start==s.end
 pts=[(int(r.start),'P',NAVY,'o',7,4),(int(r.end),'Q',TEAL,'^',-10,0),(int(s.start),'S',RED,'s',-7,-5)]
 p.head(1,3.25,'a','One region controls two links|一个区域同时控制两对锚点','SZCrack 1287    ·    '+t('seed 3407|种子 3407'))
 y=14.4;step=30;w=27.85
 ax=p.img(1,y,w,w,'input.png')
 for col,lw in [(INK,1.65),(WHITE,.98)]:
  ax.add_patch(Rectangle((x0-.5,y0-.5),64,64,facecolor='none',edgecolor=col,lw=lw))
 p.center(1+w/2,10.1,'Input|输入图像',9.05,NAVY,True)
 p.center(1+w/2,46.7,'P–Q',8.95,NAVY,True)
 p.center(1+w/2,52.2,'P–S',8.95,NAVY,True)
 for j,(key,lab) in enumerate([('truth','Reference|标注'),('base','Initial|初始掩码'),('selected','Whole regions|整区选择'),('split','One cut|直线切分'),('pixel','Five reversals|逐像素撤回')],1):
  x=1+step*j
  p.center(x+w/2,10.1,lab,8.95,TEAL if j==5 else NAVY,True,maxw=28.95)
  a=z['truth'][crop] if j==1 else d[key]
  ax=p.mask(x,y,w,w,a,SLATE if j==1 else INK,bg=LIGHT)
  if j>=3:
   p.pixels(ax,(d['region']==1)&(a!=d['base']),GOLD,z=4)
   ax.add_patch(Rectangle((21,18),22,22,fc='none',ec=WHITE,lw=1.3,zorder=5))
   ax.add_patch(Rectangle((21,18),22,22,fc='none',ec=NAVY,lw=.6,ls=(0,(3.1,1.55)),zorder=6))
  for coord,txt,col,m,dx,dy in pts:
   b,h1=divmod(coord,512);xx=h1+.5-x0;yy=b+.5-y0
   ax.plot(xx,yy,marker=m,ms=5.15,mew=.94,mec='white',mfc=col,ls='none',zorder=7)
   if j==1:
    ax.annotate(txt,xy=(xx,yy),xytext=(dx,dy),textcoords='offset points',ha='center',va='center',weight='bold',color=col,fontsize=8.5,zorder=8,path_effects=[effects.withStroke(linewidth=2,foreground=WHITE)])
  for i,route in enumerate([5,26]):
   if j in (1,5):linked=i==0
   else:linked=bool(one(guide,mask={2:'base',3:'post',4:'cut'}[j],route=route).connected)
   c=TEAL if linked==(i==0) else RED
   p.center(x+w/2,46.7+5.5*i,'Linked|接通' if linked else 'Apart|分离',8.7,c,b=j==5)
 p.rule(56.5)
 p.head(1,61.3,'b','All subsets of 14 regions|14 个区域的所有组合',end=86.5)
 p.head(92,61.3,'c','Reverting part of region 1|只撤回区域 1 的部分像素')
 p.line(89.5,58.3,89.5,108.7)
 p.text(1.2,68,'Region 1|区域 1',8.55,GRAY)
 p.center(33.65,68,'Subsets|组合数',8.55,GRAY)
 p.text(50.8,68,'Links|连通状态',8.55,GRAY)
 for j,(ttl,c,desc) in enumerate([('Off|不选',STEEL,'Both apart|两对均分离'),('On|选中',GOLD,'Both linked|两对均接通')]):
  yy=75.6+j*9
  p.text(1.25,yy,ttl,9.3,c,b=True)
  p.box(22.5,yy-2.68,22.3,5.36,tint(c,.11),None)
  p.center(33.65,yy,f'{sp.plans.iloc[j]:,}',9.1,c,True)
  p.text(50.8,yy,desc,8.85,INK)
 p.rule(90.5,1,86.7)
 for j,(title,v,c) in enumerate([('Feasible subsets|满足要求的整区组合','0 / 16,384',RED),('Feasible cuts|满足要求的单次切分',f'{int(cut.feasible)} / {int(cut.cuts)}',TEAL)]):
  yy=96.7+j*7.25
  p.text(1.2,yy,title,8.8,NAVY,b=j==0,maxw=55.5)
  p.right(86,yy,v,9.35,c,True)
 p.key(92.2,68,'Initial|初始前景',INK,'block',fs=8.35)
 p.key(117.8,68,'Added|新增',GOLD,'block',fs=8.35)
 p.key(146,68,'Reverted|撤回',RED,'s',fs=8.35,open=True,ms=4.6)
 roi=np.s_[18:40,21:43]
 for j,(key,lab) in enumerate([('selected','Whole edit|整区选择'),('split','63 reverted|撤回 63 像素'),('pixel','5 reverted|撤回 5 像素')]):
  x=92.7+30*j;w=25.75
  a=d[key];ax=p.mask(x,72.4,w,w,a[roi],INK,bg=LIGHT)
  p.pixels(ax,((d['region']==1)&(a!=d['base']))[roi],GOLD,z=4)
  changed=(a!=d['selected'])[roi]
  assert changed.sum()==[0,63,5][j] and not np.any((a!=d['selected'])&(d['region']!=1))
  ry,rx=np.where(changed)
  for yy,xx in zip(ry,rx):ax.add_patch(Rectangle((xx,yy),1,1,fc='#FFF9F6',ec=RED,lw=.42,zorder=5))
  if j==1:
   ax.plot([13,13],[.1,21.9],color=NAVY,ls=(0,(2.2,1.65)),lw=.76,zorder=7)
  p.center(x+w/2,103.1,lab,8.8,TEAL if j==2 else NAVY,True,maxw=28.5)
 p.rule(110)
 p.head(1,115.05,'d','Reversals in 78 unresolved cases|整区无解的 78 次预测',end=87.6)
 p.head(93,115.05,'e','Minimum pixels reverted|最少撤回像素数')
 p.line(89.5,112,89.5,182.3)
 p.text(1.25,122.4,'Whole regions suffice in 83 of 161 mixed predictions|161 次混合结果中，整区重选可解 83 次',8.65,GRAY,maxw=85)
 p.text(93.2,122.4,'56 feasible cases|56 次可解预测',8.7,GRAY)
 p.right(178.5,122.4,'Median 4   ·   IQR 2–6|中位数 4，Q1–Q3 为 2–6',8.55,TEAL,True)
 colors=[TEAL,GOLD,'#BCCCD6']
 for i,(g,txt) in enumerate([(f,'All|全部'),(select(f,cut_ok=1),'Cut worked|切分可解'),(select(f,cut_ok=0),'Cut failed|切分无解')]):
  cnt=[g.rooted.sum(),g.pixel.sum()-g.rooted.sum(),len(g)-g.pixel.sum()]
  y=131.75+i*10.15
  p.text(1.3,y,txt,8.7,NAVY,b=i==0,maxw=18.8)
  x=21.3
  for j,total in enumerate(cnt):
   if not total:continue
   w=58.3*total/len(g)
   p.box(x,y-3.04,w,6.08,colors[j],WHITE,.48)
   p.center(x+w/2,y,str(int(total)),8.85,WHITE if j<2 else NAVY,True)
   x+=w
  p.right(86.7,y,str(len(g)),8.7,GRAY,True)
 for i,l in enumerate(['Contact with initial foreground possible|各分量都能接触初始前景','A detached component required|必须有分量脱离初始前景','Infeasible within changed pixels|仅撤回改动像素仍无解']):
  p.key(1.45,162.5+i*7.2,l,colors[i],'block',fs=8.58)
 ax=frame(p.ax(101,132,76.45,35.9),(.4,16.65),(0,13.8),[1,2,4,6,8,10,12,14,16],[0,3,6,9,12],grid='y',small=True)
 p.text(93.15,128.5,'Predictions|预测数',8.25,GRAY)
 for x in range(1,17):
  g=select(yes,pixel_changes=x)
  if len(g)==0:continue
  a=g.rooted.sum()
  ax.bar(x,a,.71,color=TEAL)
  if len(g)>a:ax.bar(x,len(g)-a,.71,bottom=a,color=GOLD)
  label(ax,x,len(g),str(len(g)),NAVY,8.2,True,dy=5.35)
 p.center(139,178.1,'Pixels reverted from the selected mask|相对已选掩码撤回的像素数',8.7)
if __name__=='__main__':run(__file__,184,draw,180)
