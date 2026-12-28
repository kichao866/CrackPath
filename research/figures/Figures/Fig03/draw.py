"""Rebuild Fig03 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

def draw(p):
 stats=p.df('states').sum(numeric_only=True)
 # Each pair of miniature paths shows the same two anchors before and after.
 def glyph(x,y,on,col):
  length=11.
  pts=[(x,y+.32),(x+2.2,y+.3),(x+4.2,y-.8),(x+6.2,y-.7),(x+8.3,y+.32),(x+length,y-.18)]
  for j in range(5):
   if not on and j==2:continue
   p.line(*pts[j],*pts[j+1],col,1.05,over=True)
  p.mark(*pts[0],col,'o',3.2,open=True,lw=.72)
  p.mark(*pts[-1],col,'o',3.2,open=True,lw=.72)
 for k,(prefix,x,title) in enumerate([('p',1,'Within one reference trace|同一参考裂缝上的路径'),('n',93,'Between reference traces|不同参考裂缝间的锚点对')]):
  p.head(x,3.4,'ab'[k],title,end=x+86)
  s=np.array([[int(stats[prefix+str(i)+str(j)]) for j in range(2)] for i in range(2)])
  p.center(x+6.7,10.1,'Initial|初始',8.55,GRAY)
  p.center(x+28.8,10.1,'Edited|修改后',8.55,GRAY)
  p.text(x+39,10.1,'Outcome|变化结果',8.55,GRAY)
  p.right(x+85.6,10.1,'n = '+f'{s.sum():,}',8.5,GRAY)
  p.rule(13,x,x+86)
  names=['Still broken|仍然断裂','Recovered|重新接通','New break|新增断裂','Still linked|持续连通'] if k==0 else ['Separate|持续分离','New false link|新增误连','Link removed|消除误连','Still linked|持续误连']
  for i,(a,b) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
   col=(TEAL if b!=k else RED) if a!=b else GRAY;yy=17.2+7.76*i
   glyph(x+1.5,yy,a,SLATE)
   p.arrow(x+15.3,yy,x+20.8,yy,SLATE,.62,head=1.35,over=True)
   glyph(x+23.3,yy,b,col)
   p.text(x+39,yy,names[2*a+b],8.94,col,b=a!=b,maxw=25.3)
   p.right(x+85.6,yy,f'{s[a,b]:,}',9.5,col,b=a!=b)
 p.line(90,1.2,90,43.5)

 p.rule(47.3)
 p.head(1,51.8,'c','Single and joint edits|同一对区域分别编辑和联合编辑的结果','Seed 3407|种子 3407')
 m=p.arr('pair_maps');info=p.df('pairs')
 for x,txt,col in [(1,'True positive|正确前景',INK),(35,'Missed|漏检',STEEL),(60,'False positive|误报',RED)]:
  p.key(x,58.6,txt,col,'block',fs=8.35)
 p.box(95,57.5,3.4,2.2,None,GOLD,.89);p.text(100.2,58.6,'Applied edit|已执行区域',8.35)
 p.key(131,58.6,'Sum|单项之和',SLATE,'o',fs=8.35,open=True)
 p.key(158,58.6,'Joint|联合',TEAL,'s',fs=8.35)
 xs=[34.5+24.8*j for j in range(4)]
 for x,txt in zip(xs,['Neither|均不执行',r'$i$',r'$j$',r'$i+j$']):
  p.center(x+11.8,65.1,txt,9,NAVY,True)
 p.center(156.8,65.1,'Gain × 1,000|效用增量 × 1,000',8.8,NAVY,True)
 names=['Both needed|两者缺一不可','Either suffices|两者皆可','Joint break|共同造成断裂','Joint false link|共同造成误连']
 for i,name in enumerate(names):
  rows=info.iloc[i*4:(i+1)*4]
  r=rows.iloc[0]
  assert np.isclose(r.I,r.gain_both-r.gain_a-r.gain_b,atol=1e-8)
  y=69.2+26.25*i
  if i:p.rule(y-1.26)
  p.text(1,y+5.1,name,9.25,NAVY,b=True,maxw=32)
  p.text(1,y+11.95,r.ds,8.3,GRAY,maxw=32)
  hue=TEAL if r.I>0 else RED
  p.text(1,y+18.8,'$10^3 I_{ij}$  =  '+val(r.I*1000,2),8.75,hue,b=True)
  for j,x in enumerate(xs):
   a=m[f'row{i+1}_col{j+1}']
   ax=p.mask(x,y,23.6,23.6,a,{1:INK,2:STEEL,3:RED},bg=LIGHT)
   for k in [1,2]:
    if k&j:
     iy,ix=np.where(a!=m[f'row{i+1}_col{j-k+1}'])
     assert len(ix)
     x0,x1=max(1,ix.min()-3),min(a.shape[1]-1,ix.max()+4)
     y0,y1=max(1,iy.min()-3),min(a.shape[0]-1,iy.max()+4)
     ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec=GOLD,lw=.88,zorder=6))
   connected=int(rows.iloc[j].route_connected)
   fcol=TEAL if connected!=r.negative else RED
   ax.annotate(str(connected),(.055,.945),xycoords='axes fraction',color=fcol,fontweight='bold',ha='left',va='top',fontsize=8.45,bbox=dict(boxstyle='square,pad=.03',facecolor='white',edgecolor='none'),zorder=9)
  q=frame(p.ax(140.7,y+1.2,37.1,21.3),(-28,28),(3.55,-.55),[-20,0,20],np.arange(4),grid='x',zero='x')
  q.spines[['left','bottom']].set_visible(False)
  q.set_yticklabels([r'$i$',r'$j$','Σ',r'$ij$'],fontsize=7.7)
  q.tick_params(axis='y',pad=1.5,length=0)
  q.tick_params(axis='x',length=0,labelsize=7.7,pad=2,labelbottom=i==3)
  for j,(v,c,shape) in enumerate([(r.gain_a,STEEL,'o'),(r.gain_b,STEEL,'o'),(r.gain_a+r.gain_b,SLATE,'o'),(r.gain_both,TEAL,'s')]):
   q.hlines(j,0,v*1000,color=c,lw=.86 if j!=3 else 1.12)
   dot(q,v*1000,j,c,shape,4.1,j==2)
 p.text(1,177.1,'0   Unlinked     1   Linked|0   未连接     1   已连接',8.4,GRAY)
 p.right(178.7,177.1,r'$I_{ij}=g(\{i,j\})-g(\{i\})-g(\{j\})$',8.45,GRAY)

if __name__=='__main__':run(__file__,181,draw,180)
