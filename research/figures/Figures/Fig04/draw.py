"""Rebuild Fig04 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

from trials import *
def components(mask):
 # Eight-neighbour components on the unmodified grid, stored as sets of (column,row).
 yy,xx=np.nonzero(mask);pending=set(zip(xx,yy));found=[]
 while pending:
  root=pending.pop();stack=[root];group={root}
  while stack:
   x,y=stack.pop()
   for i in (-1,0,1):
    for j in (-1,0,1):
     v=(x+i,y+j)
     if v in pending:
      group.add(v);pending.remove(v);stack.append(v)
  found.append(group)
 return found

def same_component(mask,pair):
 groups=components(mask);fg=set().union(*groups)
 if not fg:return False
 endpoints=[]
 for x,y in pair:
  d=lambda q:(q[0]-x)**2+(q[1]-y)**2
  pick=min(fg,key=lambda q:(d(q),q[1],q[0]))
  if d(pick)>16:return False
  endpoints.append(pick)
 return any(set(endpoints)<=c for c in groups)

def bridge(a,h,xy):
 # Locate a unique added component whose rollback separates the two anchors.
 assert not same_component(a,xy) and same_component(h,xy)
 hits=[]
 for c in components(h>a):
  b=h.copy();xx,yy=zip(*c);b[yy,xx]=0
  if not same_component(b,xy):hits.append(c)
 assert len(hits)==1
 return hits[0]

def draw(p):
 data=p.df('inspection_seeds')
 cases=p.obj('missed')['cases'];z=p.arr('missed')['masks']
 f=select(data,method='crackpath')
 assert len(cases)==len(z)==f.false_margin_miss.sum()==2
 assert (f.break_total.sum(),f.false_total.sum())==(145,424)
 assert not f.false_selected_miss.sum()+f.break_selected_miss.sum()
 p.head(1,3.45,'a','Anchor pairs missed by a four-pixel margin|两例锚点均落在外扩范围外的误连',end=134)
 p.right(178.7,3.45,'SZCrack   ·   128 × 128 px',8.55,GRAY)
 shared='#D2DFEF';added='#8ED8CC';gold='#EBAB32'
 for i,lab in enumerate(['Reference|参考标注','Initial|修改前','Edited|修改后','Review blocks|复核分块']):
  p.center(32.45+i*30.73,10.2,lab,9.02,NAVY,True)
 p.center(8.6,10.2,'Image|图像号',8.25,NAVY,True)
 for j,((x,y),q,(a,h,r)) in enumerate(zip([(384,64),(64,320)],cases,z)):
  y0=14+j*32
  p.center(8.6,y0+8.8,q['id'].split('_')[-1],9.2,NAVY,True)
  p.center(8.6,y0+15.1,'Seed|种子',8.1,GRAY)
  p.center(8.6,y0+20.3,str(q['seed']),8.45,GRAY)
  patch=bridge(a,h,q['xy']);assert len(patch)==(44,40)[j]
  cx,cy=zip(*patch);mx=(max(cx)+min(cx)+1)/2-x;my=(max(cy)+min(cy)+1)/2-y
  assert np.all(h>=a) and set(q['endpoints']).isdisjoint(q['padded'])
  assert set(q['endpoints'])&set(q['minimum'])
  for k,b in enumerate([r,a,h,h]):
   x0=18+30.73*k
   ax=p.chip(x0,y0,28.9,28.9,(128,128))
   if k==3:
    for u in range(2):
     for v in range(2):
      block=(y//64+v)*8+x//64+u
      col=shared if block in q['padded'] else added if block in q['minimum'] else LIGHT
      ax.add_patch(Rectangle((u*64,v*64),64,64,fc=col,ec=LINE,lw=.5,zorder=1))
   p.pixels(ax,b[y:y+128,x:x+128],INK)
   if k>1:p.pixels(ax,(h>a)[y:y+128,x:x+128],RED,z=4)
   if k==2:
    for ec,lw in ((WHITE,1.65),(NAVY,.72)):
     ax.add_patch(Circle((mx,my),15.8,fill=False,ec=ec,lw=lw,ls='-' if ec==WHITE else (0,(2.6,1.75)),zorder=5))
   for xx,yy in q['xy']:ax.add_patch(Circle((xx-x+.5,yy-y+.5),3.47,fc=gold,ec=INK,lw=.44,zorder=5))
 p.line(141.6,8,141.6,75)
 p.mark(146,11,gold,edge=INK,lw=.45,ms=5.2)
 p.text(149.3,11,'Anchor pair|锚点对',8.6)
 for j,(nm,col) in enumerate([('Foreground|原前景',INK),('Added pixels|新增像素',RED),('Both rules|两种方法均选中',shared),('Cover only|仅覆盖法选中',added)]):
  p.key(144.6,17.2+6.2*j,nm,col,'block',fs=8.55)
 p.top.add_patch(Circle((146,42),1.23,fill=False,ec=NAVY,lw=.66,ls=(0,(2.3,1.45))))
 p.text(149.3,42,'Bridge|桥接区域',8.55)
 p.rule(47.2,144.4,178.7)
 p.center(161.3,52.6,'Anchor blocks|锚点所在块',9.2,NAVY,True)
 for k,q in enumerate(cases):
  p.text(144.8,59.8+8*k,q['id'].split('_')[-1],8.5,GRAY)
  p.right(178.1,59.8+8*k,'  /  '.join(map(str,q['endpoints'])),9.2,TEAL,True)
 # The bottom row preserves the actual block layout, including the two diagonal edges.
 p.rule(77.45)
 p.head(1,82.1,'b','Choosing blocks for image 704|图像 704 的复核块选择过程',end=120)
 p.right(178.8,82.1,'8 × 8 grid   ·   64 × 64 px per block|8 × 8 网格，每块 64 × 64 像素',8.6,GRAY)
 q=cases[1];g=p.obj('relations')
 assert g['id']==q['id'] and g['seed']==q['seed']
 loops={i for i,j in g['edges'] if i==j}
 forced=set(q['forced']);end=set(q['endpoints'])
 edges=[(i,j) for i,j in g['edges'] if i!=j]
 remain=[(i,j) for i,j in edges if not {i,j}&forced]
 assert loops==forced==set(q['padded']) and remain==[(41,50)] and set(q['minimum'])-forced=={41}
 points=sorted(set(sum(g['edges'],[])))
 X=[21.6,67.6,112.2,157.1]
 for i,(xp,title) in enumerate(zip(X,['Block positions|分块位置','Changed links|连通关系变化','Uncovered pair|尚未覆盖的点对','Review map|复核图'])):
  p.center(xp,90,title,9.25,NAVY,True)
  if i==0 or i==3:
   cell=4.79;x=xp-cell*4;y=115-cell*4
   for v in range(64):
    u=v%8;r=v//8
    inside=v in points
    col=(BLUEPALE if inside else WHITE)if i==0 else (shared if v in forced else added if v in q['minimum'] else WHITE)
    p.box(x+cell*u,y+cell*r,cell,cell,col,LINE if inside else GRID,.43)
    if inside:
     p.center(x+cell*(u+.5),y+cell*(r+.5),str(v),8.14,NAVY if v in q['minimum'] or i==0 else GRAY,v in q['minimum'] or i==0)
    if i==0 and v in end:
     p.box(x+cell*u+.15,y+cell*r+.15,cell-.3,cell-.3,None,GOLD,.98,z=6)
  else:
   xy={v:(xp+(v%8-1.5)*16,114+(v//8-5)*14.4) for v in points}
   for a,b in edges:
    if i==2 and (a,b) not in remain:continue
    c=TEAL if (a,b)in remain else SLATE
    p.line(*xy[a],*xy[b],c,1.48 if c==TEAL else .84,z=2)
   for v in points:
    x,y=xy[v];muted=i==2 and v in forced
    if not muted and v in loops:
     p.top.add_patch(Circle((x+(-3.8 if v%8==1 else 3.8),y-2.3),2.6,fc='none',ec=SLATE,lw=.91,zorder=4))
    ec=GRID if muted else GOLD if v in end else STEEL
    p.top.add_patch(Circle((x,y),3.82,ec=ec,lw=.92,fc=LIGHT if muted else shared if v in forced else GOLDPALE,zorder=6))
    p.center(x,y,str(v),9,LINE if muted else NAVY,True)
  if i<3:p.arrow(xp+20,115,X[i+1]-19.6,115,SLATE,.8,head=1.5)
 for x,s in zip(X,['Anchors in 41 and 50|锚点位于 41、50','Loops force 33, 42, 49|自环确定 33、42、49','Choose 41 or 50|选择 41 或 50','Add block 41|补入 41 号块']):
  p.center(x,140.15,s,8.75,TEAL if x==X[-1] else GRAY,x==X[-1],maxw=43)
if __name__=='__main__':run(__file__,144,draw,180)
