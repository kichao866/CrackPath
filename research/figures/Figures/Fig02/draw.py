"""One observation, two predictions and one replayable set of changed pixels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *
def draw(p):
 a=p.arr()
 y=a['bicubic'];r=a['real'];res=a['crackpath'];reg=a['regions']
 edge=a['pair'];sel=a['selected'];xy=a['xy']+.5;sgn=a['node_sign'];idx=np.flatnonzero(sel)+1
 assert list(idx)==[4,8,14] and np.array_equal(y^res,np.isin(reg,idx))
 assert (len(edge),int((y^res).sum()))==(27,114)
 assert all(sgn[sel]>0) and set(tuple(sorted(x+1))for x in edge if sel[x].all())=={(4,8)}
 tab=p.df('sample')
 def jm(key):return 'IoU  '+pct(one(tab,method=key).iou*100,2)
 crop=np.s_[178:468,:232]
 fgd='#A2B5C2'
 # The paired paths share the same model and the same grid.
 p.head(1,3.4,'a','Two segmentations of one observation|同一观测的两次分割','SZCrack 1025   ·   '+t('seed 3407|种子 3407'))
 p.img(1.2,13,29.8,29.8,'input.png')
 p.center(16.1,9.3,'Input view|输入视图',8.85,NAVY,True)
 p.center(16.1,46.8,'128 × 128 px',8.35,GRAY)
 p.center(16.1,52,'×4|放大 4 倍',8.45,GRAY)
 p.wire([(31.6,27.9),(36.8,27.9),(36.8,17.6),(65.3,17.6)],c=STEEL,lw=.88)
 p.wire([(36.8,27.9),(36.8,39.3),(65.3,39.3)],c=SLATE,lw=.88,ls=(0,(3,1.6)))
 p.mark(36.8,27.9,NAVY,ms=3.2)
 p.center(51,13.7,'Bicubic|双三次插值',8.85,STEEL,True,maxw=27)
 p.center(51,35.25,'Real-ESRGAN',8.85,NAVY,True,maxw=27)
 p.center(51,44.2,'Selected images|选中的图像',8.3,GRAY)
 # Encoder stages are a schematic. Their size orders the spatial scales.
 p.center(82.9,9.1,'Shared SegFormer-B0|共用 SegFormer-B0',8.65,NAVY,True,maxw=37.8)
 for j,yy in enumerate([17.6,39.3]):
  for k in range(4):
   h=[10.6,8.1,5.9,4.35][k];x=67.5+5.15*k;w=3.32
   for off in [1.,.5,0]:
    p.box(x+off,yy-h/2-off,w,h,tint(STEEL,.15+.13*k),STEEL,.45)
  p.arrow(88.5,yy,92,yy,SLATE,lw=.62,head=1.5)
  p.box(93,yy-4.95,4.25,9.9,'#DDEAEF',STEEL,.6)
  for k in range(3):p.line(93.65,yy-2.85+2.78*k,96.6,yy-2.85+2.78*k,STEEL,.42)
  p.arrow(98.3,yy,104.15,yy,STEEL)
  yy0=yy-8.75
  p.mask(105,yy0,17.5,17.5,y if j==0 else r,INK,LIGHT)
  p.text(125,yy-2.7,t('Initial ', '初始掩码 ')+r'$A$' if j==0 else t('Restored ','复原掩码 ')+r'$R$',9.2,NAVY,b=True)
  p.text(125,yy+2.8,jm('bicubic' if j==0 else 'real'),8.4,GRAY)
 p.line(113.75,26.5,113.75,28.3,SLATE,.71,'--')
 p.line(113.75,28.3,104,28.3,SLATE,.71,'--')
 p.wire([(61,28.3),(51,28.3),(51,31.85)],c=SLATE,ls='--',head=1.4)
 p.center(82.5,28.3,'Rank by predicted benefit per ms|按预测单位时间收益排序',8.2,GRAY,halo=3,maxw=50.5)
 p.center(82,50.5,'Same weights and threshold|权重和阈值相同',8.25,GRAY)
 p.line(150.5,8.2,150.5,51.1)
 p.center(165.8,11.6,'Outside quota|配额外',8.7,STEEL,True,maxw=26)
 p.arrow(165.8,14.2,165.8,20.7,c=STEEL)
 p.center(165.8,23.6,t('Keep ','保留 ')+r'$A$',9,STEEL,True)
 p.center(165.8,33.6,'Within quota|配额内',8.7,TEAL,True)
 p.arrow(165.8,36.1,165.8,42.5,c=TEAL)
 p.center(165.8,45.3,t('Compare ','比较 ')+r'$A, R$',8.8,TEAL,True)
 p.rule(55)
 p.head(1,59.4,'b','From pixel differences to graph nodes|从差异像素到图节点','232 × 290 px   ·   '+t('same crop|同一局部'))
 X=[1,36.8,75.3,114.8];w=30.7;h=w*290/232;z=69.8
 def show(x,mask,co=INK):return p.mask(x,z,w,h,mask[crop],co,LIGHT)
 for x,txt in zip(X,[t('Initial ','初始掩码 ')+r'$A$',t('Restored ','复原掩码 ')+r'$R$',r'$A\,\triangle\,R$',t('Edit graph','区域操作图')]):
  p.center(x+w/2,65.7,txt,9,NAVY,True)
 show(X[0],y);show(X[1],r)
 p.center(34.23,89,r'$\triangle$',11,NAVY)
 p.arrow(68.2,89,74.1,89)
 diff=show(X[2],np.where(r!=y,3,np.where(y,1,0)),{1:'#C0CDD4',3:SLATE})
 p.pixels(diff,((r>0)&(y==0))[crop],TEAL,z=4)
 p.pixels(diff,((y>0)&(r==0))[crop],RED,z=4)
 p.arrow(107.1,89,113.6,89)
 ax=show(X[3],y,'#D5DFE3');pts=xy-[0,178]
 ax.add_collection(LineCollection(pts[edge],linewidths=.72,colors=SLATE,zorder=4))
 for i,(u,v) in enumerate(pts):
  c=TEAL if sgn[i]>0 else RED
  ax.plot(u,v,marker='o' if sgn[i]>0 else 's',mew=.85,mfc=c if sel[i] else WHITE,mec=c,ms=4.8 if sel[i] else 3.65,ls='none',zorder=5+int(sel[i]))
 for q,loc in [(4,(11,216)),(8,(83,234)),(14,(201,108))]:
  ax.annotate(str(q),pts[q-1],xytext=loc,ha='center',va='center',color=TEAL,fontweight='bold',fontsize=8.5,arrowprops=dict(arrowstyle='-',lw=.53,color=TEAL,shrinkA=.4,shrinkB=2.8),zorder=9)
 for j,(txt,c,shape,empty) in enumerate([('Add|新增',TEAL,'o',True),('Delete|删除',RED,'s',True),('Selected|选中',TEAL,'o',False)]):
  p.key(150.5,73+j*7.7,txt,c,shape,fs=8.65,open=empty,ms=4.6)
 p.line(150.5,96.1,154,96.1,SLATE,.65);p.text(155.2,96.1,'Neighbor|相邻节点',8.4)
 p.text(150.5,102.6,'14 nodes|14 个节点',8.55,NAVY)
 p.text(150.5,108.4,'27 edges|27 条边',8.55,NAVY)
 p.center(34,112.4,'Two registered masks|两幅掩码逐像素配准',8.6,GRAY)
 p.center(90.6,112.4,'9 additions, 5 deletions|9 处新增，5 处删除',8.4,GRAY,maxw=36.5)
 p.center(130.2,112.4,'Retained regions|筛选出的候选区域',8.4,GRAY,maxw=34)
 p.rule(116.4)
 p.head(1,120.8,'c','Scoring and applying the selected edits|评分与局部修改','114 '+t('pixels added|个新增像素'))
 # Exact neighbourhood of 4. Distances in this inset are diagrammatic.
 neigh=sorted([(k if i==3 else i)+1 for i,k in edge if 3 in (i,k)])
 assert neigh==[7,8,13]
 p.center(19.8,128.2,'Two GINE layers|两层 GINE',9,NAVY,True)
 for i,ne in enumerate(neigh):
  yc=135.5+8.5*i
  p.center(4.5,yc,str(ne),8.85,TEAL if ne==8 else GRAY,ne==8)
  p.mark(9,yc,TEAL,'o',5.1,open=ne!=8)
  p.arrow(10.8,yc,26.4,144,SLATE,head=1.6)
 p.mark(28,144,TEAL,'o',6)
 p.text(30.5,144,'4',9.6,TEAL,b=True)
 p.center(19,160.6,'128 features|128 维特征',8.6,GRAY)
 p.arrow(36.2,144,43.2,144,SLATE)
 p.center(63.9,128.2,'Three predictions|三类预测',9,NAVY,True)
 for j,(title,expr) in enumerate([('Region|单区域',r'$\hat{g}_i$'),('Pair|双区域',r'$\hat{I}_{ij}$'),('Set|区域组合',r'$\hat{g}(T)$')]):
  ymid=135.5+8.5*j
  p.text(46.1,ymid,title,8.7,GRAY)
  p.center(72,ymid,expr,10.3,NAVY)
 p.center(64,160.6,'3 search rounds|3 轮搜索',8.55,GRAY)
 p.arrow(82.3,144,89.2,144,SLATE)
 p.center(114,128.2,r'$T=\{4,8,14\}$',10,TEAL,True)
 for j,(tx,ty,ww,hh,nums) in enumerate([(8,431,48,32,[4,8]),(190,315,36,24,[14])]):
  sub=np.s_[ty:ty+hh,tx:tx+ww]
  ax=p.mask(91.2+j*24.1,136.6,22.5,15,y[sub],INK,LIGHT)
  p.pixels(ax,(np.isin(reg,nums))[sub],TEAL,z=5)
  p.center(102.45+24.1*j,156.2,' + '.join(str((reg==n).sum()) for n in nums)+' px',8.25,TEAL)
 p.center(114.6,161.2,'Selected additions|选中的新增像素',8.55,GRAY)
 p.arrow(139.2,144,145.1,144,TEAL)
 p.center(162,128.2,r'$M_T$',10.35,TEAL,True)
 final=p.mask(149,132.2,25.6,25.6,res,INK,LIGHT)
 p.pixels(final,res>y,TEAL,z=5)
 p.center(161.8,161.8,jm('crackpath'),8.7,TEAL,True)
if __name__=='__main__':run(__file__,166,draw,180)

