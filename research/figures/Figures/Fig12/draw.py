"""Rebuild Fig12 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

from trials import *
def draw(p):
 views=p.arr('views')
 p.head(1,3.5,'a','Acquisition conditions|采集条件','Camera views and recorded laser grids|相机采集图与原生激光栅格')
 keys=['hanoi','lsu','laser','intensity','range']
 for j,k in enumerate(keys):
  z=np.asarray(Image.open(p.data/(k+'.png')))
  start=[0,0,0,308,308][j]
  z=z[start:start+z.shape[1]]
  assert z.shape[0]==z.shape[1],k
  x=2+j*36
  p.img(x,8,32,32,z)
  p.center(x+16,43.8,['Hanoi','LSU','3DCrack','IR intensity|IR 强度','IR range|IR 距离'][j],9,INK,True)
  p.center(x+16,48.2,['76 frames|76 帧','473 frames|473 帧','250 frames|250 帧','103 paired frames|103 对同址图像','Same locations|同一采集位置'][j],8.3,GRAY)
 p.rule(52.3)
 p.head(1,57,'b','Transfer across sensors|不同采集条件下的迁移',end=63)
 for x,k in [(69,'bicubic'),(101.8,'crackpath'),(140,'union')]:
  p.key(x,57,("Union (U)|并集（U）" if k=="union" else (name(k)+(" (B)" if k=="bicubic" else " (CP)"))),colour(k),symbol(k),fs=8.75,ms=4.7)
 df=pd.concat([p.df('capture_seeds'),p.df('laser_seeds').rename(columns={'sensor':'scope'})])
 rows=['Concrete400_validation','LSU_test','LSU_whole','3DCrack','IR-intensity','IR-range']
 labs=['Hanoi, 512|河内，512','LSU, 512','LSU, tiled|LSU，原图分块','3DCrack','IR intensity|IR 强度','IR range|IR 距离']
 cols=['bicubic','crackpath','union']
 def vals(scope,m):return select(df,scope=scope,method=m)[['micro_iou','connected']].mean().values*100
 v=np.array([[vals(scope,m) for m in cols] for scope in rows])
 vv=[v[:,:,0],v[:,:,0]-v[:,[0],0],v[:,:,1]-v[:,[0],1]]
 for i in (1,2):p.box(1,68.7+5.68*i,178,5.68,LIGHT,None)
 p.rule(68.7+5.68*3)
 for j,s in enumerate(labs):p.text(2,68.7+(j+.5)*5.68,s,8.55,NAVY,maxw=29.7)
 for i,(x,w,lim,tick,nm) in enumerate([(33,34,65,[0,20,40,60],'CrackPath pooled IoU (%)|CrackPath 合并 IoU（%）'),(84,32,1.23,[0,.4,.8,1.2],'Δ pooled IoU (pp)|合并 IoU 变化（百分点）'),(133,32,4.3,[0,1,2,3,4],'Δ connectivity (pp)|接通率变化（百分点）')]):
  p.center(x+(w+11)/2,64,nm,8.95,NAVY,True)
  ax=frame(p.ax(x,68.7,w,6*5.68),(0,lim),(5.5,-.5),tick,[],grid='x',small=True)
  ax.patch.set_alpha(0)
  for j,qs in enumerate(vv[i]):
   if not i:
    ax.barh(j,qs[1],height=.42,color=TEAL)
   else:
    assert qs[2]>=qs[1]>=0
    # Small vertical offsets distinguish coincident points near zero.
    sl=np.array([-.18,0,.18]) if min(np.diff(qs))<lim*.069 else np.zeros(3)
    ax.plot(qs,j+sl,lw=.83,color=LINE)
    for m,z,dy in zip(cols,qs,sl):dot(ax,z,j+dy,colour(m),symbol(m),3.98,z=6)
   p.right(x+w+12.7,68.7+(j+.5)*5.68,num(qs[1],2,i>0),8.35,TEAL,True)
 p.rule(110.2)
 p.head(1,114.8,'c','DamCrack errors|大坝图像的两类错误',end=73)
 p.head(79,114.8,'d','A complete miss|一次完全漏检','A824  ·  seed 3407|A824  ·  种子 3407')
 p.line(76.3,112.5,76.3,157)
 data=p.df('dam_seeds').replace({'method':{'graph':'crackpath'}})
 for j,(k,lab) in enumerate([('foreground_miss_rate','Misses  /  3,552|完全漏检  /  3,552'),('blank_fp_image_rate','False alarms  /  448|有误报  /  448')]):
  x=1.8+36.8*j
  p.center(x+17.3,121,lab,8.45,INK,maxw=35.7)
  g=data.groupby('method')[k].mean().loc[cols].values*100
  ax=frame(p.ax(x+1,125,32,26.8),(-.54,2.54),(0,80),[0,1,2],[0,35,70] if not j else [],labels=['B','CP','U'],grid=None,small=True)
  ax.set_yticks([]);ax.spines['left'].set_visible(False)
  for i,z in enumerate(g):
   ax.bar(i,z,width=.60,color=colour(cols[i]))
   label(ax,i,z,pct(z,1),colour(cols[i]),8.05,i==1,dy=5.3)
 for j,k in enumerate(['source','truth','graph']):
  x=79.2+33.6*j
  y=120.4
  if j==0:p.img(x,y,31.5,31.5,'positive_missed.png')
  else:p.mask(x,y,31.5,31.5,views['positive_missed_'+k],INK if j==1 else TEAL,border=LINE)
  p.center(x+15.75,155.7,['Source|采集图','Reference|参考标注','CrackPath  (0 px)'][j],8.55,TEAL if j==2 else INK,j==2)
 assert views['positive_missed_truth'].sum()==7788 and views['positive_missed_graph'].sum()==0

if __name__=='__main__':run(__file__,159,draw,180)
