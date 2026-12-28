"""Rebuild Fig05 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

def draw(p):
 data=p.df('cohorts');excluded=sum(p.obj('exclusions').values())
 tab=p.df('foreground')
 assert data.images.sum()==8758 and excluded==415
 primary=data[data.ds.isin(tab.ds)&data.split.isin(['test','external'])]
 assert primary.images.sum()==4502 and primary.groups.sum()==1536
 p.head(1,3.4,'a','Image selection and allocation|样本筛查与分配','Image–mask pairs|图像与标注对')
 # One strip counts every screened pair. Widths have a common denominator.
 labels=['Training|训练','Validation|验证','CFD|跨域开发','In-domain test|域内测试','External test|外部测试','PaveCrack1300','Excluded|剔除']
 ns=[2431,408,118,1454,3048,1299,415]
 cs=[SLATE,'#A7B8C7','#D1DCE2',STEEL,TEAL,'#7C989D','#C8B18B']
 assert sum(ns)==9173 and sum(ns[:-1])==8758
 p.text(1.1,10.3,'9,173 screened|筛查 9,173 对',9.05,NAVY,b=True)
 p.center(91,10.3,'8,758 retained|保留 8,758 对',8.8,NAVY,True)
 p.right(178.8,10.3,'4,502 × 3 = 13,506 '+t('predictions|次预测'),8.6,TEAL,True)
 x=1.1;centers=[]
 for s,c in zip(ns,cs):
  w=177.7*s/sum(ns);p.box(x,14.95,w,6.45,c,WHITE,.54)
  centers.append(x+w/2)
  x+=w
 for j,(c0,c1,desc,n,col) in enumerate(zip(centers,[14.2,38.9,57,80,111,145,170],labels,ns,cs)):
  p.line(c0,21.7,c0,23.5,SLATE,.52)
  p.line(c0,23.5,c1,27.6,SLATE,.52)
  p.line(c1,27.6,c1,29.2,SLATE,.52)
  p.center(c1,32.5,desc,8.55,NAVY,j in (3,4),maxw=[26,19.5,13.7,26,27,29,17.5][j])
  p.center(c1,38.5,f'{n:,}',9.3,col if j in [3,4] else GRAY,True)
 p.line(66.1,42.7,125.1,42.7,TEAL,.67)
 p.line(66.1,41,66.1,42.7,TEAL,.67)
 p.line(125.1,41,125.1,42.7,TEAL,.67)

 tbl=p.df('foreground')
 p.rule(47)
 p.head(1,51.6,'b','Share of each image labeled as crack|每张图像中标注为裂缝的面积占比','4,502 '+t('images|张图像')+'   ·   1,536 '+t('scene groups|个场景组'))
 for k,dsets in enumerate([['DeepCrack','CRACK500','S2DS'],['SZCrack','SegCODEBRIM','UAV-CrackX']]):
  x0=1.1+90*k;c=[STEEL,TEAL][k]
  p.center(x0+43.8,58.7,['In-domain   ·   1,454|域内测试   ·   1,454 张','External   ·   3,048|独立外测   ·   3,048 张'][k],9.35,c,True)
  p.line(x0,62.4,x0+87.7,62.4,c,.75)
  X=lambda v:x0+28.45+float(v)*3.86
  for tick in [0,3,6,9,12]:
   p.line(X(tick),64.5,X(tick),96.75,GRID,.46)
   p.center(X(tick),100.4,str(tick)+'%',8.2,GRAY)
  p.line(X(0),96.8,X(12),96.8,LINE,.60)
  for j,ds in enumerate(dsets):
   q=one(primary,ds=ds)
   a=one(tbl,ds=ds)
   assert int(q.images)==int(a.n) and int(a.zero)==int(q.images-q.with_cracks)
   y=69.45+10.9*j
   p.center(x0+12.4,y-1.76,ds,8.6,NAVY,True,maxw=25.6)
   p.center(x0+12.4,y+2.13,f'{q.images:,} / {q.groups:,}',8.15,GRAY)
   p.line(X(a.p10),y,X(a.p90),y,c,1)
   for ct in [a.p10,a.p90]:p.line(X(ct),y-1.17,X(ct),y+1.17,c,.8)
   p.box(X(a.q1),y-1.12,X(a.q3)-X(a.q1),2.24,c,None,z=4)
   p.mark(X(a.p50),y,c,'o',5.7,False,edge=WHITE,lw=.96)
   p.right(x0+87.7,y,f'{a.p50:.2f}%',8.85,c,b=True,maxw=11.9)
 p.center(24.8,108.1,'Images / scene groups|图像数 / 场景组数',8.5,GRAY)
 p.line(53.2,108.1,62,108.1,SLATE,1.05)
 for x in (53.2,62):p.line(x,107.1,x,109.1,SLATE,.74)
 p.text(64.3,108.1,'10th–90th percentiles|第 10 至 90 百分位数',8.5,GRAY)
 p.box(101.5,106.98,6.6,2.24,SLATE,None)
 p.text(110.25,108.1,'Interquartile range|四分位距',8.5,GRAY)
 p.mark(148.8,108.1,SLATE,'o',5.5)
 p.text(152.7,108.1,'Median|中位数',8.5,GRAY)
 p.rule(113.2)
 p.head(1,117.6,'c','Matched views of one CRACK500 image|同一幅 CRACK500 图像的退化结果','Primary setting outlined|青框为主实验条件')
 for j,name in enumerate(['Plain|无附加退化','Blur|高斯模糊','Noise|噪声','JPEG','Low light|低照度','Motion|运动模糊','Compound|复合退化']):
  x=18.4+23.12*j
  p.center(x+10.9,125,name,8.55,TEAL if j==0 else NAVY,True,maxw=22.2)
  for i,factor in enumerate([2,4,8]):
   y=129.2+i*17.35
   a=np.asarray(Image.open(p.data/f'x{factor}_{j}.png'))[36:252,:]
   p.img(x,y,21.75,16.3125,a)
   if j==0:
    p.center(8.5,y+5.3,'×'+str(factor),10.1,TEAL if i==1 else NAVY,True)
    p.center(8.5,y+11.1,f'{512//factor} px',8.35,GRAY)
    if i==1:p.box(x-.26,y-.25,22.27,16.81,None,TEAL,1.15,over=True)

if __name__=='__main__':run(__file__,184,draw,180)
