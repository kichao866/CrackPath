"""Rebuild Fig01 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

def draw(p):
 m=p.arr();r=p.df('routes');g=p.df('sample');u=p.df('undo').iloc[0]
 # One camera crop, its input to the network and the exact 64 by 32 windows.
 rgb=np.asarray(Image.open(p.data/'frame.png'))
 im=np.asarray(Image.open(p.data/'bicubic.png'))
 before=one(g,method='bicubic');after=one(g,method='crackpath')
 p.head(1,3.5,'a','One crack map, two changes in connectivity|同一幅裂缝图中的两处连接变化','CRACK500   ·   ×4   ·   '+t('seed 3407|种子 3407'))
 assert im.shape==rgb.shape==(512,512,3)
 W=46.8;Y=8.8;L=1
 p.img(L,Y,W,W,rgb)
 x0,y0=176,448
 xx,yy,ww,hh=L+W*x0/512,Y+W*y0/512,W*336/512,W*64/512
 for clr,lw in [(NAVY,1.45),(WHITE,.85)]:p.box(xx,yy,ww,hh,None,clr,lw,over=True)
 # Both marked views have exactly the same origin, magnification and aspect.
 x,w=59,119.7
 h=w*64/336
 for j,(src,cap) in enumerate([(rgb,'Source|原图'),(im,'Bicubic|插值图')]):
  y=Y+j*(W-h)
  p.img(x,y,w,h,src[y0:,x0:])
  p.center(53.5,y+h/2,'\n'.join(t(cap)) if p.cn else cap,8.35,GRAY,rot=0 if p.cn else 90)
  for k,start,clr in [('b',189,RED),('c',386,TEAL)]:
   bx=x+(start-x0)*w/336;by=y+h/2
   for c,lw in [(WHITE,1.95),(clr,1.05)]:p.box(bx,by,w*64/336,h/2,None,c,lw,over=True)
   p.center(bx+32*w/336,by-3.35,'('+k+')',9.85,clr,True,halo=2.7)
 for j,(head,col) in enumerate([('Reference|参考标注',SLATE),('Initial|初始掩码',NAVY),('CrackPath',TEAL),('Edit 1 only|仅保留区域 1',GOLD)]):
  p.center(49.45+37.1*j,62.05,head,9.6,col,True)
 for i,(start,k,col) in enumerate([(189,24,RED),(386,4,TEAL)]):
  ref=one(r,key=after.path_key,route=k);aa=one(r,key=before.path_key,route=k)
  assert ref.state==1 and aa.connected==0
  region=np.s_[480:512,start:start+64]
  y=66.3+23*i
  p.text(1,y+3.0,'('+('bc'[i])+')',10.35,NAVY,b=True)
  p.text(1,y+8.7,['False link|误连','Reconnection|重新接通'][i],9.05,col,b=True,maxw=29)
  p.text(1,y+14.65,['7 px apart|锚点相距 7 像素','38 samples|38 个采样点'][i],8.5,GRAY,maxw=31.7)
  for j,key in enumerate(['truth','base','post','undo']):
   x=31.85+37.1*j
   ax=p.mask(x,y,35.2,17.6,m[key][region],SLATE if j==0 else INK,bg=LIGHT)
   if j>=2:p.pixels(ax,((m[key]!=0)&(m['base']==0))[region],col,z=4)
   for h in (ref.start_flat,ref.end_flat):
    yy,xx=divmod(int(h),512);loc=(xx+.5-start,yy+.5-480)
    for lw,c in [(2.55,WHITE),(1.09,col)]:ax.plot(*loc,marker='o',mec=c,mfc='none',mew=lw,ms=5.2,ls='none',zorder=7)
 assert sorted(np.unique(m['regions'][m['base']!=m['post']]))==[1,3,13]
 assert sorted(np.unique(m['regions'][m['base']!=m['undo']]))==[1]
 assert np.isclose(((m['undo']&m['truth']).sum())/((m['undo']|m['truth']).sum()),u.undo_iou)
 p.center(49.45,113,'Anchor relation|锚点关系',8.6,SLATE,True)
 p.center(86.55,113,'Neither linked|两处均断开',8.6,STEEL,True)
 p.center(123.65,113,'Both linked|两处均接通',8.6,TEAL,True)
 p.center(160.75,113,'Only (c) linked|仅（c）接通',8.6,GOLD,True)
 p.rule(118.1)
 p.head(1,124.6,'d','IoU of this image|本图 IoU',end=78)
 p.head(83,124.6,'e','IoU increases despite a new false link|出现新增误连时 IoU 上升的比例')
 p.line(79.6,123,79.6,163)
 ax=frame(p.ax(26.5,129.2,34.3,25),(69.5,77.4),(2.5,-.5),[70,72,74,76],[],grid='x')
 ax.spines['left'].set_visible(False)
 ax.tick_params(axis='x',labelsize=8.2,pad=2.5)
 for j,(key,v,clr,mk) in enumerate([('Initial|初始掩码',before.iou,STEEL,'^'),('CrackPath',after.iou,TEAL,'o'),('Edit 1 only|仅保留区域 1',u.undo_iou,GOLD,'s')]):
  y=129.2+25*(j+.5)/3
  p.text(1.1,y,key,8.8,INK if j!=1 else clr,b=j==1,maxw=24)
  dot(ax,v*100,j,clr,mk,5.25)
  p.right(76.7,y,pct(100*v,2),8.8,clr,j==1)
 df=p.df('rates')
 ax=frame(p.ax(115.4,129.2,38.25,25),(.4,.9),(2.5,-.5),[.4,.6,.8],[],grid='x')
 ax.set_xticklabels(['40%','60%','80%'])
 ax.spines['left'].set_visible(False);ax.tick_params(axis='x',pad=2.5,labelsize=8.2)
 for j,(key,txt,c,mk) in enumerate([('only','No recovery|无路径接通',STEEL,'^'),('also','With recovery|有路径接通',GOLD,'s'),('new','Combined|合计',TEAL,'o')]):
  y=129.2+25*(j+.5)/3
  q=one(df,scope=key)
  p.text(83,y,txt,8.8,INK if j!=2 else c,b=j==2,maxw=30.7)
  whisker(ax,q.share,j,q.low,q.high,c,mk,4.8)
  p.right(178.8,y,f'{q.gains} / {q.runs}',8.85,c,j==2)

if __name__=='__main__':run(__file__,164,draw,180)
