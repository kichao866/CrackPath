"""Direct comparisons with repeated seeds. Endpoints are not assumed independent."""
from trials import *

def paired_slope(p,rect,a,b,extent,ticks,col1=STEEL,col2=TEAL,show='diff',dec=2,tx=None,rowlabels=None):
 x,y,w,h=rect
 n=len(a)
 ax=frame(p.ax(x,y,w,h),extent,(n-.5,-.5),ticks,[],grid='x',small=True)
 ax.spines['left'].set_visible(False);ax.patch.set_alpha(0)
 for i,(u,v) in enumerate(zip(a,b)):
  assert extent[0]<=min(u,v)<=max(u,v)<=extent[1],(i,u,v,extent)
  ax.plot([u,v],[i-.13,i+.13],color=SLATE,lw=.83,zorder=3)
  dot(ax,u,i-.13,col1,'^',4.7,open=True,z=4)
  dot(ax,v,i+.13,col2,'o',4.65,z=5)
  yp=y+(i+.5)*h/n
  if rowlabels:p.right(x-2,yp,rowlabels[i],8.45,INK,maxw=x-3)
  if tx is not None:
   s=val(v-u,dec) if show=='diff' else num(v,dec)
   p.right(tx,yp,s,8.35,NAVY)
 return ax

def diverge(p,rect,a,extent,ticks,*,pos=TEAL,neg=RED,tx=None,nd=2,fs=8.4,labels=None,default=None,width=.45):
 x,y,w,h=rect
 n=len(a)
 ax=frame(p.ax(x,y,w,h),extent,(n-.5,-.5),ticks,[],grid='x',small=True)
 ax.spines['left'].set_visible(False);ax.axvline(0,color=SLATE,lw=.71)
 ax.patch.set_alpha(0)
 assert extent[0]<=min(a)<=max(a)<=extent[1],(a,extent)
 for j,v in enumerate(a):
  c=default or (pos if v>=0 else neg)
  ax.barh(j,v,height=width,color=c)
  if tx is not None:p.right(tx,y+(j+.5)*h/n,val(v,nd),fs,c)
  if labels:p.right(x-2,y+(j+.5)*h/n,labels[j],fs,INK)
 return ax
