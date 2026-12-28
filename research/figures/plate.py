"""CrackPath figure styles and drawing primitives. Geometry is in mm from the upper left.
Use the per-figure draw.py, or call render.py from here. No network, models or GPU required.
"""
from __future__ import annotations
import os,sys,re,json,csv,math,hashlib,argparse
from pathlib import Path
from functools import lru_cache
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch, Circle, FancyBboxPatch, PathPatch,Arc
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.path import Path as MPath
from matplotlib.ticker import FuncFormatter,FixedLocator,NullLocator
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap,to_rgb
import matplotlib.patheffects as effects
from PIL import Image
ROOT=Path(__file__).resolve().parent
IN=25.4
PT=IN/72
WIDTH=180.
NAVY='#173C55'
TEAL='#176D74'
STEEL='#3D6B94'
AQUA='#429991'
GOLD='#AA792E'
SLATE='#657F96'
INK='#151B20'
GRAY='#445362'
GRID='#DCE5EA'
LINE='#8498A5'
PALE='#F0F5F7'
CEL='#EDF6F4'
LIGHT='#F8FAFB'
RED='#AF4944'
PURPLE='#865D93'
ORANGE='#CD772D'
SKY='#4379AB'
GOLDPALE='#FAF3E7'
ROSE='#FAEFEB'
BLUEPALE='#EAF0F7'
WHITE='#FFFFFF'
BLACK='#080D10'
TIME=datetime(2026,12,26,tzinfo=timezone.utc)
CN=False

def choose_font(*names):
 for name in names:
  try:
   fm.findfont(fm.FontProperties(family=name),fallback_to_default=False)
   return name
  except ValueError:continue
 return 'DejaVu Serif'
ROMAN=choose_font('Times New Roman','Liberation Serif','TeX Gyre Termes','DejaVu Serif')
SONG=choose_font('SimSun','Songti SC','Noto Serif CJK SC','Source Han Serif SC','STSong')
def style(cn):
 global CN
 CN=cn
 if CN and SONG=='DejaVu Serif':raise RuntimeError('A Chinese font such as SimSun or Noto Serif CJK SC is required to draw zh artwork.')
 mpl.rcParams.update({'font.family':[ROMAN,SONG] if CN else [ROMAN],'font.size':8.6,'font.weight':'normal','mathtext.fontset':'stix','axes.labelcolor':INK,'text.color':INK,'figure.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'CrackPath2026','pdf.compression':8,'axes.unicode_minus':True,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.53,'axes.edgecolor':LINE,'lines.linewidth':1.12,'xtick.color':GRAY,'ytick.color':GRAY,'xtick.labelsize':8.4,'ytick.labelsize':8.4,'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.pad':2.8,'ytick.major.pad':2.3,'axes.labelpad':3,'lines.solid_capstyle':'round','legend.frameon':False,'hatch.linewidth':.43,'path.simplify':False,'savefig.transparent':False,'image.composite_image':False,'image.interpolation':'none','figure.max_open_warning':6})
def t(s,zh=None):
 if zh is not None:return zh if CN else s
 if not isinstance(s,str):return str(s)
 if '|' in s:
  x,y=s.split('|',1);return y if CN else x
 return s
def num(x,d=1,sign=False,sep=False):
 if not np.isfinite(x):return '–'
 return format(x,('+' if sign and round(x,d)!=0 else '')+(',' if sep else '')+'.'+str(d)+'f').replace('-','−').replace('−0.'+'0'*d,'0.'+'0'*d)
def val(x,d=1):return num(x,d,True)
def pct(x,d=1):return num(x,d)+'%'
def tint(c,w=.18):
 a=np.array(to_rgb(c))*w+(1-w)
 return mpl.colors.to_hex(np.clip(a,0,1))
def load_frame(base,f):return pd.read_csv(Path(base)/f,low_memory=False)
def select(df,**conds):
 for k,v in conds.items():
  df=df[df[k].isin(v)] if isinstance(v,(set,tuple,list)) else df[df[k].eq(v)]
 return df
def one(df,**conds):
 a=select(df,**conds)
 if len(a)!=1:raise ValueError((len(a),conds))
 return a.iloc[0]
def frame(ax,xl=None,yl=None,xt=None,yt=None,grid='y',labels=None,xd=None,yd=None,zero='',small=False,axisbelow=True):
 if xl is not None:ax.set_xlim(*xl)
 if yl is not None:ax.set_ylim(*yl)
 if xt is not None:ax.set_xticks(xt)
 if yt is not None:ax.set_yticks(yt)
 if labels is not None:ax.set_xticklabels([t(z) for z in labels])
 if grid:ax.grid(which='major',axis=grid,lw=.34,color=GRID)
 ax.set_axisbelow(axisbelow)
 if xd is not None:ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:num(x,xd)))
 if yd is not None:ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:num(x,yd)))
 if small:ax.tick_params(labelsize=7.8)
 if 'x' in zero:ax.axvline(0,lw=.72,ls=(0,(3,2)),color=SLATE,zorder=1.6)
 if 'y' in zero:ax.axhline(0,lw=.72,ls=(0,(3,2)),color=SLATE,zorder=1.6)
 return ax
def series(ax,x,y,c=TEAL,m='o',ls='-',ms=4,lw=1.15,band=None,empty=False,z=4):
 if band is not None:ax.fill_between(x,*band,color=tint(c,.13),edgecolor='none',zorder=z-2)
 ax.plot(x,y,color=c,lw=lw,marker=m,markersize=ms,markeredgecolor=c,markeredgewidth=.86 if empty else .46,markerfacecolor='white' if empty else c,ls=ls,clip_on=False,zorder=z)
def dot(ax,x,y,c=TEAL,m='o',size=4.3,open=False,z=5):
 ax.plot(x,y,ls='none',color=c,mec=c,marker=m,markersize=size,markeredgewidth=.87 if open else .4,mfc=WHITE if open else c,zorder=z,clip_on=False)
def whisker(ax,x,y,lo,hi,c=TEAL,m='o',ms=4.6,empty=False,cap=1.75,lw=.95,vertical=False,z=4):
 if vertical:ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='none',lw=lw,capsize=cap,capthick=.74,color=c,clip_on=False,zorder=z)
 else:ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='none',lw=lw,capsize=cap,capthick=.74,color=c,clip_on=False,zorder=z)
 dot(ax,x,y,c,m,ms,empty,z+1)
def label(ax,x,y,s,color=INK,fs=8.5,b=False,align='center',va='center',dx=0,dy=0,**kw):
 return ax.annotate(t(s),xy=(x,y),xytext=(dx,dy),textcoords='offset points',ha=align,va=va,fontsize=fs,weight='bold' if b else 'normal',color=color,annotation_clip=False,clip_on=False,zorder=10,**kw)
def runs(a):
 """Return exact horizontal pixel runs as rectangles with half-open pixel coordinates."""
 y,x=np.where(np.diff(np.pad(np.ascontiguousarray(a,dtype=np.int8),((0,0),(1,1))),axis=1)!=0)
 if not len(y):return np.empty((0,4,2))
 x0,x1=x[::2],x[1::2];y0=y[::2];y1=y0+1
 return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]]).transpose(2,0,1)
class Plate:
 def __init__(self,folder,h,w=WIDTH):
  self.folder=Path(folder)
  self.data=self.folder/'data'
  self.h=h;self.w=w
  self.f=plt.figure(figsize=(w/IN,h/IN),dpi=144)
  self.layer=self.f.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0),frameon=False,zorder=0)
  self.layer.set_axis_off();self.layer.patch.set_visible(False)
  self.top=self.f.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0),frameon=False,zorder=30)
  self.top.set_axis_off();self.top.patch.set_visible(False)
  self.audit=[];self.maxw=[]
  self.cn=CN
 def offset(self,dy=0,dx=0):
  return ShiftedPlate(self,dx,dy)
 def df(self,n):return load_frame(self.data,n if n.endswith(('.csv','.gz')) else n+'.csv')
 def obj(self,n):return json.loads((self.data/(n if n.endswith('.json') else n+'.json')).read_text('utf8'))
 def arr(self,n='masks'):return np.load(self.data/(n if n.endswith('.npz') else n+'.npz'),allow_pickle=False)
 def ax(self,x,y,w,h,**kw):
  return self.f.add_axes([x/self.w,1-(y+h)/self.h,w/self.w,h/self.h],**kw)
 def text(self,x,y,s,fs=8.8,c=INK,a='left',b=False,*,v='center',it=False,maxw=None,rot=0,lines=1.14,back=False,z=10,halo=0,**kwargs):
  s=t(s)
  if not s:return
  if CN and '$' in s and re.search(r'[一-鿿]',s):s=s.replace('$','')
  opts=dict(fontsize=fs,color=c,weight='bold' if b else 'normal',fontstyle='italic' if it else 'normal',ha=a,va=v,linespacing=lines,rotation=rot,zorder=z,clip_on=False)
  if halo:opts.update(path_effects=[effects.withStroke(linewidth=halo,foreground=WHITE)])
  opts.update(kwargs)
  obj=(self.layer if back else self.top).text(x,y,s,**opts)
  if maxw is not None:self.maxw.append((obj,maxw))
  return obj
 def center(self,x,y,s,fs=8.8,c=INK,b=False,**kw):return self.text(x,y,s,fs,c,'center',b,**kw)
 def right(self,x,y,s,fs=8.8,c=INK,b=False,**kw):return self.text(x,y,s,fs,c,'right',b,**kw)
 def box(self,x,y,w,h,fill=None,edge=GRID,lw=.46,*,r=0,over=False,ls='-',hatch=None,z=1):
  kw=dict(facecolor=fill or 'none',edgecolor=edge or 'none',lw=lw,zorder=z,ls=ls,hatch=hatch,clip_on=False)
  a=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',**kw) if r else Rectangle((x,y),w,h,**kw)
  (self.top if over else self.layer).add_patch(a)
  return a
 def line(self,x0,y0,x1,y1,c=GRID,lw=.48,ls='-',*,over=False,z=2,**kw):
  (self.top if over else self.layer).add_line(Line2D([x0,x1],[y0,y1],lw=lw,color=c,ls=ls,clip_on=False,zorder=z,**kw))
 def rule(self,y,x0=1,x1=None):self.line(x0,y,(self.w-1) if x1 is None else x1,y)
 def head(self,x,y,letter,title,sub='',end=None,fs=10.65):
  if end is None:end=self.w-1
  self.box(x,y-1.73,.62,3.46,TEAL,None)
  if letter:
   self.text(x+2.02,y,'('+letter+')',fs,NAVY,b=True)
   tx=x+(7.75 if len(letter)==1 else 9.1)
  else:tx=x+2.5
  self.text(tx,y,title,fs,NAVY,b=True,maxw=end-tx-.1)
  if sub:self.right(end,y,sub,8.45,GRAY)
 def mark(self,x,y,c=TEAL,m='o',ms=4.5,open=False,*,edge=None,lw=.82,over=True,z=7):
  (self.top if over else self.layer).plot([x],[y],ls='none',marker=m,ms=ms,mec=edge or c,mfc=WHITE if open else c,mew=lw if open or edge else .4,color=c,zorder=z,clip_on=False)
 def key(self,x,y,name,c=TEAL,m='o',line=False,fs=8.55,*,open=False,ls='-',ms=4.6,b=False,ink=INK):
  if line:self.line(x,y,x+6.4,y,c,1.02,ls,over=True,z=3);xp=x+3.2;w=8.
  else:xp=x+1.55;w=4.6
  if m=='block':self.box(x,y-1.08,3.2,2.16,c,None,over=True)
  elif m=='hatch':self.box(x,y-1.25,3.2,2.5,WHITE,c,.47,hatch='////',over=True)
  elif m:self.mark(xp,y,c,m,ms,open)
  self.text(x+w,y,name,fs,ink,b=b)
 def arrow(self,x1,y1,x2,y2,c=SLATE,lw=.7,*,over=False,ls='-',head=1.85,z=5):
  delta=np.array([x2-x1,y2-y1],float);u=delta/np.linalg.norm(delta);perp=np.array([-u[1],u[0]])
  p=np.array([x2,y2]);end=p-u*head
  self.line(x1,y1,*(end+.22*u),c,lw,ls,over=over,z=z)
  (self.top if over else self.layer).add_patch(Polygon([p,end+head*.35*perp,end-head*.35*perp],closed=True,facecolor=c,edgecolor='none',zorder=z+1))
 def wire(self,points,c=SLATE,lw=.71,ls='-',head=1.78,over=False):
  for a,b in zip(points[:-2],points[1:-1]):self.line(*a,*b,c,lw,ls,over=over)
  self.arrow(*points[-2],*points[-1],c,lw,ls=ls,head=head,over=over)
 def node(self,x,y,w,h,title,sub='',*,fill=PALE,edge='#BED2DC',c=NAVY,fs=9.15,sfs=8.2,b=True,r=.48):
  self.box(x,y,w,h,fill,edge,.46,r=r)
  if sub:
   self.center(x+w/2,y+h/2-2.07,title,fs,c,b,maxw=w-1.5)
   self.center(x+w/2,y+h/2+2.03,sub,sfs,c,maxw=w-1.6)
  else:self.center(x+w/2,y+h/2,title,fs,c,b,maxw=w-1.45)
 def img(self,x,y,w,h,rgb,edge=GRID,inter='none'):
  a=self.ax(x,y,w,h);a.set_axis_off()
  if isinstance(rgb,(str,Path)):rgb=np.asarray(Image.open(self.data/rgb).convert('RGB'))
  # For a deliberate close-up, reproduce the original pixels as integer squares.
  # Never fabricate spatial detail. Keep overlays in the original pixel coordinates.
  H,W=rgb.shape[:2]
  factor=math.ceil(300/IN*max(w/W,h/H))
  if factor>1 and inter=='none':
   rgb=np.repeat(np.repeat(rgb,factor,0),factor,1)
  a.imshow(rgb,interpolation=inter,aspect='auto',extent=(-.5,W-.5,H-.5,-.5))
  if edge:self.box(x,y,w,h,None,edge,.43,over=True)
  return a
 def chip(self,x,y,w,h,shape,bg='white',border=GRID,*,aspect=True):
  H,W=shape[:2]
  if aspect and abs(w/h-W/H)>1e-4:raise ValueError(('distorted chip',w,h,W,H))
  a=self.ax(x,y,w,h);a.set_axis_off();a.set_xlim(0,W);a.set_ylim(H,0)
  if bg:self.box(x,y,w,h,bg,None)
  if border:self.box(x,y,w,h,None,border,.44,over=True)
  return a
 def pixels(self,ax,arr,c=INK,*,z=3):
  rects=runs(arr>0)
  if not len(rects):return
  # One compound path per colour avoids rendering seams between adjacent pixel rows.
  path=MPath.make_compound_path_from_polys(rects)
  ax.add_patch(PathPatch(path,facecolor=c,edgecolor='none',lw=0,antialiased=False,zorder=z))
 def mask(self,x,y,w,h,arr,c=INK,bg=WHITE,border=GRID):
  ax=self.chip(x,y,w,h,arr.shape,bg,border)
  if isinstance(c,dict):
   for k,v in c.items():self.pixels(ax,arr==k,v)
  else:self.pixels(ax,arr,c)
  return ax
 def fit(self):
  rend=self.f.canvas.get_renderer()
  for o,w in self.maxw:
   size=o.get_window_extent(rend).width*IN/self.f.dpi
   if size>w:
    new=o.get_fontsize()*w/size*.995
    if new<7.28:self.audit.append('small label %.2f pt %s'%(new,o.get_text()))
    o.set_fontsize(new)
 def save(self,tag,formats,dpi=600):
  self.fit()
  p=self.folder/(tag+('_ZH' if CN else ''))
  for ext in formats:
   meta={'Creator':'CrackPath / Matplotlib','CreationDate':TIME,'ModDate':TIME,'Title':tag} if ext=='pdf' else ({'Date':TIME.isoformat(),'Title':tag} if ext=='svg' else {})
   self.f.savefig(p.with_suffix('.'+ext),format=ext,dpi=dpi,metadata=meta,facecolor='white')
  if self.audit:print('AUDIT',tag,'zh' if CN else 'en',self.audit)
  plt.close(self.f)

class ShiftedPlate(Plate):
 """Draw an adjacent panel group at an offset in mm. Type and pixels retain their natural size."""
 def __init__(self,base,dx,dy):
  self.__dict__.update(base.__dict__)
  self.base=base;self.dx=dx;self.dy=dy
 def ax(self,x,y,w,h,**kw):return self.base.ax(x+self.dx,y+self.dy,w,h,**kw)
 def text(self,x,y,*a,**kw):return self.base.text(x+self.dx,y+self.dy,*a,**kw)
 def box(self,x,y,*a,**kw):return self.base.box(x+self.dx,y+self.dy,*a,**kw)
 def mark(self,x,y,*a,**kw):return self.base.mark(x+self.dx,y+self.dy,*a,**kw)
 def line(self,x,y,x1,y1,*a,**kw):return self.base.line(x+self.dx,y+self.dy,x1+self.dx,y1+self.dy,*a,**kw)
 def arrow(self,x,y,x1,y1,*a,**kw):return self.base.arrow(x+self.dx,y+self.dy,x1+self.dx,y1+self.dy,*a,**kw)

def run(file,h,draw,w=WIDTH):
 name=Path(file).resolve().parent.name
 args=argparse.ArgumentParser()
 args.add_argument('--lang',default='both',choices=['en','zh','both'])
 args.add_argument('--format',default='pdf,svg,png')
 args.add_argument('--dpi',default=600,type=int)
 cfg=args.parse_args()
 for lang in (['en','zh'] if cfg.lang=='both' else [cfg.lang]):
  style(lang=='zh')
  p=Plate(Path(file).resolve().parent,h,w)
  draw(p)
  p.save(name,cfg.format.split(','),cfg.dpi)
 print('OK',name,flush=True)
