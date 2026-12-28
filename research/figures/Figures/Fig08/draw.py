"""Rebuild Fig08 from the adjacent data folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from plate import *

from trials import *
def draw(p):
 f=p.df('budget_seeds');f=select(f,experiment='policies')
 a=p.df('paired_budget');b=p.df('paired_graph')
 p.head(1,3.4,'a','Restoration quota and utility|各档配额下的效用',end=87)
 p.head(93,3.4,'b','Selection at 50% quota|50% 配额下的复原图像选择')
 p.line(90,1.4,90,69.2)
 p.text(1.1,10.2,'Mean utility U|平均效用 U',8.5,GRAY)
 p.right(178.6,10.2,'CrackPath − control,  ΔU × 1,000|CrackPath 减去对照，ΔU × 1,000',8.45,GRAY)
 ax=frame(p.ax(12.5,15,73,42.5),(-2,102),(.344,.3515),[0,25,50,75,100],[.344,.346,.348,.350],grid='both',yd=3)
 lines=[('global_entropy',PURPLE,'^',':'),('random',SLATE,'s','--'),('direct_gain',GOLD,'D','-.'),('budget',TEAL,'o','-')]
 for k,c,m,ls in lines:
  q=select(f,method=k).groupby('budget').utility.mean()
  assert len(q)==5
  series(ax,q.index.values,q.values,c,m,ls,4.23,1.08,empty=k!='budget')
 for j,(k,c,m,ls) in enumerate(lines[::-1]):
  p.key(14.35,17.65+4.7*j,name(k),c,m,True,fs=7.95,open=k!='budget',ls=ls,ms=3.7)
 p.center(49,67.3,'Images selected for restoration (%)|图像复原比例（%）',8.55,INK)
 def comp(df,keys,rect,c,limits,ticks,xc,labels=None):
  v=[]
  for key in keys:
   r=one(df,B=key)
   v.append(1000*np.array([r.delta_A_minus_B,r.delta_lo95,r.delta_hi95]))
  return forest(p,rect,v,limits,ticks,labels=labels,colors=[c]*len(v),marks=['o' if c==TEAL else '^']*len(v),fs=8.35,ms=4.2,txt=xc,z=.9)
 pol=['random','global_entropy','local_entropy','low_confidence','direct_gain']
 comp(select(a,experiment='policies50'),pol,(121.6,15,43.5,42.5),TEAL,(-3.15,2.65),[-3,-2,-1,0,1,2],178.8,[name(k) for k in pol])
 p.center(143.8,67.3,'Paired difference and 95% interval|配对差值及 95% 区间',8.4,GRAY)
 p.rule(72.3);p.line(90,74.7,90,139.1)
 p.head(1,77,'c','Scoring at full quota|全部复原时的评分对照',end=87)
 p.head(93,77,'d','Module combinations at 50%|50% 配额下的模块组合')
 p.text(1.1,84.4,'CrackPath − control,  ΔU × 1,000|CrackPath 减去对照，ΔU × 1,000',8.5,GRAY)
 p.right(178.7,84.4,'Full − reduced,  ΔU × 1,000|完整模型减去简化模型，ΔU × 1,000',8.4,GRAY)
 keys=['independent','pair','no_state','no_I','matched','no_graph','plain','separate']
 labs=['Independent|独立评分','Pairwise|双区域交互','No state loss|无状态损失','No pair targets|无交互监督','Self-messages|等参数自身消息','No graph|无图网络','No graph or state|无图、无状态','No joint training|无联合优化']
 comp(b,keys,(31.6,90,43.5,45.5),STEEL,(-3.15,2.65),[-3,-2,-1,0,1,2],87.6,labs)
 order=['S1G1D0','S1G0D1','S0G1D1','S1G0D0','S0G1D0','S0G0D1','S0G0D0']
 comp(select(a,experiment='factors50'),order,(121.6,90,43.5,45.5),TEAL,(-3.15,2.65),[-3,-2,-1,0,1,2],178.7)
 for j,nm in enumerate('SGD'):
  x=96+8.6*j
  p.center(x,86.4,nm,8.7,NAVY,True)
  for i,k in enumerate(order):
   on=k[2*j+1]=='1'
   p.mark(x,90+(i+.5)*6.5,TEAL if on else LINE,'o',4.55,open=not on)
 p.rule(143.5)
 p.center(62.3,149,'(b–d) 95% intervals across seeds|（b–d）跨种子的 95% 区间',8.5,GRAY,maxw=57)
 p.key(1.2,149,'On|开启',TEAL,'o',ms=4.4)
 p.key(17.7,149,'Off|关闭',LINE,'o',open=True,ms=4.4)
 p.right(178.8,149,'S   Path state      G   Interaction graph      D   Learned allocation|S   路径状态      G   交互图      D   学习式分配',8.6,GRAY)

if __name__=='__main__':run(__file__,153,draw,180)
