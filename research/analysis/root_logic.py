"""Additional short proofs for grounded pixel rollback.
All sites use row-major flat indices. Barrier sites share a single 2 by 2 box.
"""
import numpy as np
import cv2
from itertools import product
from scipy import ndimage
from collections import defaultdict
BOX=np.ones((3,3),np.uint8)
def options(p,F,U):
 H,W=U.shape;i,j=divmod(int(p),W)
 order=sorted(((r-i)**2+(c-j)**2,r*W+c) for r in range(max(i-4,0),min(i+5,H)) for c in range(max(j-4,0),min(j+5,W)) if U[r,c] and (r-i)**2+(c-j)**2<=16)
 out=[]
 for _,z in order:
  out.append(z)
  if F.flat[z]:break
 return out
def witnesses(d,M):
 a=np.uint8(d['base']);m=np.uint8(M)
 n=d['anchors'][:,2];h,w=a.shape
 must=(d['a']!=n)|(d['m']!=n)
 pairs=d['anchors'][must&(n==1),:2]
 for s in np.unique(pairs):
  B=m.copy();ids=options(s,m&a,m|a)
  B.flat[ids]=a.flat[ids]
  lab=cv2.connectedComponents(B,connectivity=8)[1]
  B[~np.isin(lab,np.unique(lab[a>0]))]=0
  yield B
def proof(d,M):
 A=d['base']>0;M=M>0;F=A&M;U=A|M
 H,W=A.shape
 n=d['anchors'][:,2]
 must=(d['a']!=n)|(d['m']!=n)
 pos={int(k) for k in d['anchors'][must&(n==0),:2].ravel()}
 neg=np.flatnonzero(must&(n==1))
 D={int(p):options(p,F,U) for p in np.unique(d['anchors'][must,:2])}
 # If p did not snap, all its potential sites would be absent. Can a required
 # positive terminal q still reach any pixel of A in this generous mask?
 forced={}
 for p in D:
  if p in pos:forced[p]='positive';continue
  if F.flat[D[p]].any():forced[p]='fixed';continue
  B=U.copy();B.flat[D[p]]=False
  L=ndimage.label(B,structure=BOX)[0]
  rooted=np.isin(L,np.unique(L[A&B]))&(L>0)
  for q in sorted(pos):
   if not rooted.flat[D[q]].any():
    forced[p]='required by '+str(q)
    break
 # Adding an isolated piece of the union must reach some A pixel via the
 # same potential addition blob. If all exits touch the same compulsory
 # component, every reachable choice shares that component.
 CC=ndimage.label(F,structure=BOX)[0];lab,count=ndimage.label(M&~A,structure=BOX)
 def fixed_contacts(s):
  y,x=divmod(int(s),W);z=CC[max(0,y-1):y+2,max(0,x-1):x+2]
  return {int(i) for i in z.ravel() if i}
 entries={}
 touch=ndimage.binary_dilation(A,structure=BOX)
 for j in range(1,count+1):
  exits=np.flatnonzero(ndimage.binary_dilation(lab==j,structure=BOX)&A)
  entries[j]=set.intersection(*(fixed_contacts(z) for z in exits)) if len(exits) else set()
 shared={}
 for p in forced:
  if not D[p]:return dict(kind='no witness',p=p)
  shared[p]=set.intersection(*(fixed_contacts(z)|entries.get(lab.flat[z],set()) for z in D[p]))
 candidates=[]
 for i in neg:
  p,q=map(int,d['anchors'][i,:2])
  if p not in forced or q not in forced:continue
  init=dict(route=int(i),p=p,q=q,forced=[forced[p],forced[q]],sites=[D[p],D[q]])
  meet=shared[p]&shared[q]
  if meet:return dict(kind='one compulsory contact',components=sorted(meet),**init)
  sides=D[p]+D[q]
  blob=set(lab.flat[sides])
  if len(blob)!=1 or 0 in blob:continue
  rows,cols=np.nonzero(lab==int(next(iter(blob))))
  if len(rows)>800:continue
  y0=int(rows.min());x0=int(cols.min())
  box=np.s_[y0:rows.max()+1,x0:cols.max()+1]
  cutmask=np.uint8(lab[box]==int(next(iter(blob))))
  contact=touch[box]&cutmask.astype(bool)
  yp,xp=np.divmod(np.array(sides),W);yp-=y0;xp-=x0
  # Successive potential gates with one row, one column, or a 2 x 2 square.
  for dh,dw in [(1,2),(2,1),(2,2)]:
   for y,x in zip(rows-y0,cols-x0):
    region=np.s_[y:y+dh,x:x+dw]
    b=cutmask.copy();b[region]=0
    L=cv2.connectedComponents(b,connectivity=8)[1]
    roots=np.unique(L[contact&(b>0)])
    if np.isin(L[yp,xp],roots).any():continue
    cy,cx=np.where(b!=cutmask)
    clique=sorted(((cy+y0)*W+cx+x0).tolist())
    assert len(clique)>0
    return dict(kind='compulsory 2x2 crossing',clique=clique,**init)
 return {}
