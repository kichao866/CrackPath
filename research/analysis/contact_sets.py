"""Possible contact and its complement on the original image grid."""
import numpy as np
from check_pixels import components
def reach(x,a):
 L=components(x)
 return x&np.isin(L,np.unique(L[a&x]))
def mandatory(a,m):
 return (a|m)&~reach(a|m,a)
