"""Native coordinates and scale conversions. The matrix always maps OUTPUT pixel centres to INPUT pixel centres."""
from common import *
import cv2
cv2.setNumThreads(0)
def affine(mat):
    a=np.asarray(mat,dtype='float64')
    if a.shape==(2,3):a=np.vstack((a,[0.,0.,1.]))
    assert a.shape==(3,3) and np.allclose(a[2],[0.,0.,1.])
    return a
def scale(f):
    return affine([[f,0.,.5*f-.5],[0.,f,.5*f-.5]])
def shift(x,y):
    return affine([[1.,0.,x],[0.,1.,y]])
def size(M):return float(np.hypot(M[0,0],M[1,0]))
def project(M,xy):
    return np.array(xy,dtype='float64')@M[:2,:2].T+M[:2,2]
def coarse_to_dense(a,b,registration):
    sa=560/max(a['width'],a['height']);sb=560/max(b['width'],b['height'])
    mat=np.linalg.inv(scale(sb))@affine(registration)@scale(sa)
    assert np.linalg.det(mat[:2,:2])>0
    if size(mat)<1:return b,a,np.linalg.inv(mat)
    return a,b,mat
def geometry(x,y,T):
    return T@shift(x,y)@scale(.25)
def project_dense(x,M,label=False):
    return cv2.warpAffine(x,M[:2],(512,512),flags=cv2.WARP_INVERSE_MAP|(cv2.INTER_NEAREST if label else cv2.INTER_CUBIC),
        borderMode=cv2.BORDER_CONSTANT,borderValue=0)
def gray(r):
    x=cv2.imread(r['img'],cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    assert x.shape==(r['height'],r['width'])
    return x
def image(r):
    x=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert x.shape[:2]==(r['height'],r['width'])
    return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
def truth(r):
    x=cv2.imread(r['mask'],cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    assert x.shape==(r['height'],r['width'])
    binary=np.uint8(x>127)
    assert hashlib.sha256(binary).hexdigest()==r['binary_sha256']
    return binary
def extract(tile,c,d):
    x,y=tile['x'],tile['y']
    M=affine(tile['to_dense'])
    source=np.ascontiguousarray(c[y:y+128,x:x+128])
    assert source.shape[:2]==(128,128)
    if c.ndim==2:
        return np.ascontiguousarray(np.repeat(np.repeat(source,4,0),4,1)),project_dense(d,M,True)
    return source,project_dense(d,M)
