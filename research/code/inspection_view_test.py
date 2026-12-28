"""Independent parity checks of the embedded analysis engine.
Requires Python 3.11+, NumPy, OpenCV and Node.js 18+ on PATH. Run after verifying
the package manifest. No browser or network is needed and no files are written.
"""
import sys,subprocess,hashlib,shutil,base64,json
from pathlib import Path
from itertools import product,islice
from collections import Counter
import numpy as np
from inspection import bits,inspect,raster,board
from guard_portable_test import trials
ROOT=Path(__file__).resolve().parents[1]
def kernel():
    page=(ROOT/'code/inspection_view.html').read_text(encoding='utf-8')
    raw=page.split('<script id="engine">\n',1)[1].split('</script>',1)[0]
    report=(ROOT/'reports/Inspection.html').read_text(encoding='utf-8')
    assert raw in report
    return raw
def examples():
    for h,w in ((2,2),(2,3),(3,2)):
        each=[np.uint8(p).reshape((h,w)) for p in product((0,1),repeat=h*w)]
        for a,b in product(each,repeat=2):yield 'tiny',a,b
    for a,b in trials():yield 'random',a,b
    with np.load(ROOT/'results/audit/guard_portable.npz') as f:
        v=np.unpackbits(f['images'],axis=3,bitorder='little')
    for a,b,c,d in v:
        for x in [b,c,d]:yield 'observed',a,x
    with np.load(ROOT/'results/audit/inspection/missed.npz') as f:
        for a,b,_ in f['masks']:yield 'missed',a,b
def parity(a,b,p):
    reply,v=inspect(a,b)
    assert p['shape']==list(a.shape)
    assert p['sets']=={k:list(bits(x)) for k,x in reply.items() if not k.endswith('fails')}
    assert p['required']==len(p['sets']['selected'])
    assert p['naive_fails']==reply['naive_fails'] and p['margin_fails']==reply['margin_fails']
    assert p['prior']==int(a.sum()) and p['added']==int((a<b).sum()) and p['deleted']==int((a>b).sum())
    x,l0=raster(a);y,l1=raster(b);g=board(a.shape).ravel()
    assert [int(x.max()),int(y.max())]==p['components']
    for m,t,old,new in ((v[0],'newLinks',x,y),(v[1],'broken',y,x)):
        edges={(i,j) for i,z in enumerate(m) for j in bits(z) if j>=i}
        for i,j,u,vv in p[t]:
            edges.remove((i,j));assert u!=vv and g[u]==i and g[vv]==j
            assert new[u]==new[vv]>0 and not old[u]==old[vv]>0
        assert not edges
    for t,mask in (('newLinks',b),('broken',a)):
        if not p[t]:
            assert p[t+'_path'] is None
            continue
        trace=p[t+'_path']
        assert trace['after']==(t=='newLinks')
        _,_,s,z=p[t][0]
        h,w=mask.shape
        def match(q):
            y,x=divmod(q,w)
            candidates=[((v-y)**2+(u-x)**2,v*w+u) for v in range(max(0,y-4),min(h,y+5))
                        for u in range(max(0,x-4),min(w,x+5)) if mask[v,u]]
            dist,i=min(candidates)
            assert dist<=16
            return i
        path=trace['positions']
        assert path[0]==match(s) and path[-1]==match(z)
        assert len(set(path))==len(path) and all(mask.ravel()[i] for i in path)
        assert all(max(abs(v//w-u//w),abs(v%w-u%w))==1 for u,v in zip(path,path[1:]))
        assert trace['edits']==[k for k in path if a.ravel()[k]!=b.ravel()[k]]
        assert trace['blocks']==sorted({int(g[k]) for k in trace['edits']})
        # Independently grow a Chebyshev wave on the foreground to verify minimum hop count.
        import cv2
        wave=np.zeros_like(mask);wave.ravel()[path[0]]=1
        for _ in range(len(path)-1):
            assert not wave.ravel()[path[-1]]
            wave=cv2.dilate(wave,np.ones((3,3),np.uint8))&mask
        assert wave.ravel()[path[-1]]
    assert len(p['lost'])==64
    assert p['sets']['loss']==[i for i,z in enumerate(p['lost']) if z>=0]
    for i,z in enumerate(p['lost']):
        if z!=-1:assert z>=0 and g[z]==i and l0.ravel()[z]>l1.ravel()[z]
def main():
    if not __debug__:raise ValueError('Enable Python assertions')
    node=shutil.which('node')
    if node is None:raise RuntimeError('Requires Node.js 18 or later on PATH')
    cmd=kernel()+"""
const inputs=JSON.parse(require('fs').readFileSync(0,'utf8'));
const decode=(s,n)=>{const raw=Buffer.from(s,'base64'),v=new Uint8Array(n);for(let i=0;i<n;i++)v[i]=(raw[i>>3]>>(i%8))&1;return v};
const reports=inputs.map(([a,b,w,h])=>{
    const first=decode(a,w*h),second=decode(b,w*h),result=findChanges(first,second,w,h);
    for(const k of ['newLinks','broken']){
        const e=result[k][0];
        result[k+'_path']=e?traceRoute(first,second,w,h,e.slice(2).map(p=>[p%w,Math.floor(p/w)]),k==='newLinks'):null;
    }
    return result;
});
process.stdout.write(JSON.stringify(reports));
"""
    pack=lambda x:base64.b64encode(np.packbits(x,bitorder='little')).decode('ascii')
    cases=iter(examples())
    count=Counter()
    while batch:=list(islice(cases,2048 if count['tiny']<8000 else 48)):
        data=[[pack(a),pack(b),a.shape[1],a.shape[0]] for _,a,b in batch]
        print(sum(count.values()),"completed, checking",len(data),flush=True)
        ret=subprocess.run([node,'-e',cmd],input=json.dumps(data).encode('ascii'),stdout=subprocess.PIPE,check=True,timeout=1200)
        for (label,a,b),v in zip(batch,json.loads(ret.stdout),strict=True):
            parity(a,b,v);count[label]+=1
    assert count==dict(tiny=8448,random=321,observed=216,missed=2)
    print(dict(count),'parity ok. Engine SHA-256',hashlib.sha256(kernel().encode('utf8')).hexdigest())
if __name__=='__main__':main()
